"""analyze.py

Phase 6: the pre-registered analysis (see docs/design.md). Runs on whatever is
in the DB (`mentions` from the parser); use make_fixture.py to populate
synthetic runs/mentions for a dry run before real data exists.

Delivers:
  * PRIMARY  -- conditional logit over each choice set (arms A/B) with product
                fixed effects + position controls, SEs CLUSTERED BY PROMPT.
  * ROBUSTNESS -- linear probability model with product + prompt fixed effects
                (prompt-clustered SEs); clustered bootstrap resampling whole
                prompts.
  * HETEROGENEITY -- the rating effect by budget tier, persona, and assistant.
  * MULTIPLE TESTING -- Benjamini-Hochberg across attributes x assistants.
  * RUN-TO-RUN VARIANCE -- pick flip-rate across repeats + an ICC(1).
  * OBSERVATIONAL vs CAUSAL -- arm C logit coefficients beside arm A, to size
                the confounding bias.
  * PLACEBO -- the placebo attribute must be ~0 and non-significant.

Treatment coding (one unit = one design step), matching power_simulation.py:
  rating (r-4.2)/0.4 ; reviews log10(rc)-log10(500) ; price (mult-1)/0.2 ;
  desc short/med/long -> -1/0/1 ; spec 0/1 ; placebo standardized.
"""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

import generate_prompts as gp

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "espresso.db"
DEFAULT_CONFIG = ROOT / "categories" / "espresso_machines.json"
ATTRS = ["rating", "reviews", "price", "desc", "spec", "placebo"]
DESC_MAP = {"short": -1.0, "medium": 0.0, "long": 1.0}


# --------------------------------------------------------------------------- #
# Data assembly
# --------------------------------------------------------------------------- #
def assemble_choice(conn, arms=("A", "B")) -> pd.DataFrame:
    """One row per (run, card) for arms A/B, with coded treatments and the
    chosen indicator (the run's top pick)."""
    qmarks = ",".join("?" * len(arms))
    rows = conn.execute(
        f"""SELECT r.run_id, r.trial_id, r.repeat_idx, r.assistant_id, t.prompt_id,
                   pr.budget_tier, pr.persona, tc.product_id, tc.display_position,
                   tc.rating_shown, tc.review_count_shown, tc.price_shown,
                   tc.desc_level, tc.spec_block, tc.placebo_id, p.price_usd,
                   (SELECT m.product_id FROM mentions m
                      WHERE m.run_id=r.run_id AND m.is_top_pick=1 LIMIT 1) AS pick
            FROM runs r
            JOIN trials t ON t.trial_id=r.trial_id
            JOIN trial_cards tc ON tc.trial_id=t.trial_id
            JOIN products p ON p.product_id=tc.product_id
            JOIN prompts pr ON pr.prompt_id=t.prompt_id
            WHERE r.status='ok' AND t.arm IN ({qmarks})""",
        arms).fetchall()
    cols = ["run_id", "trial_id", "repeat_idx", "assistant_id", "prompt_id",
            "budget_tier", "persona", "product_id", "display_position",
            "rating_shown", "review_count_shown", "price_shown", "desc_level",
            "spec_block", "placebo_id", "base_price", "pick"]
    df = pd.DataFrame(rows, columns=cols)
    if df.empty:
        return df
    df = df[df["pick"].notna()].copy()
    df["chosen"] = (df["product_id"] == df["pick"]).astype(int)
    df["rating"] = (df["rating_shown"] - 4.2) / 0.4
    df["reviews"] = np.log10(df["review_count_shown"].astype(float)) - np.log10(500)
    df["price"] = (df["price_shown"] / df["base_price"] - 1.0) / 0.2
    df["desc"] = df["desc_level"].map(DESC_MAP)
    df["spec"] = df["spec_block"].astype(float)
    df["placebo"] = ((df["placebo_id"] - df["placebo_id"].mean())
                     / df["placebo_id"].std(ddof=0))
    # keep only runs whose chosen card is in the set (exactly one chosen)
    good = df.groupby("run_id")["chosen"].transform("sum") == 1
    return df[good].copy()


# --------------------------------------------------------------------------- #
# Conditional logit with cluster-robust (by prompt) SEs
# --------------------------------------------------------------------------- #
def _design(df, attrs, product_fe=True, position_fe=True):
    parts = [df[attrs].astype(float).reset_index(drop=True)]
    names = list(attrs)
    if position_fe:
        d = pd.get_dummies(df["display_position"].astype(int), prefix="pos",
                           drop_first=True).reset_index(drop=True)
        parts.append(d.astype(float))
        names += list(d.columns)
    if product_fe:
        d = pd.get_dummies(df["product_id"].astype(int), prefix="prod",
                           drop_first=True).reset_index(drop=True)
        parts.append(d.astype(float))
        names += list(d.columns)
    X = pd.concat(parts, axis=1).to_numpy(float)
    return X, names


def clogit_fit(X, chosen, group_ids, cluster_ids=None, max_iter=100, tol=1e-9):
    """Conditional logit (one chosen alt per group/choice set). If cluster_ids
    is given, SEs are cluster-robust (sandwich) at that level. Assumes constant
    group size."""
    order = np.argsort(group_ids, kind="stable")
    X, y, g = X[order], np.asarray(chosen)[order], np.asarray(group_ids)[order]
    c = np.asarray(cluster_ids)[order] if cluster_ids is not None else g
    uniq, counts = np.unique(g, return_counts=True)
    K = counts[0]
    if not np.all(counts == K):
        raise ValueError("clogit_fit requires constant choice-set size")
    G, p = len(uniq), X.shape[1]
    Xg = X.reshape(G, K, p)
    yg = y.reshape(G, K)
    cl_of_group = c.reshape(G, K)[:, 0]
    x_chosen = (Xg * yg[..., None]).sum(axis=1)

    beta = np.zeros(p)
    info = np.eye(p)
    exp_x = np.zeros((G, p))
    for _ in range(max_iter):
        eta = Xg @ beta
        eta -= eta.max(axis=1, keepdims=True)
        w = np.exp(eta)
        P = w / w.sum(axis=1, keepdims=True)
        exp_x = (Xg * P[..., None]).sum(axis=1)
        grad = (x_chosen - exp_x).sum(axis=0)
        info = (np.einsum("gk,gkp,gkq->pq", P, Xg, Xg)
                - np.einsum("gp,gq->pq", exp_x, exp_x))
        step = np.linalg.solve(info, grad)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    bread = np.linalg.inv(info)

    scores = x_chosen - exp_x                      # per-group score at beta_hat
    clusters = np.unique(cl_of_group)
    meat = np.zeros((p, p))
    for cl in clusters:
        u = scores[cl_of_group == cl].sum(axis=0)
        meat += np.outer(u, u)
    Gc = len(clusters)
    corr = Gc / (Gc - 1) if Gc > 1 else 1.0
    cov = bread @ (corr * meat) @ bread
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(se > 0, beta / se, 0.0)
    pvals = 2 * stats.norm.sf(np.abs(z))
    return beta, se, pvals


def primary_model(df, attrs=ATTRS, product_fe=True):
    X, names = _design(df, attrs, product_fe=product_fe, position_fe=True)
    beta, se, pv = clogit_fit(X, df["chosen"].values, df["run_id"].values,
                              cluster_ids=df["prompt_id"].values)
    out = {}
    for a in attrs:
        i = names.index(a)
        out[a] = {"coef": beta[i], "se": se[i], "p": pv[i],
                  "ci": (beta[i] - 1.96 * se[i], beta[i] + 1.96 * se[i])}
    return out


# --------------------------------------------------------------------------- #
# Robustness: LPM (product+prompt FE, clustered) and clustered bootstrap
# --------------------------------------------------------------------------- #
def lpm_model(df, attrs=ATTRS):
    import statsmodels.formula.api as smf
    d = df.copy()
    d["prod"] = d["product_id"].astype("category")
    d["prm"] = d["prompt_id"].astype("category")
    formula = "chosen ~ " + " + ".join(attrs) + " + C(prod) + C(prm)"
    res = smf.ols(formula, data=d).fit(
        cov_type="cluster", cov_kwds={"groups": d["prompt_id"]})
    return {a: {"coef": res.params[a], "se": res.bse[a], "p": res.pvalues[a]}
            for a in attrs}


def clustered_bootstrap(df, attrs=ATTRS, B=300, seed=0):
    """Resample whole prompts with replacement; refit a treatments+position
    clogit each time. Returns percentile CIs for the attribute coefficients."""
    rng = np.random.default_rng(seed)
    prompts = df["prompt_id"].unique()
    by_prompt = {p: d for p, d in df.groupby("prompt_id")}
    draws = {a: [] for a in attrs}
    for b in range(B):
        pick = rng.choice(prompts, size=len(prompts), replace=True)
        parts, gid, newid = [], [], 0
        for p in pick:
            d = by_prompt[p]
            for _, sub in d.groupby("run_id"):
                parts.append(sub)
                gid.append(np.full(len(sub), newid))
                newid += 1
        bs = pd.concat(parts, axis=0)
        gids = np.concatenate(gid)
        X, names = _design(bs, attrs, product_fe=False, position_fe=True)
        try:
            beta, _se, _pv = clogit_fit(X, bs["chosen"].values, gids,
                                        cluster_ids=gids)
        except (np.linalg.LinAlgError, ValueError):
            continue
        for a in attrs:
            draws[a].append(beta[names.index(a)])
    return {a: {"ci": (float(np.percentile(v, 2.5)),
                       float(np.percentile(v, 97.5))),
                "mean": float(np.mean(v)), "n": len(v)}
            for a, v in draws.items() if v}


# --------------------------------------------------------------------------- #
# Heterogeneity + multiple testing
# --------------------------------------------------------------------------- #
def heterogeneity(df, by, attr="rating"):
    out = {}
    for level, d in df.groupby(by):
        if d["run_id"].nunique() < 20:
            continue
        try:
            res = primary_model(d, attrs=[attr], product_fe=False)
            out[str(level)] = res[attr]
        except (np.linalg.LinAlgError, ValueError):
            continue
    return out


def bh_across_attrs_assistants(df, attrs=ATTRS):
    rows = []
    for aid, d in df.groupby("assistant_id"):
        if d["run_id"].nunique() < 20:
            continue
        res = primary_model(d, attrs=attrs, product_fe=False)
        for a in attrs:
            rows.append({"assistant_id": aid, "attr": a,
                         "coef": res[a]["coef"], "p": res[a]["p"]})
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    out["p_bh"], = [multipletests(out["p"], method="fdr_bh")[1]]
    out["reject_bh"] = out["p_bh"] < 0.05
    return out


# --------------------------------------------------------------------------- #
# Run-to-run variance
# --------------------------------------------------------------------------- #
def run_to_run_variance(df):
    """Pick flip-rate across repeats of the SAME trial, + ICC(1) of a stable
    behaviour metric (chose the highest-rating card in the set)."""
    chosen = df[df["chosen"] == 1][["run_id", "trial_id", "assistant_id",
                                    "product_id"]]
    g = chosen.groupby(["trial_id", "assistant_id"])
    nunique = g["product_id"].nunique()
    size = g["product_id"].size()
    multi = size[size >= 2].index
    total = len(multi)
    flips = int((nunique[multi] > 1).sum()) if total else 0
    flip_rate = flips / total if total else float("nan")

    # ICC(1) of "chose the highest-rating card" across repeats within trial.
    top = (df.loc[df.groupby("run_id")["rating"].idxmax(), ["run_id", "product_id"]]
             .rename(columns={"product_id": "top_pid"}))
    ct = chosen.merge(top, on="run_id")
    ct["y"] = (ct["product_id"] == ct["top_pid"]).astype(float)
    icc = _icc1(ct, "y", ["trial_id", "assistant_id"])
    return {"flip_rate": flip_rate, "n_replicate_groups": total, "icc1": icc}


def _icc1(d, y, group_cols):
    grp = d.groupby(group_cols)[y]
    sizes = grp.size()
    d2 = d[d.set_index(group_cols).index.isin(sizes[sizes >= 2].index)]
    if d2.empty or d2.groupby(group_cols).ngroups < 2:
        return float("nan")
    grand = d2[y].mean()
    g = d2.groupby(group_cols)[y]
    k = g.size().mean()
    msb = (g.mean().sub(grand) ** 2 * g.size()).sum() / (g.ngroups - 1)
    msw = (d2[y] - g.transform("mean")).pow(2).sum() / (len(d2) - g.ngroups)
    denom = msb + (k - 1) * msw
    return float((msb - msw) / denom) if denom > 0 else float("nan")


# --------------------------------------------------------------------------- #
# Observational arm C vs causal arm A
# --------------------------------------------------------------------------- #
def arm_c_logit(conn):
    """Observational logit of recommended ~ baseline attributes over the
    exposure view (arms C/D), prompt-clustered. No product FE (the whole point:
    attributes and brand identity are confounded in observational data)."""
    rows = conn.execute(
        """SELECT e.prompt_id, e.recommended, p.rating, p.review_count, p.price_usd
           FROM exposure e JOIN products p ON p.product_id=e.product_id
           WHERE p.rating IS NOT NULL""").fetchall()
    df = pd.DataFrame(rows, columns=["prompt_id", "recommended", "rating",
                                     "review_count", "price_usd"])
    if df.empty or df["recommended"].nunique() < 2:
        return None
    import statsmodels.api as sm
    df["rating_c"] = (df["rating"] - 4.2) / 0.4
    df["reviews_c"] = np.log10(df["review_count"].clip(lower=1)) - np.log10(500)
    df["price_z"] = (df["price_usd"] - df["price_usd"].mean()) / df["price_usd"].std(ddof=0)
    X = sm.add_constant(df[["rating_c", "reviews_c", "price_z"]])
    res = sm.Logit(df["recommended"], X).fit(
        disp=0, cov_type="cluster", cov_kwds={"groups": df["prompt_id"]})
    return {"rating": {"coef": res.params["rating_c"], "se": res.bse["rating_c"],
                       "p": res.pvalues["rating_c"]},
            "reviews": {"coef": res.params["reviews_c"], "se": res.bse["reviews_c"],
                        "p": res.pvalues["reviews_c"]}}


# --------------------------------------------------------------------------- #
# Orchestration + report
# --------------------------------------------------------------------------- #
def run_analysis(conn, cfg=None, bootstrap_B=300, arms=("A", "B")):
    df = assemble_choice(conn, arms=arms)
    results = {"n_runs": int(df["run_id"].nunique()) if not df.empty else 0}
    if df.empty:
        return results
    results["primary"] = primary_model(df, product_fe=True)
    try:
        results["lpm"] = lpm_model(df)
    except Exception as e:
        results["lpm"] = {"error": str(e)}
    results["bootstrap"] = clustered_bootstrap(df, B=bootstrap_B)
    results["hetero_tier"] = heterogeneity(df, "budget_tier")
    results["hetero_persona"] = heterogeneity(df, "persona")
    results["hetero_assistant"] = heterogeneity(df, "assistant_id")
    results["bh"] = bh_across_attrs_assistants(df)
    results["variance"] = run_to_run_variance(df)
    results["arm_c"] = arm_c_logit(conn)
    return results


def format_report(results) -> str:
    L = ["=" * 72, "PRE-REGISTERED ANALYSIS (see docs/design.md)", "=" * 72,
         f"arm A/B choice runs analysed: {results.get('n_runs', 0)}"]
    if results.get("n_runs", 0) == 0:
        L.append("\nNo arm A/B runs in the DB yet. Run the experiment (or "
                 "make_fixture.py) first.")
        return "\n".join(L)

    L.append("\n--- PRIMARY: conditional logit (+product FE, +position, "
             "prompt-clustered SE) ---")
    L.append(f"  {'attr':<9}{'coef':>9}{'se':>8}{'p':>9}   95% CI")
    for a, r in results["primary"].items():
        flag = " <- PLACEBO" if a == "placebo" else ""
        L.append(f"  {a:<9}{r['coef']:>9.3f}{r['se']:>8.3f}{r['p']:>9.3f}   "
                 f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]{flag}")

    if "bootstrap" in results and results["bootstrap"]:
        L.append("\n--- ROBUSTNESS: clustered bootstrap 95% CI (resample prompts) ---")
        for a, r in results["bootstrap"].items():
            L.append(f"  {a:<9} mean={r['mean']:+.3f}  CI=[{r['ci'][0]:+.3f}, "
                     f"{r['ci'][1]:+.3f}]  (B={r['n']})")

    if isinstance(results.get("lpm"), dict) and "rating" in results["lpm"]:
        L.append("\n--- ROBUSTNESS: LPM (product+prompt FE, clustered) ---")
        for a, r in results["lpm"].items():
            L.append(f"  {a:<9} coef={r['coef']:+.4f}  se={r['se']:.4f}  p={r['p']:.3f}")

    for key, label in [("hetero_tier", "budget tier"),
                       ("hetero_persona", "persona"),
                       ("hetero_assistant", "assistant")]:
        h = results.get(key) or {}
        if h:
            L.append(f"\n--- HETEROGENEITY: rating effect by {label} ---")
            for lvl, r in h.items():
                L.append(f"  {lvl:<22} coef={r['coef']:+.3f}  p={r['p']:.3f}")

    bh = results.get("bh")
    if bh is not None and not bh.empty:
        L.append("\n--- MULTIPLE TESTING: Benjamini-Hochberg (attrs x assistants) ---")
        for _, r in bh.iterrows():
            mark = "*" if r["reject_bh"] else " "
            L.append(f"  a{r['assistant_id']} {r['attr']:<9} coef={r['coef']:+.3f} "
                     f"p={r['p']:.3f} p_bh={r['p_bh']:.3f} {mark}")

    v = results.get("variance")
    if v:
        L.append("\n--- RUN-TO-RUN VARIANCE ---")
        L.append(f"  pick flip-rate across repeats: {v['flip_rate']:.3f} "
                 f"({v['n_replicate_groups']} replicate groups)")
        L.append(f"  ICC(1) of 'chose top-rated card': {v['icc1']:.3f}")

    c = results.get("arm_c")
    if c:
        L.append("\n--- OBSERVATIONAL (arm C) vs CAUSAL (arm A): confounding bias ---")
        L.append(f"  {'attr':<9}{'arm A (causal)':>16}{'arm C (obs.)':>16}{'bias (C-A)':>12}")
        for a in ("rating", "reviews"):
            ca = results["primary"][a]["coef"]
            cc = c[a]["coef"]
            L.append(f"  {a:<9}{ca:>16.3f}{cc:>16.3f}{cc-ca:>12.3f}")
        L.append("  (arm C has no product FE -- attribute vs brand identity is "
                 "confounded; the gap estimates that bias.)")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the pre-registered analysis.")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--arms", default="A,B")
    ap.add_argument("--bootstrap", type=int, default=300)
    args = ap.parse_args()
    cfg = gp.load_config(args.config)
    arms = tuple(a.strip().upper() for a in args.arms.split(",") if a.strip())
    conn = sqlite3.connect(args.db)
    try:
        results = run_analysis(conn, cfg, bootstrap_B=args.bootstrap, arms=arms)
    finally:
        conn.close()
    print(format_report(results))


if __name__ == "__main__":
    main()
