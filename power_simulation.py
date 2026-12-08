"""power_simulation.py

Phase 3: pre-data power simulation for the primary estimator (conditional logit
over the choice set), and a placebo-recovery sanity check.

Why simulate before spending money: the pre-registered estimand is a conditional
-logit coefficient. Before running any API calls we simulate choice data from a
known data-generating process, fit the SAME estimator, and report:

  * the minimum detectable effect (MDE) at 80% power for the planned number of
    trials -- so we know whether a given budget can detect a plausible effect;
  * a PLACEBO check: an attribute with TRUE effect zero must be estimated as
    ~zero with a ~5% false-positive rate, while a real attribute with a known
    non-zero effect is recovered (estimate near truth, significant). This
    validates that the estimator + coding + pipeline are not manufacturing
    effects.

Treatment coding (one unit = one design step):
  rating        {3.8,4.2,4.6} -> {-1,0,1}   (per 0.4 stars)
  review_count  {50,500,5000} -> {-1,0,1}   (per 10x reviews, log scale)
  price_mult    {0.8,1.0,1.2} -> {-1,0,1}   (per 20% price; expected negative)
  desc_level    short/med/long -> {-1,0,1}
  spec_block    absent/present -> {0,1}
  placebo       standardized random ~ N(0,1), TRUE effect 0
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy import stats

REGRESSORS = ["rating", "reviews", "price", "desc", "spec", "placebo"]

# Default "truth" used for the placebo check and as the backdrop while sweeping
# the rating effect for the power/MDE curve.
DEFAULT_BETAS = {"rating": 0.6, "reviews": 0.3, "price": -0.5,
                 "desc": 0.2, "spec": 0.4, "placebo": 0.0}


def simulate_arrays(n_trials: int, k: int, betas: dict, rng):
    """Simulate a conditional-logit DGP; return (X (n,6), chosen (n,))."""
    n = n_trials * k
    X = np.column_stack([
        rng.choice([-1, 0, 1], size=n),      # rating
        rng.choice([-1, 0, 1], size=n),      # reviews
        rng.choice([-1, 0, 1], size=n),      # price
        rng.choice([-1, 0, 1], size=n),      # desc
        rng.choice([0, 1], size=n),          # spec
        rng.standard_normal(n),              # placebo
    ]).astype(float)
    b = np.array([betas[r] for r in REGRESSORS])
    util = X @ b + rng.gumbel(0.0, 1.0, size=n)
    winners = util.reshape(n_trials, k).argmax(axis=1)
    chosen = np.zeros((n_trials, k), dtype=int)
    chosen[np.arange(n_trials), winners] = 1
    return X, chosen.reshape(-1)


def simulate_choice_data(n_trials: int, k: int, betas: dict, rng) -> pd.DataFrame:
    """DataFrame form (used by the statsmodels cross-check test)."""
    X, chosen = simulate_arrays(n_trials, k, betas, rng)
    df = pd.DataFrame(X, columns=REGRESSORS)
    df.insert(0, "chosen", chosen)
    df.insert(0, "trial", np.repeat(np.arange(n_trials), k))
    return df


def clogit_mle(X: np.ndarray, chosen: np.ndarray, n_trials: int, k: int,
               max_iter: int = 50, tol: float = 1e-9):
    """Exact conditional-logit MLE by Newton-Raphson (one chosen alt per group).

    Returns (beta, se, pvalues). This is the same estimator as statsmodels'
    ConditionalLogit for the one-chosen-per-stratum case, but vectorized and far
    faster, so power sweeps of many fits are tractable.
    """
    p = X.shape[1]
    Xg = X.reshape(n_trials, k, p)
    yg = chosen.reshape(n_trials, k)
    x_chosen = (Xg * yg[..., None]).sum(axis=1).sum(axis=0)  # (p,)

    beta = np.zeros(p)
    H = -np.eye(p)
    for _ in range(max_iter):
        eta = Xg @ beta                                    # (n_trials, k)
        eta -= eta.max(axis=1, keepdims=True)
        w = np.exp(eta)
        P = w / w.sum(axis=1, keepdims=True)               # choice probs
        exp_x = (Xg * P[..., None]).sum(axis=1)            # (n_trials, p)
        grad = x_chosen - exp_x.sum(axis=0)
        Exx = np.einsum("gk,gkp,gkq->pq", P, Xg, Xg)
        ExEx = np.einsum("gp,gq->pq", exp_x, exp_x)
        H = -(Exx - ExEx)                                  # observed info (neg)
        step = np.linalg.solve(-H, grad)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    cov = np.linalg.inv(-H)
    se = np.sqrt(np.diag(cov))
    z = beta / se
    pvals = 2.0 * stats.norm.sf(np.abs(z))
    return beta, se, pvals


def simulate_and_fit(n_trials: int, k: int, betas: dict, seed: int):
    rng = np.random.default_rng(seed)
    X, chosen = simulate_arrays(n_trials, k, betas, rng)
    beta, _se, pvals = clogit_mle(X, chosen, n_trials, k)
    return dict(zip(REGRESSORS, beta)), dict(zip(REGRESSORS, pvals))


def power_at(effect: float, n_trials: int, k: int, reps: int, seed: int,
             base: dict, target: str = "rating") -> tuple[float, float]:
    """Return (power, mean_estimate) for `target` at the given true `effect`."""
    betas = dict(base)
    betas[target] = effect
    t_idx = REGRESSORS.index(target)
    hits, ests = 0, []
    for r in range(reps):
        rng = np.random.default_rng((seed, n_trials, int(effect * 1000), r))
        X, chosen = simulate_arrays(n_trials, k, betas, rng)
        try:
            beta, _se, pvals = clogit_mle(X, chosen, n_trials, k)
        except np.linalg.LinAlgError:
            continue
        ests.append(beta[t_idx])
        if pvals[t_idx] < 0.05:
            hits += 1
    return hits / max(len(ests), 1), float(np.mean(ests)) if ests else float("nan")


def mde(n_trials: int, k: int, reps: int, seed: int, base: dict,
        grid=(0.0, 0.1, 0.2, 0.3, 0.4), target: str = "rating"):
    """Sweep effect sizes; return (rows, mde_80) interpolated at 80% power."""
    rows = []
    for e in grid:
        pw, est = power_at(e, n_trials, k, reps, seed, base, target)
        rows.append({"effect": e, "power": pw, "mean_est": est})
    mde_80 = None
    for a, b in zip(rows, rows[1:]):
        if a["power"] < 0.8 <= b["power"]:
            frac = (0.8 - a["power"]) / (b["power"] - a["power"])
            mde_80 = a["effect"] + frac * (b["effect"] - a["effect"])
            break
    if mde_80 is None and rows[-1]["power"] >= 0.8 and rows[0]["power"] >= 0.8:
        mde_80 = rows[0]["effect"]
    return rows, mde_80


def placebo_report(k: int, seed: int, n_trials: int = 1500,
                   reps: int = 60) -> str:
    """Single large fit (recovery) + repeated fits (false-positive rate)."""
    lines = ["--- PLACEBO / RECOVERY CHECK ---",
             f"(true betas: {DEFAULT_BETAS})"]
    params, pvals = simulate_and_fit(n_trials, k, DEFAULT_BETAS, seed)
    lines.append(f"single fit, n_trials={n_trials}:")
    for name in REGRESSORS:
        truth = DEFAULT_BETAS[name]
        sig = "sig" if pvals[name] < 0.05 else "ns"
        lines.append(f"    {name:<8} true={truth:+.2f}  est={params[name]:+.3f}  "
                     f"p={pvals[name]:.3f}  [{sig}]")

    # placebo false-positive rate across reps
    fp, done = 0, 0
    for r in range(reps):
        _p, pv = simulate_and_fit(n_trials, k, DEFAULT_BETAS, seed + 1000 + r)
        done += 1
        if pv["placebo"] < 0.05:
            fp += 1
    lines.append(f"placebo false-positive rate over {done} reps: "
                 f"{fp/done:.3f} (expect ~0.05)")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Power simulation + placebo check.")
    ap.add_argument("--reps", type=int, default=120)
    ap.add_argument("--trials", default="200,800",
                    help="comma list of trial counts to report MDE for")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print("=" * 68)
    print("POWER SIMULATION (primary estimator: conditional logit)")
    print("=" * 68)
    print(f"K={args.k} cards/trial, reps={args.reps}, backdrop betas={DEFAULT_BETAS}")
    print("Target attribute swept for MDE: rating (per 0.4-star step)\n")

    for T in [int(x) for x in args.trials.split(",")]:
        rows, mde_80 = mde(T, args.k, args.reps, args.seed, DEFAULT_BETAS)
        print(f"n_trials = {T}")
        for row in rows:
            bar = "#" * int(round(row["power"] * 20))
            print(f"    effect={row['effect']:.2f}  power={row['power']:.2f} "
                  f"{bar:<20}  mean_est={row['mean_est']:+.3f}")
        print(f"    => MDE @ 80% power: "
              f"{'%.3f' % mde_80 if mde_80 is not None else 'not reached in grid'}\n")

    print(placebo_report(args.k, args.seed))


if __name__ == "__main__":
    main()
