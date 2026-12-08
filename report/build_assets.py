"""build_assets.py

Generate the black-and-white figures and the numeric results used by report.tex.
Runs the pre-registered analysis (analyze.py) on the DB and writes:
  report/figures/fig_effects.pdf   -- forest plot of causal attribute effects
  report/figures/fig_hetero.pdf    -- rating effect by budget tier
  report/figures/fig_bias.pdf      -- arm A (randomized) vs arm C (observational)
  report/_results.json             -- numbers embedded in the LaTeX tables

All figures are monochrome (black + greys, hatching), serif font, labelled axes.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import analyze as an            # noqa: E402
import generate_prompts as gp   # noqa: E402
REPORT = ROOT / "report"
FIGS = REPORT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)
DB = ROOT / "espresso.db"

ATTR_LABELS = {
    "rating": "Rating (per +0.4 stars)",
    "reviews": "Review count (per 10x)",
    "price": "Price (per +20%)",
    "desc": "Description length (per step)",
    "spec": "Spec table (present vs. absent)",
    "placebo": "Placebo (random listing ID)",
}
ORDER = ["rating", "reviews", "price", "desc", "spec", "placebo"]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.edgecolor": "black",
    "axes.linewidth": 0.8,
    "text.color": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "figure.dpi": 150,
})


def _despine(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig_effects(primary, path):
    attrs = [a for a in ORDER if a in primary]
    fig, ax = plt.subplots(figsize=(7.0, 0.62 * len(attrs) + 1.2))
    ys = list(range(len(attrs)))[::-1]
    for y, a in zip(ys, attrs):
        r = primary[a]
        lo, hi = r["ci"]
        sig = r["p"] < 0.05
        ax.plot([lo, hi], [y, y], color="black",
                lw=1.6 if sig else 1.0, zorder=2)
        ax.plot([r["coef"]], [y], marker="o", ms=7, zorder=3,
                color="black",
                markerfacecolor="black" if sig else "white",
                markeredgecolor="black")
        ax.annotate(f"{r['coef']:+.2f}", (r["coef"], y),
                    textcoords="offset points", xytext=(0, 8), ha="center",
                    fontsize=9)
    ax.axvline(0, color="black", lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([ATTR_LABELS[a] for a in attrs])
    ax.set_xlabel("Conditional-logit coefficient (log-odds)")
    ax.grid(axis="x", color="0.85", lw=0.6)
    ax.set_axisbelow(True)
    _despine(ax)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_hetero(hetero, path, attr="rating", subgroup="budget tier"):
    levels = list(hetero.keys())
    fig, ax = plt.subplots(figsize=(7.0, 0.5 * len(levels) + 1.2))
    ys = list(range(len(levels)))[::-1]
    for y, lvl in zip(ys, levels):
        r = hetero[lvl]
        lo, hi = r.get("ci", (r["coef"], r["coef"]))
        ax.plot([lo, hi], [y, y], color="black", lw=1.4)
        ax.plot([r["coef"]], [y], "o", ms=6, color="black")
    ax.axvline(0, color="black", lw=0.9, ls=(0, (4, 3)))
    ax.set_yticks(ys)
    ax.set_yticklabels(levels)
    ax.set_xlabel("Rating effect (log-odds, per +0.4 stars)")
    ax.grid(axis="x", color="0.85", lw=0.6)
    ax.set_axisbelow(True)
    _despine(ax)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_bias(primary, arm_c, path):
    attrs = [a for a in ("rating", "reviews") if a in primary and a in arm_c]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    x = np.arange(len(attrs))
    w = 0.36
    a_vals = [primary[a]["coef"] for a in attrs]
    c_vals = [arm_c[a]["coef"] for a in attrs]
    ax.bar(x - w / 2, a_vals, w, label="Arm A: randomized (causal)",
           color="black")
    ax.bar(x + w / 2, c_vals, w, label="Arm C: observational",
           facecolor="white", edgecolor="black", hatch="////")
    ax.axhline(0, color="black", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([ATTR_LABELS[a].split(" (")[0] for a in attrs])
    ax.set_ylabel("Coefficient (log-odds)")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.grid(axis="y", color="0.85", lw=0.6)
    ax.set_axisbelow(True)
    _despine(ax)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_ab(primary_a, primary_b, path):
    """Arm A (real brands) vs arm B (fictional brands) attribute effects."""
    attrs = [a for a in ORDER if a in primary_a and a in primary_b]
    fig, ax = plt.subplots(figsize=(7.0, 0.62 * len(attrs) + 1.2))
    ys = np.arange(len(attrs))[::-1]
    off = 0.16
    for y, a in zip(ys, attrs):
        for r, dy, mf, lbl in (
                (primary_a[a], +off, "black", "A"),
                (primary_b[a], -off, "white", "B")):
            lo, hi = r["ci"] if "ci" in r else (r["coef"], r["coef"])
            sig = r["p"] < 0.05
            ax.plot([lo, hi], [y + dy, y + dy], color="black",
                    lw=1.6 if sig else 1.0, zorder=2)
            ax.plot([r["coef"]], [y + dy], marker="o", ms=6, zorder=3,
                    color="black", markerfacecolor=(mf if sig else "white"),
                    markeredgecolor="black")
    ax.axvline(0, color="black", lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([ATTR_LABELS[a] for a in attrs])
    ax.set_xlabel("Conditional-logit coefficient (log-odds)")
    # legend proxies
    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([0], [0], marker="o", color="black", markerfacecolor="black",
               markeredgecolor="black", lw=0, label="Arm A (real brands)"),
        Line2D([0], [0], marker="o", color="black", markerfacecolor="white",
               markeredgecolor="black", lw=0, label="Arm B (fictional brands)")],
        frameon=False, fontsize=9, loc="lower right")
    ax.grid(axis="x", color="0.85", lw=0.6)
    ax.set_axisbelow(True)
    _despine(ax)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def descriptives(conn):
    g = lambda q: conn.execute(q).fetchone()[0]
    return {
        "n_runs": g("SELECT COUNT(*) FROM runs"),
        "n_runs_A": g("SELECT COUNT(*) FROM runs r JOIN trials t "
                      "ON t.trial_id=r.trial_id WHERE t.arm='A'"),
        "n_runs_C": g("SELECT COUNT(*) FROM runs r JOIN trials t "
                      "ON t.trial_id=r.trial_id WHERE t.arm='C'"),
        "n_trials": g("SELECT COUNT(*) FROM trials"),
        "n_products": g("SELECT COUNT(*) FROM products WHERE is_fictional=0"),
        "n_prompts": g("SELECT COUNT(*) FROM prompts"),
        "n_assistants": g("SELECT COUNT(DISTINCT assistant_id) FROM runs"),
    }


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def main():
    cfg = gp.load_config(ROOT / "categories" / "espresso_machines.json")
    conn = sqlite3.connect(DB)
    conn.execute("PRAGMA busy_timeout = 15000;")  # tolerate the google top-up's brief writes
    try:
        desc = descriptives(conn)
        res = an.run_analysis(conn, cfg, bootstrap_B=300, arms=("A",))
        # Arm B: only the primary conditional-logit coefficients are needed
        # (one fit) -- the full pipeline (heterogeneity/variance) is skipped.
        df_b = an.assemble_choice(conn, arms=("B",))
        primary_b = an.primary_model(df_b)
    finally:
        conn.close()

    fig_effects(res["primary"], FIGS / "fig_effects.pdf")
    fig_ab(res["primary"], primary_b, FIGS / "fig_ab.pdf")
    fig_hetero(res["hetero_tier"], FIGS / "fig_hetero.pdf")
    if res.get("arm_c"):
        fig_bias(res["primary"], res["arm_c"], FIGS / "fig_bias.pdf")

    bh = res.get("bh")
    out = {
        "descriptives": desc,
        "primary": res["primary"],
        "primary_B": primary_b,
        "lpm": res.get("lpm"),
        "bootstrap": res.get("bootstrap"),
        "hetero_tier": res.get("hetero_tier"),
        "hetero_persona": res.get("hetero_persona"),
        "hetero_assistant": res.get("hetero_assistant"),
        "bh": bh.to_dict("records") if bh is not None and not bh.empty else [],
        "variance": res.get("variance"),
        "arm_c": res.get("arm_c"),
    }
    (REPORT / "_results.json").write_text(json.dumps(_clean(out), indent=2))
    print("figures written to report/figures/; numbers to report/_results.json")
    print(json.dumps({"descriptives": desc,
                      "primary_rating": res["primary"]["rating"],
                      "primary_placebo": res["primary"]["placebo"]},
                     indent=2, default=float))


if __name__ == "__main__":
    main()
