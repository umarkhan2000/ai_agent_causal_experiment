"""dashboard.py

Streamlit dashboard for the attribution results. Run with:

    python -m streamlit run dashboard.py

Reads the SQLite DB, runs the pre-registered analysis (analyze.py), and presents
the causal attribute effects, heterogeneity, run-to-run variance, and the
observational-vs-causal bias comparison.

Design: neutral system fonts, a restrained palette (one accent colour, grey for
non-significant), labelled axes with units, and explicit data-provenance and
caveat banners. The plotting functions are pure (return Matplotlib figures) so
they can be tested without a running Streamlit server.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import analyze as an            # noqa: E402
import generate_prompts as gp   # noqa: E402

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "espresso.db"
DEFAULT_CONFIG = ROOT / "categories" / "espresso_machines.json"

ACCENT = "#1f4e79"      # significant
MUTED = "#9aa0a6"       # non-significant / reference
INK = "#222222"
GRID = "#e6e6e6"

# Attribute display labels with the unit of one coded step.
ATTR_LABELS = {
    "rating": "Rating  (per +0.4 stars)",
    "reviews": "Review count  (per 10x)",
    "price": "Price  (per +20%)",
    "desc": "Description length  (per step)",
    "spec": "Spec table  (present vs absent)",
    "placebo": "Placebo  (random listing ID)",
}
ATTR_ORDER = ["rating", "reviews", "price", "desc", "spec", "placebo"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Segoe UI", "DejaVu Sans"],
    "font.size": 10,
    "axes.edgecolor": "#888888",
    "axes.linewidth": 0.8,
    "axes.titlesize": 12,
    "axes.titleweight": "semibold",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": "#555555",
    "ytick.color": "#555555",
    "figure.dpi": 110,
})


def _despine(ax, left=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if not left:
        ax.spines["left"].set_visible(False)


# --------------------------------------------------------------------------- #
# Pure plotting functions (return Figures)
# --------------------------------------------------------------------------- #
def effect_forest(primary: dict,
                  title="Causal effect of each attribute on being selected",
                  xlabel="Conditional-logit coefficient (log-odds)"):
    attrs = [a for a in ATTR_ORDER if a in primary]
    fig, ax = plt.subplots(figsize=(7.2, 0.62 * len(attrs) + 1.4))
    ys = range(len(attrs))[::-1]
    for y, a in zip(ys, attrs):
        r = primary[a]
        lo, hi = r["ci"]
        sig = r["p"] < 0.05
        color = ACCENT if sig else MUTED
        ax.plot([lo, hi], [y, y], color=color, lw=2.0, solid_capstyle="round",
                zorder=2)
        ax.plot([r["coef"]], [y], "o", color=color, ms=7, zorder=3)
        ax.annotate(f"{r['coef']:+.2f}", (r["coef"], y), textcoords="offset points",
                    xytext=(0, 8), ha="center", fontsize=9, color=INK)
    ax.axvline(0, color="#444444", lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([ATTR_LABELS[a] for a in attrs])
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    _despine(ax)
    fig.tight_layout()
    return fig


def heterogeneity_plot(hetero: dict, subgroup_label: str, attr="rating"):
    levels = list(hetero.keys())
    fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(levels) + 1.4))
    ys = range(len(levels))[::-1]
    for y, lvl in zip(ys, levels):
        r = hetero[lvl]
        lo, hi = r.get("ci", (r["coef"], r["coef"]))
        sig = r["p"] < 0.05
        color = ACCENT if sig else MUTED
        ax.plot([lo, hi], [y, y], color=color, lw=2.0, solid_capstyle="round")
        ax.plot([r["coef"]], [y], "o", color=color, ms=6)
    ax.axvline(0, color="#444444", lw=1.0, ls=(0, (4, 3)))
    ax.set_yticks(list(ys))
    ax.set_yticklabels(levels)
    ax.set_xlabel(f"{ATTR_LABELS.get(attr, attr)} — log-odds coefficient")
    ax.set_title(f"Rating effect by {subgroup_label}", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    _despine(ax)
    fig.tight_layout()
    return fig


def bias_plot(primary: dict, arm_c: dict,
              title="Observational vs. randomized estimate"):
    attrs = [a for a in ("rating", "reviews") if a in primary and a in arm_c]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    import numpy as np
    x = np.arange(len(attrs))
    w = 0.36
    a_vals = [primary[a]["coef"] for a in attrs]
    c_vals = [arm_c[a]["coef"] for a in attrs]
    ax.bar(x - w / 2, a_vals, w, label="Arm A — randomized (causal)",
           color=ACCENT)
    ax.bar(x + w / 2, c_vals, w, label="Arm C — observational",
           color="#c0714f")
    ax.axhline(0, color="#444444", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([ATTR_LABELS[a].split("  ")[0] for a in attrs])
    ax.set_ylabel("Coefficient (log-odds)")
    ax.set_title(title, loc="left")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    _despine(ax)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# DB provenance helpers
# --------------------------------------------------------------------------- #
def data_provenance(conn) -> dict:
    n_runs = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    n_fixture = conn.execute(
        "SELECT COUNT(*) FROM runs WHERE raw_response='FIXTURE'").fetchone()[0]
    assistants = conn.execute(
        "SELECT provider, model_id, tool_mode FROM assistants "
        "ORDER BY assistant_id").fetchall()
    dates = conn.execute(
        "SELECT MIN(sent_at), MAX(sent_at) FROM runs WHERE sent_at IS NOT NULL"
    ).fetchone()
    return {"n_runs": n_runs, "n_fixture": n_fixture,
            "synthetic": n_runs > 0 and n_fixture == n_runs,
            "assistants": assistants, "dates": dates}


# --------------------------------------------------------------------------- #
# Streamlit layout
# --------------------------------------------------------------------------- #
_CSS = """
<style>
html, body, [class*="css"], .stMarkdown, button, input, textarea {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
               Helvetica, Arial, sans-serif;
}
.block-container { max-width: 1060px; padding-top: 2rem; }
h1, h2, h3 { font-weight: 600; letter-spacing: -0.01em; color: #1a1a1a; }
h1 { font-size: 1.55rem; }
#MainMenu, footer { visibility: hidden; }
.prov { font-size: 0.86rem; color: #555; }
</style>
"""


def main():
    import streamlit as st

    st.set_page_config(page_title="Attribution Results", layout="wide")
    st.markdown(_CSS, unsafe_allow_html=True)

    st.sidebar.header("Settings")
    db_path = st.sidebar.text_input("Database", str(DEFAULT_DB))
    arm = st.sidebar.selectbox("Randomized arm", ["A", "B"], index=0,
                               help="A = real-brand cards, B = fictional-brand cards")
    boot = st.sidebar.slider("Bootstrap resamples", 50, 500, 200, 50)

    st.title("AI Recommendation Attribution — Results")
    st.markdown(
        "<p class='prov'>Which product-card attributes cause an AI assistant to "
        "recommend a product. Primary estimator: conditional logit over the "
        "candidate set, with product fixed effects and position controls; "
        "standard errors clustered by prompt.</p>", unsafe_allow_html=True)

    if not Path(db_path).exists():
        st.error(f"Database not found: {db_path}. Run `python init_db.py` first.")
        return

    conn = sqlite3.connect(db_path)
    prov = data_provenance(conn)

    if prov["n_runs"] == 0:
        st.warning("No runs recorded yet. Run the experiment, or populate "
                   "synthetic data with `python make_fixture.py` to preview "
                   "the dashboard.")
        conn.close()
        return

    if prov["synthetic"]:
        st.warning("**Synthetic preview data.** These results come from "
                   "`make_fixture.py` (known data-generating process), not from "
                   "real model calls. They validate the pipeline only — do not "
                   "read them as findings about any assistant.")

    models = ", ".join(f"{p}/{m} ({t})" for p, m, t in prov["assistants"]) or "—"
    span = (f"{prov['dates'][0]} – {prov['dates'][1]}"
            if prov["dates"] and prov["dates"][0] else "not recorded")
    st.markdown(f"<p class='prov'><b>Models:</b> {models}<br>"
                f"<b>Runs:</b> {prov['n_runs']:,} &nbsp;|&nbsp; "
                f"<b>Collected:</b> {span}</p>", unsafe_allow_html=True)

    cfg = gp.load_config(DEFAULT_CONFIG)
    with st.spinner("Running the pre-registered analysis…"):
        results = _cached_analysis(db_path, arm, boot)
    conn.close()

    if results.get("n_runs", 0) == 0:
        st.info(f"No arm-{arm} choice runs found.")
        return

    st.subheader("Causal attribute effects")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.pyplot(effect_forest(results["primary"]))
    with c2:
        st.caption("Conditional-logit coefficients (log-odds). Points are point "
                   "estimates; bars are 95% confidence intervals. Blue = "
                   "significant at 5%, grey = not. The placebo is a randomized "
                   "irrelevant ID and should sit at zero — a pipeline check.")
        st.dataframe(_coef_table(results["primary"]), hide_index=True,
                     use_container_width=True)

    st.subheader("Heterogeneity — rating effect across segments")
    h1, h2, h3 = st.columns(3)
    for col, key, lbl in [(h1, "hetero_tier", "budget tier"),
                          (h2, "hetero_persona", "persona"),
                          (h3, "hetero_assistant", "assistant")]:
        with col:
            if results.get(key):
                st.pyplot(heterogeneity_plot(results[key], lbl))

    st.subheader("Run-to-run variance")
    v = results.get("variance", {})
    m1, m2 = st.columns(2)
    m1.metric("Pick flip-rate across repeats",
              f"{v.get('flip_rate', float('nan')):.1%}",
              help="Share of repeated trials whose top pick changed between "
                   "identical repeats.")
    m2.metric("ICC(1) — behavioural consistency",
              f"{v.get('icc1', float('nan')):.3f}",
              help="Intraclass correlation of choosing the highest-rating card "
                   "across repeats (0 = none, 1 = perfect).")

    if results.get("arm_c"):
        st.subheader("Observational vs. randomized — confounding bias")
        b1, b2 = st.columns([3, 2])
        with b1:
            st.pyplot(bias_plot(results["primary"], results["arm_c"]))
        with b2:
            st.caption("Arm C recommends from the model's own knowledge, so its "
                       "attribute associations are confounded by brand identity "
                       "(no product fixed effects are possible). The gap from the "
                       "randomized arm-A estimate is the confounding bias.")

    with st.expander("Methods and limitations"):
        st.markdown(
            "- API answers are a **proxy** for the consumer apps, which add "
            "search, memory and personalization.\n"
            "- Arm A measures how a model **uses information it is shown**, not "
            "what reaches its training data or a retrieval index.\n"
            "- Results are specific to the **pinned model versions and run "
            "dates** shown above.\n"
            "- Edited cards are **synthetic** and must not be published as real "
            "claims about real products.\n"
            "- Observational (arm C) estimates show **association, not "
            "causation**; the randomized arms identify the causal effects.")


def _coef_table(primary: dict):
    import pandas as pd
    rows = []
    for a in ATTR_ORDER:
        if a not in primary:
            continue
        r = primary[a]
        rows.append({"Attribute": ATTR_LABELS[a].split("  ")[0],
                     "Coef (log-odds)": round(r["coef"], 3),
                     "95% CI": f"[{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}]",
                     "p": f"{r['p']:.3f}",
                     "Sig.": "yes" if r["p"] < 0.05 else "—"})
    return pd.DataFrame(rows)


def _cached_analysis(db_path, arm, boot):
    import streamlit as st

    @st.cache_data(show_spinner=False)
    def _run(path, mtime, arm, boot):
        cfg = gp.load_config(DEFAULT_CONFIG)
        conn = sqlite3.connect(path)
        try:
            return an.run_analysis(conn, cfg, bootstrap_B=boot, arms=(arm,))
        finally:
            conn.close()

    return _run(db_path, Path(db_path).stat().st_mtime, arm, boot)


if __name__ == "__main__":
    main()
