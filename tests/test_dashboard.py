"""Tests for the Phase 7 dashboard plotting functions (no Streamlit server).

Primary:   python -m pytest tests/ -q
Fallback:  python tests/test_dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure  # noqa: E402

import dashboard as db  # noqa: E402


def _primary():
    def r(coef, se, p):
        return {"coef": coef, "se": se, "p": p,
                "ci": (coef - 1.96 * se, coef + 1.96 * se)}
    return {"rating": r(0.62, 0.08, 0.0), "reviews": r(0.31, 0.07, 0.0),
            "price": r(-0.50, 0.08, 0.0), "desc": r(0.20, 0.06, 0.001),
            "spec": r(0.40, 0.09, 0.0), "placebo": r(-0.01, 0.06, 0.78)}


def test_effect_forest_returns_figure():
    fig = db.effect_forest(_primary())
    assert isinstance(fig, Figure)
    ax = fig.axes[0]
    # one label per attribute, correct x-axis label
    assert len(ax.get_yticklabels()) == 6
    assert "log-odds" in ax.get_xlabel()


def test_heterogeneity_plot_returns_figure():
    hetero = {"entry": {"coef": 0.6, "se": 0.1, "p": 0.0, "ci": (0.4, 0.8)},
              "mid": {"coef": 0.8, "se": 0.1, "p": 0.0, "ci": (0.6, 1.0)}}
    fig = db.heterogeneity_plot(hetero, "budget tier")
    assert isinstance(fig, Figure)
    assert len(fig.axes[0].get_yticklabels()) == 2


def test_bias_plot_returns_figure():
    primary = _primary()
    arm_c = {"rating": {"coef": 0.55, "se": 0.1, "p": 0.0},
             "reviews": {"coef": 1.05, "se": 0.1, "p": 0.0}}
    fig = db.bias_plot(primary, arm_c)
    assert isinstance(fig, Figure)
    assert fig.axes[0].get_legend() is not None


def test_coef_table_rows_and_sig_flag():
    tbl = db._coef_table(_primary())
    assert list(tbl["Attribute"])[0] == "Rating"
    sig = dict(zip(tbl["Attribute"], tbl["Sig."]))
    assert sig["Rating"] == "yes" and sig["Placebo"] == "—"


def test_attr_labels_have_no_emoji_or_branding():
    # professional labels: plain text + the star glyph only
    for lbl in db.ATTR_LABELS.values():
        assert lbl.isprintable()
        assert "claude" not in lbl.lower()


if __name__ == "__main__":
    import traceback
    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except Exception:
            failed += 1
            print(f"FAIL  {fn.__name__}")
            traceback.print_exc()
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    raise SystemExit(1 if failed else 0)
