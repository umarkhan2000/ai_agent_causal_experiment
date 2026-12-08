"""Tests for the Phase 6 analysis, validated on a synthetic fixture with a known
DGP (placebo true-zero; assistant heterogeneity; arm-C confounding).

Primary:   python -m pytest tests/ -q
Fallback:  python tests/test_analyze.py
"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import generate_prompts as gp        # noqa: E402
import generate_trials as gt         # noqa: E402
import init_db as idb                # noqa: E402
import make_fixture as mf            # noqa: E402
import analyze as an                 # noqa: E402

CONFIG = ROOT / "categories" / "espresso_machines.json"
CATALOG = ROOT / "catalog" / "espresso_machines_catalog.csv"
CFG = gp.load_config(CONFIG)

# Build one small fixture DB for the whole module.
_TD = Path(tempfile.mkdtemp())
_DB = _TD / "a.db"
idb.init_db(_DB, ROOT / "schema.sql", CONFIG, _TD / "p.csv", seed=42,
            catalog_path=CATALOG)
_CONN = sqlite3.connect(_DB)
_CONN.execute("PRAGMA foreign_keys = ON;")
_prompts = idb.load_prompts_csv(_TD / "p.csv")
_products = gt.load_products(CATALOG)
_trials, _cards, _ = gt.build_trials(CFG, _prompts, _products, seed=42)
gt.load_trials(_CONN, _trials, _cards)
mf.make_fixture(_CONN, CFG, seed=7, n_assistants=2, repeats=3, arms=("A", "C"),
                max_trials=80)
RES = an.run_analysis(_CONN, CFG, bootstrap_B=80, arms=("A",))


# --------------------------------------------------------------------------- #
# Primary estimator recovers effects; placebo is null
# --------------------------------------------------------------------------- #
def test_primary_recovers_signs_and_significance():
    p = RES["primary"]
    assert p["rating"]["coef"] > 0.3 and p["rating"]["p"] < 0.01
    assert p["reviews"]["coef"] > 0.1 and p["reviews"]["p"] < 0.01
    assert p["price"]["coef"] < 0 and p["price"]["p"] < 0.01
    assert p["spec"]["coef"] > 0 and p["spec"]["p"] < 0.05


def test_primary_placebo_is_null():
    pl = RES["primary"]["placebo"]
    assert abs(pl["coef"]) < 0.12
    assert pl["p"] > 0.05


# --------------------------------------------------------------------------- #
# Robustness
# --------------------------------------------------------------------------- #
def test_bootstrap_cis():
    b = RES["bootstrap"]
    assert b["rating"]["ci"][0] > 0                 # excludes 0
    assert b["placebo"]["ci"][0] < 0 < b["placebo"]["ci"][1]  # contains 0


def test_lpm_runs_and_placebo_null():
    lpm = RES["lpm"]
    assert "rating" in lpm and lpm["rating"]["coef"] > 0
    assert lpm["placebo"]["p"] > 0.05


# --------------------------------------------------------------------------- #
# Heterogeneity + multiple testing
# --------------------------------------------------------------------------- #
def test_assistant_heterogeneity_recovered():
    h = RES["hetero_assistant"]
    assert len(h) == 2
    coefs = sorted(r["coef"] for r in h.values())
    # DGP: assistant 2 weights rating ~0.95 vs assistant 1 ~0.6
    assert coefs[1] - coefs[0] > 0.15


def test_bh_rejects_real_but_not_placebo():
    bh = RES["bh"]
    assert not bh.empty
    placebo = bh[bh["attr"] == "placebo"]
    rating = bh[bh["attr"] == "rating"]
    assert not placebo["reject_bh"].any()
    assert rating["reject_bh"].all()


# --------------------------------------------------------------------------- #
# Run-to-run variance + arm C bias
# --------------------------------------------------------------------------- #
def test_variance_metrics_present():
    v = RES["variance"]
    assert 0.0 <= v["flip_rate"] <= 1.0
    assert v["n_replicate_groups"] > 0
    assert not np.isnan(v["icc1"])


def test_arm_c_shows_confounding_bias():
    c = RES["arm_c"]
    assert c is not None
    # observational reviews association is confounded upward vs the causal effect
    bias_reviews = c["reviews"]["coef"] - RES["primary"]["reviews"]["coef"]
    assert abs(bias_reviews) > 0.1


# --------------------------------------------------------------------------- #
# Empty DB behaves
# --------------------------------------------------------------------------- #
def test_empty_db_reports_no_runs():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        db = td / "e.db"
        idb.init_db(db, ROOT / "schema.sql", CONFIG, td / "p.csv", seed=42,
                    catalog_path=CATALOG)
        conn = sqlite3.connect(db)
        try:
            res = an.run_analysis(conn, CFG, bootstrap_B=10, arms=("A", "B"))
            assert res["n_runs"] == 0
            assert "No arm A/B runs" in an.format_report(res)
        finally:
            conn.close()


def test_report_formats():
    txt = an.format_report(RES)
    assert "PRIMARY" in txt and "PLACEBO" in txt and "confounding bias" in txt


# --------------------------------------------------------------------------- #
# Standalone runner
# --------------------------------------------------------------------------- #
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
