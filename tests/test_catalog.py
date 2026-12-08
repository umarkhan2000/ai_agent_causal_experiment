"""Tests for the Phase 2 catalog, validator, and loader.

Primary:   python -m pytest tests/ -q
Fallback:  python tests/test_catalog.py
"""

from __future__ import annotations

import copy
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import generate_prompts as gp          # noqa: E402
import validate_catalog as vc          # noqa: E402
import init_db as idb                  # noqa: E402
import catalog.build_espresso_catalog as bc  # noqa: E402

CONFIG = ROOT / "categories" / "espresso_machines.json"
CATALOG = ROOT / "catalog" / "espresso_machines_catalog.csv"
CFG = gp.load_config(CONFIG)
ROWS = vc.load_catalog_csv(CATALOG)
K = int(CFG.get("k_cards", 8))


# --------------------------------------------------------------------------- #
# The shipped catalog validates cleanly
# --------------------------------------------------------------------------- #
def test_catalog_validates_without_errors():
    errors, warnings, report = vc.validate(ROWS, CFG)
    assert errors == [], report
    assert warnings == [], report


def test_real_count_in_range():
    real = [r for r in ROWS if r["is_fictional"] == "0"]
    assert vc.MIN_REAL <= len(real) <= vc.MAX_REAL


def test_fictional_set_big_enough_for_arm_b():
    fic = [r for r in ROWS if r["is_fictional"] == "1"]
    assert len(fic) >= K


def test_canonical_names_unique():
    names = [r["canonical_name"] for r in ROWS]
    assert len(names) == len(set(names))


def test_every_budget_has_k_eligible_all_and_fictional():
    margin = float(CFG["exposure_price_margin"])
    fic = [r for r in ROWS if r["is_fictional"] == "1"]
    budgets = {b for vals in CFG["budget_tiers"].values() for b in vals}
    for b in budgets:
        n_all = sum(1 for r in ROWS if float(r["price_usd"]) <= margin * b)
        n_fic = sum(1 for r in fic if float(r["price_usd"]) <= margin * b)
        assert n_all >= K, f"budget {b}: only {n_all} eligible"
        assert n_fic >= K, f"budget {b}: only {n_fic} fictional eligible"


def test_fictional_products_have_no_source_url_and_real_do():
    for r in ROWS:
        if r["is_fictional"] == "1":
            assert r["source_url"] == ""
        else:
            assert r["source_url"].startswith("http")


# --------------------------------------------------------------------------- #
# Validator catches bad data
# --------------------------------------------------------------------------- #
def _good_row():
    return copy.deepcopy(ROWS[0])


def test_validator_flags_out_of_range_rating():
    bad = _good_row()
    bad["rating"] = "9.9"
    errors, _, _ = vc.validate([bad] + ROWS[1:], CFG)
    assert any("rating" in e for e in errors)


def test_validator_flags_nonpositive_price():
    bad = _good_row()
    bad["price_usd"] = "0"
    errors, _, _ = vc.validate([bad] + ROWS[1:], CFG)
    assert any("price_usd" in e for e in errors)


def test_validator_flags_duplicate_canonical_name():
    dup = _good_row()
    errors, _, _ = vc.validate([dup, _good_row()] + ROWS[2:], CFG)
    assert any("duplicate canonical_name" in e for e in errors)


def test_validator_flags_bad_flag_value():
    bad = _good_row()
    bad["has_gtin"] = "2"
    errors, _, _ = vc.validate([bad] + ROWS[1:], CFG)
    assert any("has_gtin" in e for e in errors)


def test_validator_flags_bad_json():
    bad = _good_row()
    bad["extra_attrs"] = "{not json"
    errors, _, _ = vc.validate([bad] + ROWS[1:], CFG)
    assert any("extra_attrs" in e for e in errors)


def test_validator_flags_category_mismatch():
    bad = _good_row()
    bad["category"] = "standing_desks"
    errors, _, _ = vc.validate([bad] + ROWS[1:], CFG)
    assert any("category" in e for e in errors)


def test_validator_flags_too_few_real_products():
    errors, _, _ = vc.validate(ROWS[:10], CFG)  # fewer than MIN_REAL
    assert any("real product count" in e for e in errors)


# --------------------------------------------------------------------------- #
# Builder determinism
# --------------------------------------------------------------------------- #
def test_builder_is_deterministic():
    a = bc.build_rows(collected_at="2026-12-07")
    b = bc.build_rows(collected_at="2026-12-07")
    assert a == b


# --------------------------------------------------------------------------- #
# Loader: init_db loads products, preserves flags, refuses bad catalogs
# --------------------------------------------------------------------------- #
def test_init_db_loads_catalog():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        db, prompts_csv = td / "t.db", td / "prompts.csv"
        idb.init_db(db, ROOT / "schema.sql", CONFIG, prompts_csv, seed=7,
                    catalog_path=CATALOG)
        conn = sqlite3.connect(db)
        try:
            n = conn.execute("SELECT COUNT(*) FROM products").fetchone()[0]
            assert n == len(ROWS)
            n_fic = conn.execute(
                "SELECT COUNT(*) FROM products WHERE is_fictional=1").fetchone()[0]
            assert n_fic >= K
            # a known real product is present with its brand
            row = conn.execute(
                "SELECT brand FROM products WHERE canonical_name=?",
                ("Gaggia Classic Pro",)).fetchone()
            assert row and row[0] == "Gaggia"
        finally:
            conn.close()


def test_loader_refuses_invalid_catalog():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        bad_csv = td / "bad.csv"
        rows = copy.deepcopy(ROWS)
        rows[0]["price_usd"] = "-5"
        bc.write_csv(rows, bad_csv)  # same column order as the real catalog

        db, prompts_csv = td / "t.db", td / "prompts.csv"
        raised = False
        try:
            idb.init_db(db, ROOT / "schema.sql", CONFIG, prompts_csv, seed=7,
                        catalog_path=bad_csv)
        except ValueError:
            raised = True
        assert raised, "loader should refuse a catalog with validation errors"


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
