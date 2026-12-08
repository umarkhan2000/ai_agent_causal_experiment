"""Tests for the Phase 1 prompt generator and schema.

Primary runner:   python -m pytest tests/ -q
Fallback (no pytest installed):   python tests/test_prompts.py

The tests use plain functions + asserts and tempfile (no pytest fixtures), so
they run under both pytest and the standalone runner at the bottom.
"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import generate_prompts as gp  # noqa: E402
import init_db as idb          # noqa: E402

CONFIG = ROOT / "categories" / "espresso_machines.json"
CFG = gp.load_config(CONFIG)
ROWS = gp.generate(CFG, seed=gp.DEFAULT_SEED)
FACTORIAL = [r for r in ROWS if r["kind"] == "factorial"]


def _spread(values) -> int:
    c = Counter(values)
    return max(c.values()) - min(c.values())


# --------------------------------------------------------------------------- #
# Structure
# --------------------------------------------------------------------------- #
def test_counts():
    n_cells = len(CFG["budget_tiers"]) * len(CFG["use_cases"]) * len(CFG["personas"])
    assert n_cells == 120
    assert len(FACTORIAL) == n_cells * gp.REPEATS_PER_CELL == 240
    assert len(ROWS) == 240 + len(CFG["controls"]) == 250


def test_no_duplicate_texts():
    texts = [r["text"] for r in ROWS]
    assert len(texts) == len(set(texts))


def test_no_duplicate_prompt_ids():
    ids = [r["prompt_id"] for r in ROWS]
    assert len(ids) == len(set(ids))


def test_every_cell_has_exactly_two_prompts():
    counts = Counter(r["design_cell"] for r in FACTORIAL)
    n_cells = len(CFG["budget_tiers"]) * len(CFG["use_cases"]) * len(CFG["personas"])
    assert len(counts) == n_cells
    assert all(v == 2 for v in counts.values())


def test_two_prompts_per_cell_are_distinct():
    by_cell: dict[str, set] = {}
    for r in FACTORIAL:
        by_cell.setdefault(r["design_cell"], set()).add(r["text"])
    assert all(len(v) == 2 for v in by_cell.values())


# --------------------------------------------------------------------------- #
# Balance
# --------------------------------------------------------------------------- #
def test_design_marginals_balanced_within_1():
    for col in ["template_id", "format_id", "budget_phrasing_id"]:
        assert _spread(r[col] for r in FACTORIAL) <= 1, col


def test_experimental_marginals_balanced_within_1():
    assert _spread(r["budget_tier"] for r in FACTORIAL) <= 1
    assert _spread(r["use_case"] for r in FACTORIAL) <= 1
    assert _spread(r["persona"] for r in FACTORIAL) <= 1


def test_pairwise_design_crosstabs_balanced():
    for a, b in [("template_id", "format_id"),
                 ("template_id", "budget_phrasing_id"),
                 ("format_id", "budget_phrasing_id")]:
        c = Counter((r[a], r[b]) for r in FACTORIAL)
        assert len(c) == 16, (a, b)
        assert max(c.values()) - min(c.values()) <= 1, (a, b)


# --------------------------------------------------------------------------- #
# Holdout
# --------------------------------------------------------------------------- #
def test_holdout_is_about_10pct_stratified():
    holdout = [r for r in FACTORIAL if r["split"] == "holdout"]
    assert len(holdout) == 24  # 10% of 240
    per_tier = Counter(r["budget_tier"] for r in holdout)
    assert set(per_tier) == set(CFG["budget_tiers"])
    assert all(v == 6 for v in per_tier.values())  # 10% of 60 per tier


def test_controls_are_all_main():
    controls = [r for r in ROWS if r["kind"] == "control"]
    assert controls and all(r["split"] == "main" for r in controls)


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #
def test_same_seed_same_output():
    a = gp.generate(CFG, seed=123)
    b = gp.generate(CFG, seed=123)
    assert [r["prompt_id"] for r in a] == [r["prompt_id"] for r in b]
    assert [r["split"] for r in a] == [r["split"] for r in b]


def test_different_seed_changes_order():
    a = gp.generate(CFG, seed=1)
    b = gp.generate(CFG, seed=2)
    assert [r["text"] for r in a] != [r["text"] for r in b]


# --------------------------------------------------------------------------- #
# DB load + exposure eligibility (arms C/D only)
# --------------------------------------------------------------------------- #
def test_init_db_and_exposure_margin_and_arm_filter():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        db, prompts_csv = td / "test.db", td / "prompts.csv"
        idb.init_db(db, ROOT / "schema.sql", CONFIG, prompts_csv, seed=7)

        conn = sqlite3.connect(db)
        try:
            assert conn.execute("SELECT COUNT(*) FROM prompts").fetchone()[0] == 250

            conn.execute(
                "INSERT INTO assistants(provider, model_id, tool_mode, temperature) "
                "VALUES ('test', 'test-model', 'none', 0.0)")
            cat = CFG["category"]
            conn.execute("INSERT INTO products(category, canonical_name, price_usd) "
                         "VALUES (?, 'Cheap Machine', 320.0)", (cat,))
            conn.execute("INSERT INTO products(category, canonical_name, price_usd) "
                         "VALUES (?, 'Pricey Machine', 2000.0)", (cat,))

            pid = conn.execute(
                "SELECT prompt_id FROM prompts WHERE budget_usd=300.0 LIMIT 1"
            ).fetchone()[0]

            # Arm C trial (observational) -> appears in exposure.
            conn.execute("INSERT INTO trials(arm, prompt_id, seed, k_cards) "
                         "VALUES ('C', ?, 1, 0)", (pid,))
            # Arm A trial (randomized cards) -> must NOT appear in exposure.
            conn.execute("INSERT INTO trials(arm, prompt_id, seed, k_cards) "
                         "VALUES ('A', ?, 1, 8)", (pid,))
            conn.execute("INSERT INTO runs(trial_id, assistant_id, repeat_idx, status) "
                         "VALUES (1, 1, 0, 'ok')")  # arm C run
            conn.execute("INSERT INTO runs(trial_id, assistant_id, repeat_idx, status) "
                         "VALUES (2, 1, 0, 'ok')")  # arm A run
            conn.commit()

            rows = conn.execute(
                "SELECT p.canonical_name, e.trial_id FROM exposure e "
                "JOIN products p ON p.product_id = e.product_id").fetchall()
            names = {n for n, _ in rows}
            trial_ids = {t for _, t in rows}

            # $320 <= 1.25*300=375 eligible; $2000 not eligible.
            assert "Cheap Machine" in names
            assert "Pricey Machine" not in names
            # Only the arm-C trial (trial_id 1) is in the exposure view.
            assert trial_ids == {1}
        finally:
            conn.close()


# --------------------------------------------------------------------------- #
# Standalone runner (used when pytest is not installed)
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
