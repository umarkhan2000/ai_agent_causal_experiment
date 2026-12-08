"""Tests for the Phase 3 trial/card generator and power simulation.

Primary:   python -m pytest tests/ -q
Fallback:  python tests/test_trials.py
"""

from __future__ import annotations

import re
import sqlite3
import sys
import tempfile
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import generate_prompts as gp        # noqa: E402
import generate_trials as gt         # noqa: E402
import init_db as idb                # noqa: E402
import power_simulation as ps        # noqa: E402

CONFIG = ROOT / "categories" / "espresso_machines.json"
CATALOG = ROOT / "catalog" / "espresso_machines_catalog.csv"
PROMPTS = ROOT / "prompts.csv"

CFG = gp.load_config(CONFIG)
K = int(CFG["k_cards"])
MARGIN = float(CFG["exposure_price_margin"])
PROMPTS_ROWS = idb.load_prompts_csv(PROMPTS)
PRODUCTS = gt.load_products(CATALOG)
PROD_BY_ID = {p["product_id"]: p for p in PRODUCTS}

TRIALS, CARDS, WARNINGS = gt.build_trials(CFG, PROMPTS_ROWS, PRODUCTS, seed=42)
TRIAL_BY_ID = {t["trial_id"]: t for t in TRIALS}
CARDS_BY_TRIAL: dict[int, list] = {}
for _c in CARDS:
    CARDS_BY_TRIAL.setdefault(_c["trial_id"], []).append(_c)

TREATMENTS = ["rating_shown", "review_count_shown", "price_multiplier",
              "desc_level", "spec_block"]


def _cramers_v(a, b) -> float:
    cats_a = sorted(set(a))
    cats_b = sorted(set(b))
    idx_a = {c: i for i, c in enumerate(cats_a)}
    idx_b = {c: i for i, c in enumerate(cats_b)}
    table = np.zeros((len(cats_a), len(cats_b)))
    for x, y in zip(a, b):
        table[idx_a[x], idx_b[y]] += 1
    n = table.sum()
    row = table.sum(axis=1, keepdims=True)
    col = table.sum(axis=0, keepdims=True)
    expected = row @ col / n
    chi2 = ((table - expected) ** 2 / expected).sum()
    r, k = table.shape
    denom = n * (min(r, k) - 1)
    return float(np.sqrt(chi2 / denom)) if denom > 0 else 0.0


# --------------------------------------------------------------------------- #
# Trial structure
# --------------------------------------------------------------------------- #
def test_trial_counts_by_arm():
    by_arm = Counter(t["arm"] for t in TRIALS)
    n_fac = sum(1 for p in PROMPTS_ROWS if p["kind"] == "factorial")
    assert by_arm["A"] == n_fac == 240
    assert by_arm["B"] == n_fac == 240
    assert by_arm["C"] == len(PROMPTS_ROWS) == 250
    assert not WARNINGS  # coverage guarantees >= K eligible everywhere


def test_arm_ab_have_k_cards_and_c_has_none():
    for t in TRIALS:
        cards = CARDS_BY_TRIAL.get(t["trial_id"], [])
        if t["arm"] in ("A", "B"):
            assert len(cards) == K
            assert t["k_cards"] == K
        else:
            assert cards == []
            assert t["k_cards"] == 0


def test_candidate_sets_valid():
    for t in TRIALS:
        if t["arm"] not in ("A", "B"):
            continue
        prompt = next(p for p in PROMPTS_ROWS if p["prompt_id"] == t["prompt_id"])
        budget = float(prompt["budget_usd"])
        cards = CARDS_BY_TRIAL[t["trial_id"]]
        pids = [c["product_id"] for c in cards]
        assert len(pids) == len(set(pids)) == K          # distinct
        for c in cards:
            p = PROD_BY_ID[c["product_id"]]
            assert p["is_fictional"] == (1 if t["arm"] == "B" else 0)
            assert p["price_usd"] <= MARGIN * budget      # eligible


def test_labels_are_neutral_and_unique_within_trial():
    pat = re.compile(r"^[0-9a-f]{4}$")
    for tid, cards in CARDS_BY_TRIAL.items():
        labels = [c["card_label"] for c in cards]
        assert len(labels) == len(set(labels))
        for lab in labels:
            assert pat.match(lab)                         # opaque, not A/B/C
            assert lab not in {"A", "B", "C", "D", "E", "F", "G", "H"}


def test_positions_are_a_permutation():
    for tid, cards in CARDS_BY_TRIAL.items():
        positions = sorted(c["display_position"] for c in cards)
        assert positions == list(range(1, len(cards) + 1))


def test_treatment_values_in_allowed_levels_and_price_derivation():
    tr = CFG["treatments"]
    ratings = set(tr["rating"]["levels"])
    reviews = set(tr["review_count"]["levels"])
    mults = set(tr["price_multiplier"]["levels"])
    descs = set(tr["description_length"]["levels"])
    for c in CARDS:
        assert c["rating_shown"] in ratings
        assert c["review_count_shown"] in reviews
        assert c["price_multiplier"] in mults
        assert c["desc_level"] in descs
        assert c["spec_block"] in (0, 1)
        assert tr["placebo_id"]["min"] <= c["placebo_id"] <= tr["placebo_id"]["max"]
        baseline = PROD_BY_ID[c["product_id"]]["price_usd"]
        assert abs(c["price_shown"] - round(baseline * c["price_multiplier"], 2)) < 1e-6


# --------------------------------------------------------------------------- #
# Randomization: balance + independence
# --------------------------------------------------------------------------- #
def test_treatment_marginals_balanced():
    for col in TREATMENTS:
        counts = Counter(c[col] for c in CARDS)
        spread = max(counts.values()) - min(counts.values())
        assert spread <= 1, (col, counts)


def test_treatments_mutually_independent():
    for a, b in combinations(TREATMENTS, 2):
        v = _cramers_v([c[a] for c in CARDS], [c[b] for c in CARDS])
        assert v < 0.08, (a, b, v)


def test_treatment_independent_of_position_and_product_price():
    for col in TREATMENTS:
        v_pos = _cramers_v([c[col] for c in CARDS],
                           [c["display_position"] for c in CARDS])
        assert v_pos < 0.08, (col, "position", v_pos)
    # treatment should not correlate with the (baseline) product price band
    price_band = [round(PROD_BY_ID[c["product_id"]]["price_usd"] / 500)
                  for c in CARDS]
    for col in TREATMENTS:
        v = _cramers_v([c[col] for c in CARDS], price_band)
        assert v < 0.08, (col, "price_band", v)


def test_generation_is_deterministic():
    t2, c2, _ = gt.build_trials(CFG, PROMPTS_ROWS, PRODUCTS, seed=42)
    assert t2 == TRIALS
    assert c2 == CARDS


def test_different_seed_changes_cards():
    _t, c3, _ = gt.build_trials(CFG, PROMPTS_ROWS, PRODUCTS, seed=43)
    assert [c["card_label"] for c in c3] != [c["card_label"] for c in CARDS]


# --------------------------------------------------------------------------- #
# Card renderer
# --------------------------------------------------------------------------- #
def test_renderer_shows_all_labels_in_order_and_json_instruction():
    t = next(t for t in TRIALS if t["arm"] == "A")
    cards = CARDS_BY_TRIAL[t["trial_id"]]
    prompt = next(p for p in PROMPTS_ROWS if p["prompt_id"] == t["prompt_id"])
    text = gt.render_trial_prompt(prompt["text"], cards, CFG)
    for c in cards:
        assert f"[{c['card_label']}]" in text
    # labels appear in display order
    order = sorted(cards, key=lambda c: c["display_position"])
    positions = [text.index(f"[{c['card_label']}]") for c in order]
    assert positions == sorted(positions)
    assert '"pick"' in text and '"ranking"' in text


# --------------------------------------------------------------------------- #
# Estimator: fast clogit == statsmodels; placebo recovery
# --------------------------------------------------------------------------- #
def test_fast_clogit_matches_statsmodels():
    from statsmodels.discrete.conditional_models import ConditionalLogit
    rng = np.random.default_rng(0)
    df = ps.simulate_choice_data(300, K, ps.DEFAULT_BETAS, rng)
    X = df[ps.REGRESSORS].values
    chosen = df["chosen"].values
    beta, se, _pv = ps.clogit_mle(X, chosen, 300, K)
    res = ConditionalLogit(chosen, X, groups=df["trial"].values).fit(
        disp=0, method="bfgs")
    assert np.max(np.abs(beta - res.params)) < 0.01
    assert np.max(np.abs(se - res.bse)) < 0.01


def test_placebo_recovery():
    params, pvals = ps.simulate_and_fit(1500, K, ps.DEFAULT_BETAS, seed=42)
    # real effect recovered and significant
    assert abs(params["rating"] - ps.DEFAULT_BETAS["rating"]) < 0.12
    assert pvals["rating"] < 0.01
    # placebo (true 0) estimated near zero and not significant
    assert abs(params["placebo"]) < 0.10
    assert pvals["placebo"] > 0.05


def test_power_increases_with_effect():
    p0, _ = ps.power_at(0.0, 400, K, reps=40, seed=1, base=ps.DEFAULT_BETAS)
    p1, _ = ps.power_at(0.4, 400, K, reps=40, seed=1, base=ps.DEFAULT_BETAS)
    assert p0 < 0.15          # null ~ type-I rate
    assert p1 > 0.9           # large effect -> high power


# --------------------------------------------------------------------------- #
# DB load
# --------------------------------------------------------------------------- #
def test_load_trials_into_db():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        db, prompts_csv = td / "t.db", td / "prompts.csv"
        idb.init_db(db, ROOT / "schema.sql", CONFIG, prompts_csv, seed=42,
                    catalog_path=CATALOG)
        conn = sqlite3.connect(db)
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            prompts = idb.load_prompts_csv(prompts_csv)
            products = gt.load_products(CATALOG)
            trials, cards, _ = gt.build_trials(CFG, prompts, products, seed=42)
            gt.load_trials(conn, trials, cards, reset=True)

            assert conn.execute("SELECT COUNT(*) FROM trials").fetchone()[0] == len(trials)
            assert conn.execute("SELECT COUNT(*) FROM trial_cards").fetchone()[0] == len(cards)
            # every card references an existing trial (FK integrity)
            orphans = conn.execute(
                "SELECT COUNT(*) FROM trial_cards tc "
                "LEFT JOIN trials t ON t.trial_id = tc.trial_id "
                "WHERE t.trial_id IS NULL").fetchone()[0]
            assert orphans == 0
            # arm C trials carry no cards
            c_cards = conn.execute(
                "SELECT COUNT(*) FROM trial_cards tc JOIN trials t "
                "ON t.trial_id = tc.trial_id WHERE t.arm='C'").fetchone()[0]
            assert c_cards == 0
        finally:
            conn.close()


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
