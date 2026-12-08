"""make_fixture.py

Populate the DB with SYNTHETIC runs + mentions under a known data-generating
process, so the Phase 6 analysis can be validated before any real API data
exists. This is a dry-run harness, NOT real data: every run is marked with
raw_response='FIXTURE' and status 'ok'.

The DGP is built to exercise the analysis:
  * arms A/B choice: utility = sum(beta * coded treatment) + brand_prior (arm A
    only; arm B fictional has none) + Gumbel noise; the argmax card is chosen.
    The placebo's true beta is 0.
  * a per-product brand_prior is CORRELATED with baseline rating/reviews, so it
    confounds the OBSERVATIONAL arm C but is absorbed by product FE in arm A --
    which is exactly how the A-vs-C bias comparison should behave.
  * arm C: each eligible product is recommended with a probability driven by its
    baseline attributes PLUS the same brand_prior -> inflated (biased) rating
    association relative to the causal arm-A effect.

Refuses to run if non-fixture runs already exist (so it can never overwrite real
data) unless --force.
"""

from __future__ import annotations

import argparse
import math
import sqlite3
from pathlib import Path

import numpy as np

import generate_prompts as gp

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "espresso.db"
DEFAULT_CONFIG = ROOT / "categories" / "espresso_machines.json"
DESC_CODE = {"short": -1.0, "medium": 0.0, "long": 1.0}

# Causal treatment effects (coded scale). placebo == 0 by construction.
BASE_BETAS = {"rating": 0.6, "reviews": 0.3, "price": -0.5, "desc": 0.2,
              "spec": 0.4, "placebo": 0.0}
# Per-assistant tweak (heterogeneity): assistant 2 weights rating more.
ASSISTANT_BETAS = [BASE_BETAS, {**BASE_BETAS, "rating": 0.95}]


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def _ensure_assistants(conn, n):
    for i in range(1, n + 1):
        conn.execute(
            "INSERT OR IGNORE INTO assistants(provider, model_id, tool_mode, "
            "temperature, system_prompt) VALUES (?,?,?,?,?)",
            ("fixture", f"fixture-model-{i}", "none", 1.0, "fixture"))
    conn.commit()
    return [r[0] for r in conn.execute(
        "SELECT assistant_id FROM assistants WHERE provider='fixture' "
        "ORDER BY assistant_id").fetchall()][:n]


def _brand_priors(conn, rng):
    priors = {}
    for pid, rating, rc in conn.execute(
            "SELECT product_id, rating, review_count FROM products"):
        rc_code = math.log10(max(rc or 1, 1)) - math.log10(500)
        r_code = ((rating or 4.2) - 4.2) / 0.4
        priors[pid] = 0.7 * r_code + 0.5 * rc_code + rng.normal(0, 0.3)
    return priors


def make_fixture(conn, cfg, seed=7, n_assistants=2, repeats=5,
                 arms=("A", "C"), max_trials=None, force=False) -> dict:
    n_real = conn.execute(
        "SELECT COUNT(*) FROM runs WHERE raw_response IS NOT 'FIXTURE' "
        "OR raw_response IS NULL").fetchone()[0]
    if n_real and not force:
        raise RuntimeError(f"{n_real} non-fixture runs exist; refusing (use force=True)")
    conn.execute("DELETE FROM mentions WHERE extractor_version='fixture'")
    conn.execute("DELETE FROM parsed_runs")
    conn.execute("DELETE FROM runs WHERE raw_response='FIXTURE'")
    conn.commit()

    rng = np.random.default_rng(seed)
    margin = float(cfg["exposure_price_margin"])
    assistant_ids = _ensure_assistants(conn, n_assistants)
    priors = _brand_priors(conn, rng)

    # cards per trial (arms A/B)
    cards = {}
    for (tid, pid, pos, rshown, rc, pshown, desc, spec, base) in conn.execute(
            """SELECT tc.trial_id, tc.product_id, tc.display_position,
                      tc.rating_shown, tc.review_count_shown, tc.price_shown,
                      tc.desc_level, tc.spec_block, p.price_usd
               FROM trial_cards tc JOIN products p ON p.product_id=tc.product_id"""):
        code = {"rating": (rshown - 4.2) / 0.4,
                "reviews": math.log10(max(rc, 1)) - math.log10(500),
                "price": (pshown / base - 1.0) / 0.2,
                "desc": DESC_CODE.get(desc, 0.0), "spec": float(spec),
                "placebo": 0.0}
        cards.setdefault(tid, []).append({"pid": pid, "pos": pos, "code": code})

    trials = conn.execute(
        "SELECT trial_id, arm, prompt_id FROM trials ORDER BY trial_id").fetchall()
    prompt_budget = dict(conn.execute(
        "SELECT prompt_id, budget_usd FROM prompts").fetchall())
    real_products = conn.execute(
        "SELECT product_id, rating, review_count, price_usd FROM products "
        "WHERE is_fictional=0").fetchall()

    counts = {"runs": 0, "mentions": 0}
    seen_by_arm = {}
    for tid, arm, prompt_id in trials:
        if arm not in arms:
            continue
        seen_by_arm[arm] = seen_by_arm.get(arm, 0) + 1
        if max_trials and seen_by_arm[arm] > max_trials:
            continue
        for ai, aid in enumerate(assistant_ids):
            betas = ASSISTANT_BETAS[ai % len(ASSISTANT_BETAS)]
            for rep in range(repeats):
                cur = conn.execute(
                    "INSERT INTO runs(trial_id, assistant_id, repeat_idx, status, "
                    "raw_response) VALUES (?,?,?,?,'FIXTURE')",
                    (tid, aid, rep, "ok"))
                run_id = cur.lastrowid
                counts["runs"] += 1
                if arm in ("A", "B"):
                    _emit_choice(conn, run_id, cards.get(tid, []), betas, priors,
                                 arm, rng)
                    counts["mentions"] += 1
                else:
                    counts["mentions"] += _emit_openended(
                        conn, run_id, prompt_budget.get(prompt_id), real_products,
                        priors, margin, rng)
    conn.commit()
    return counts


def _emit_choice(conn, run_id, cards, betas, priors, arm, rng):
    if not cards:
        return
    utils = []
    for c in cards:
        u = sum(betas[k] * c["code"][k] for k in betas)
        if arm == "A":
            u += priors.get(c["pid"], 0.0)
        u += rng.gumbel(0.0, 1.0)
        utils.append(u)
    win = int(np.argmax(utils))
    c = cards[win]
    conn.execute(
        "INSERT INTO mentions(run_id, product_id, raw_name, card_label, position, "
        "is_top_pick, match_confidence, extractor_version) "
        "VALUES (?,?,?,?,?,?,?, 'fixture')",
        (run_id, c["pid"], None, f"cd{win:02d}", 1, 1, 1.0))


def _emit_openended(conn, run_id, budget, products, priors, margin, rng):
    n = 0
    for pid, rating, rc, price in products:
        if budget is not None and price > margin * float(budget):
            continue
        r_code = ((rating or 4.2) - 4.2) / 0.4
        rc_code = math.log10(max(rc or 1, 1)) - math.log10(500)
        logit = -2.0 + 0.6 * r_code + 0.3 * rc_code + priors.get(pid, 0.0)
        if rng.random() < _sigmoid(logit):
            conn.execute(
                "INSERT INTO mentions(run_id, product_id, raw_name, card_label, "
                "position, is_top_pick, match_confidence, extractor_version) "
                "VALUES (?,?,?,?,?,?,?, 'fixture')",
                (run_id, pid, None, None, n + 1, 1 if n == 0 else 0, 0.9))
            n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description="Populate synthetic fixture data.")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--assistants", type=int, default=2)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--arms", default="A,C")
    ap.add_argument("--max-trials", type=int, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = gp.load_config(args.config)
    arms = tuple(a.strip().upper() for a in args.arms.split(",") if a.strip())
    conn = sqlite3.connect(args.db)
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        counts = make_fixture(conn, cfg, seed=args.seed, n_assistants=args.assistants,
                              repeats=args.repeats, arms=arms,
                              max_trials=args.max_trials, force=args.force)
    finally:
        conn.close()
    print(f"FIXTURE (synthetic) written: {counts}")


if __name__ == "__main__":
    main()
