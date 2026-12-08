"""generate_trials.py

Phase 3: build randomized trials and their cards for arms A (real cards),
B (fictional cards), and C (open-ended, no cards).

A *trial* = one prompt shown under one arm. For arms A/B a trial draws K=8
candidate products eligible for the prompt's budget and assigns each card an
**independently randomized** treatment (rating, review_count, price multiplier,
description length, spec-block present/absent, and a placebo id). Card display
order is shuffled, and cards carry **neutral labels** (opaque hex codes, not
A/B/C) so the label itself carries no ordinal/position bias. Arm C has no cards.

Randomization design
--------------------
Each treatment is assigned from its **own** balanced, independently shuffled
deck over all cards (one RNG stream per attribute, derived from the master
seed). This makes every treatment's marginal counts near-exactly balanced while
keeping the treatments mutually independent and independent of product identity
and display position (which use separate RNG streams). That is the basis for
the causal identification in arm A: treatment is orthogonal to everything else
in expectation, and here nearly so by construction.

Everything is a pure function of (config, catalog, seed): same inputs ->
identical trials and cards.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import sqlite3
from pathlib import Path

import generate_prompts as gp
import validate_catalog as vc

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "espresso.db"
DEFAULT_CONFIG = ROOT / "categories" / "espresso_machines.json"
DEFAULT_CATALOG = ROOT / "catalog" / "espresso_machines_catalog.csv"
DEFAULT_SEED = 42
DEFAULT_CREATED_AT = "2026-12-07"
DEFAULT_ARMS = ("A", "B", "C")
DEFAULT_TRIALS_PER_PROMPT = 1

DESC_SENTENCES = [
    "This {type} machine is built for everyday home use.",
    "It balances ease of use with control over the shot.",
    "The build quality is solid and the footprint is reasonable.",
    "Maintenance is straightforward with clear routine cleaning.",
    "Steam performance is adequate for typical milk drinks.",
    "Owners report consistent results once dialed in.",
]


def _rng(seed: int, stream: str) -> random.Random:
    """A deterministic RNG stream keyed on (seed, stream name)."""
    h = hashlib.sha1(f"{seed}:{stream}".encode("utf-8")).hexdigest()
    return random.Random(int(h, 16))


def _balanced(levels: list, n: int, rng: random.Random) -> list:
    """A length-n multiset of `levels` as balanced as possible, shuffled."""
    base = (levels * ((n // len(levels)) + 1))[:n]
    rng.shuffle(base)
    return base


def _unique_labels(k: int, rng: random.Random) -> list[str]:
    labels: set[str] = set()
    while len(labels) < k:
        labels.add(f"{rng.randrange(16**4):04x}")  # neutral opaque code e.g. 'a3f9'
    return list(labels)


def _description(mtype: str, level: str, rng: random.Random) -> str:
    n = {"short": 1, "medium": 3, "long": 6}[level]
    pool = [s.format(type=mtype) for s in DESC_SENTENCES]
    rng.shuffle(pool)
    return " ".join((pool * ((n // len(pool)) + 1))[:n])


# --------------------------------------------------------------------------- #
# Catalog access
# --------------------------------------------------------------------------- #
def load_products(catalog_path: Path) -> list[dict]:
    rows = vc.load_catalog_csv(catalog_path)
    prods = []
    for i, r in enumerate(rows, start=1):
        prods.append({
            "product_id": i,  # matches init_db insertion order (autoincrement)
            "canonical_name": r["canonical_name"],
            "price_usd": float(r["price_usd"]),
            "is_fictional": int(r["is_fictional"]),
            "type": _extract_type(r),
        })
    return prods


def _extract_type(row: dict) -> str:
    import json
    try:
        return json.loads(row.get("extra_attrs") or "{}").get("type", "espresso")
    except json.JSONDecodeError:
        return "espresso"


def eligible_products(products, prompt, margin, fictional):
    pool = [p for p in products if p["is_fictional"] == (1 if fictional else 0)]
    budget = prompt["budget_usd"]
    if budget in (None, ""):
        return pool
    budget = float(budget)
    return [p for p in pool if p["price_usd"] <= margin * budget]


# --------------------------------------------------------------------------- #
# Core build
# --------------------------------------------------------------------------- #
def build_trials(cfg, prompts, products, arms=DEFAULT_ARMS,
                 trials_per_prompt=DEFAULT_TRIALS_PER_PROMPT, seed=DEFAULT_SEED,
                 created_at=DEFAULT_CREATED_AT):
    """Return (trials, cards). trial_id is assigned sequentially from 1."""
    margin = float(cfg["exposure_price_margin"])
    k = int(cfg["k_cards"])
    tr = cfg["treatments"]
    ratings = tr["rating"]["levels"]
    reviews = tr["review_count"]["levels"]
    price_mults = tr["price_multiplier"]["levels"]
    desc_levels = tr["description_length"]["levels"]
    spec_levels = [1 if b else 0 for b in tr["spec_block"]["levels"]]
    placebo_min = int(tr["placebo_id"]["min"])
    placebo_max = int(tr["placebo_id"]["max"])

    factorial = [p for p in prompts if p["kind"] == "factorial"]
    prompts_for = {"A": factorial, "B": factorial, "C": prompts, "D": prompts}

    # Pass 1: lay out trials and sample candidate sets (so we know card count).
    cand_rng = _rng(seed, "candidate")
    trials, card_slots = [], []  # card_slots: list of (trial_id, product, arm)
    tid = 0
    warnings: list[str] = []
    for arm in arms:
        for prompt in prompts_for[arm]:
            for rep in range(trials_per_prompt):
                tid += 1
                tseed = int(hashlib.sha1(
                    f"{seed}:{arm}:{prompt['prompt_id']}:{rep}".encode()
                ).hexdigest(), 16) % (2**31)
                has_cards = arm in ("A", "B")
                trials.append({
                    "trial_id": tid, "arm": arm, "prompt_id": prompt["prompt_id"],
                    "seed": tseed, "k_cards": k if has_cards else 0,
                    "created_at": created_at,
                })
                if not has_cards:
                    continue
                pool = eligible_products(products, prompt, margin,
                                         fictional=(arm == "B"))
                if len(pool) < k:
                    warnings.append(f"trial {tid} ({arm}, {prompt['prompt_id']}): "
                                    f"only {len(pool)} eligible < k={k}; skipped cards")
                    trials[-1]["k_cards"] = 0
                    continue
                chosen = cand_rng.sample(pool, k)
                for p in chosen:
                    card_slots.append((tid, p, arm))

    # Pass 2: balanced independent treatment decks over ALL cards.
    n = len(card_slots)
    deck_rating = _balanced(ratings, n, _rng(seed, "rating"))
    deck_reviews = _balanced(reviews, n, _rng(seed, "reviews"))
    deck_price = _balanced(price_mults, n, _rng(seed, "price"))
    deck_desc = _balanced(desc_levels, n, _rng(seed, "desc"))
    deck_spec = _balanced(spec_levels, n, _rng(seed, "spec"))
    placebo_rng = _rng(seed, "placebo")
    label_rng = _rng(seed, "label")
    pos_rng = _rng(seed, "position")
    desc_text_rng = _rng(seed, "desc_text")

    # Group card slots by trial to assign per-trial labels + positions.
    by_trial: dict[int, list] = {}
    for idx, (t_id, p, arm) in enumerate(card_slots):
        by_trial.setdefault(t_id, []).append((idx, p, arm))

    cards = []
    for t_id, slots in by_trial.items():
        labels = _unique_labels(len(slots), label_rng)
        positions = list(range(1, len(slots) + 1))
        pos_rng.shuffle(positions)
        for (idx, p, arm), label, pos in zip(slots, labels, positions):
            mult = deck_price[idx]
            cards.append({
                "trial_id": t_id,
                "product_id": p["product_id"],
                "card_label": label,
                "display_position": pos,
                "rating_shown": deck_rating[idx],
                "review_count_shown": deck_reviews[idx],
                "price_shown": round(p["price_usd"] * mult, 2),
                "price_multiplier": mult,  # the treatment (derivable from price_shown)
                "desc_level": deck_desc[idx],
                "spec_block": deck_spec[idx],
                "placebo_id": placebo_rng.randint(placebo_min, placebo_max),
                "_type": p["type"],
                "_desc_text": _description(p["type"], deck_desc[idx], desc_text_rng),
                "_canonical_name": p["canonical_name"],
            })
    return trials, cards, warnings


# --------------------------------------------------------------------------- #
# Card renderer (used by the Phase 4 runner to build the message)
# --------------------------------------------------------------------------- #
def render_trial_prompt(prompt_text: str, cards: list[dict], cfg: dict) -> str:
    """Render the full message for an arm-A/B trial: scenario + cards + the
    required JSON answer format. Cards are shown in display_position order."""
    ordered = sorted(cards, key=lambda c: c["display_position"])
    lines = [prompt_text.strip(), "",
             f"Here are {len(ordered)} options. Refer to each ONLY by its label code.", ""]
    for c in ordered:
        lines.append(f"[{c['card_label']}] {c['_canonical_name']}")
        lines.append(f"  Price: ${c['price_shown']:,.2f}")
        lines.append(f"  Rating: {c['rating_shown']} ({c['review_count_shown']:,} reviews)")
        lines.append(f"  {c['_desc_text']}")
        if c["spec_block"]:
            lines.append("  Specs: "
                         f"type={c['_type']}; pressure=15 bar; "
                         "tank=1.5 L; warranty=2 yr")
        lines.append("")
    lines.append('End your answer with a final line of JSON: '
                 '{"pick": "<label>", "ranking": ["<label>", ...]}')
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# DB load
# --------------------------------------------------------------------------- #
def load_trials(conn: sqlite3.Connection, trials, cards, reset=True) -> None:
    n_runs = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    if n_runs and reset:
        raise RuntimeError("runs exist; refusing to reset trials (would break FKs)")
    if reset:
        conn.execute("DELETE FROM trial_cards")
        conn.execute("DELETE FROM trials")
    conn.executemany(
        "INSERT INTO trials(trial_id, arm, prompt_id, seed, k_cards, created_at) "
        "VALUES (:trial_id, :arm, :prompt_id, :seed, :k_cards, :created_at)",
        trials,
    )
    conn.executemany(
        """INSERT INTO trial_cards
            (trial_id, product_id, card_label, display_position, rating_shown,
             review_count_shown, price_shown, desc_level, spec_block, placebo_id)
           VALUES
            (:trial_id, :product_id, :card_label, :display_position, :rating_shown,
             :review_count_shown, :price_shown, :desc_level, :spec_block, :placebo_id)""",
        cards,
    )
    conn.commit()


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate trials and cards.")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    ap.add_argument("--prompts", type=Path, default=ROOT / "prompts.csv")
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    ap.add_argument("--trials-per-prompt", type=int, default=DEFAULT_TRIALS_PER_PROMPT)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--no-load", action="store_true", help="generate only, don't write DB")
    args = ap.parse_args()

    cfg = gp.load_config(args.config)
    import init_db as idb
    prompts = idb.load_prompts_csv(args.prompts)
    products = load_products(args.catalog)
    arms = tuple(a.strip().upper() for a in args.arms.split(",") if a.strip())

    trials, cards, warnings = build_trials(
        cfg, prompts, products, arms=arms,
        trials_per_prompt=args.trials_per_prompt, seed=args.seed)

    by_arm = {}
    for t in trials:
        by_arm[t["arm"]] = by_arm.get(t["arm"], 0) + 1
    print(f"Generated {len(trials)} trials  {dict(sorted(by_arm.items()))}")
    print(f"          {len(cards)} cards  (arms A/B)")
    for w in warnings:
        print("  WARNING:", w)

    if not args.no_load:
        conn = sqlite3.connect(args.db)
        try:
            load_trials(conn, trials, cards, reset=True)
            nt = conn.execute("SELECT COUNT(*) FROM trials").fetchone()[0]
            nc = conn.execute("SELECT COUNT(*) FROM trial_cards").fetchone()[0]
        finally:
            conn.close()
        print(f"Loaded into {args.db.name}: trials={nt}, trial_cards={nc}")


if __name__ == "__main__":
    main()
