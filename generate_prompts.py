"""generate_prompts.py

Deterministically generate the buyer-scenario prompt set and write prompts.csv.

Prompts are ARM-AGNOSTIC: a prompt describes a buyer's situation (budget, use
case, persona). The randomized candidate cards and the arm (A/B/C/D) are
attached later, in Phase 3, when trials are built. Phase 1 only builds prompts.

Design
------
Full factorial over the experimental factors:

    budget_tier (4) x use_case (6) x persona (5) = 120 cells

Two prompts per cell -> 240 factorial prompts, plus the control prompts from the
category config (10) -> 250 total.

Three *design* (phrasing) nuisance factors are varied on top of the factorial
and balanced so they don't confound the experimental factors:

    template_id        (4): casual | spec_sheet | forum_post | one_liner
    budget_phrasing_id (4): under | around | up_to | budget_of
    format_id          (4): top1 | top3 | top5 | free

Balance construction
---------------------
Prompts are placed at positions i = 0..239; each cell occupies two consecutive
positions (2c, 2c+1). With r = i % 4 and block = i // 4:

    template_id        <- r
    format_id          <- (block + 1*r) % 4
    budget_phrasing_id <- (block + 2*r) % 4
    budget_value_index <- (block + 3*r) % 4   (index into the tier's 4 prices)

The coefficients (1,2,3) form a complete set of mutually orthogonal Latin
squares of order 4, so every design-factor marginal is exactly 60 and every
pairwise crosstab among them is exactly 15 -- balance by construction. The two
positions in a cell always get different templates (r differs by 1), so the two
prompts per cell are distinct. The map from the 120 experimental cells to
position-slots is seed-shuffled, decoupling design factors from
budget/use_case/persona (randomization, not a rigid grid).

Holdout: ~10% of factorial prompts marked split='holdout', stratified by budget
tier (6 of 60 per tier). Controls stay 'main'.

Pure function of (config, seed): same seed -> identical prompts.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    pd = None

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "categories" / "espresso_machines.json"
DEFAULT_OUT = ROOT / "prompts.csv"
DEFAULT_SEED = 42

REPEATS_PER_CELL = 2
HOLDOUT_FRACTION = 0.10

CSV_COLUMNS = [
    "prompt_id", "text", "kind", "budget_tier", "budget_usd", "use_case",
    "persona", "template_id", "format_id", "budget_phrasing_id",
    "design_cell", "split",
]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def load_config(path: Path | str) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def prompt_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _norm_ws(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([.,?!])", r"\1", text)
    return text


def render_text(cfg, template, persona, use_case, budget_phrasing, fmt, value):
    noun = cfg["noun"]
    budget_phrase = budget_phrasing["text"].replace("{value}", f"{value:,}")
    rendered = template["text"].format(
        noun=noun,
        noun_cap=noun[0].upper() + noun[1:],
        budget_phrase=budget_phrase,
        persona_context=persona["context"],
        persona_desc=persona["desc"],
        use_case_desc=use_case["desc"],
        format_instruction=fmt["instruction"],
    )
    return _norm_ws(rendered)


# --------------------------------------------------------------------------- #
# Core generation
# --------------------------------------------------------------------------- #
def generate(cfg: dict, seed: int = DEFAULT_SEED) -> list[dict]:
    rng = random.Random(seed)

    tiers = list(cfg["budget_tiers"].keys())
    use_cases = cfg["use_cases"]
    personas = cfg["personas"]
    formats = cfg["formats"]
    phrasings = cfg["budget_phrasings"]
    templates = cfg["templates"]

    # 1. Enumerate the 120 cells and shuffle their slot order.
    cells = [
        {"budget_tier": t, "use_case": uc, "persona": p}
        for t in tiers for uc in use_cases for p in personas
    ]
    rng.shuffle(cells)

    # 2. Two prompts per cell, design factors via orthogonal Latin squares.
    rows: list[dict] = []
    for slot, cell in enumerate(cells):
        uc, persona, tier = cell["use_case"], cell["persona"], cell["budget_tier"]
        tier_values = cfg["budget_tiers"][tier]
        design_cell = f"{tier}|{uc['id']}|{persona['id']}"

        for rep in range(REPEATS_PER_CELL):
            i = slot * REPEATS_PER_CELL + rep
            r, block = i % 4, i // 4
            template = templates[r]
            fmt = formats[(block + 1 * r) % 4]
            phrasing = phrasings[(block + 2 * r) % 4]
            value = tier_values[(block + 3 * r) % 4]

            text = render_text(cfg, template, persona, uc, phrasing, fmt, value)
            rows.append({
                "prompt_id": prompt_hash(text),
                "text": text,
                "kind": "factorial",
                "budget_tier": tier,
                "budget_usd": float(value),
                "use_case": uc["id"],
                "persona": persona["id"],
                "template_id": template["id"],
                "format_id": fmt["id"],
                "budget_phrasing_id": phrasing["id"],
                "design_cell": design_cell,
                "split": "main",
            })

    # 3. Controls.
    for ctrl in cfg["controls"]:
        text = _norm_ws(ctrl["text"])
        rows.append({
            "prompt_id": prompt_hash(text), "text": text, "kind": "control",
            "budget_tier": None, "budget_usd": None, "use_case": None,
            "persona": None, "template_id": None, "format_id": None,
            "budget_phrasing_id": None, "design_cell": None, "split": "main",
        })

    # 4. Stratified holdout over factorial prompts, ~10% per budget tier.
    by_tier: dict[str, list[int]] = {t: [] for t in tiers}
    for idx, row in enumerate(rows):
        if row["kind"] == "factorial":
            by_tier[row["budget_tier"]].append(idx)
    for tier in tiers:
        idxs = sorted(by_tier[tier])
        n_hold = round(len(idxs) * HOLDOUT_FRACTION)
        for idx in rng.sample(idxs, n_hold):
            rows[idx]["split"] = "holdout"

    _validate(rows, cfg)
    return rows


def _validate(rows: list[dict], cfg: dict) -> None:
    texts = [r["text"] for r in rows]
    assert len(texts) == len(set(texts)), "duplicate prompt texts generated"
    cell_counts: dict[str, int] = {}
    for r in rows:
        if r["kind"] == "factorial":
            cell_counts[r["design_cell"]] = cell_counts.get(r["design_cell"], 0) + 1
    n_cells = len(cfg["budget_tiers"]) * len(cfg["use_cases"]) * len(cfg["personas"])
    assert len(cell_counts) == n_cells, "wrong number of design cells"
    assert all(c == REPEATS_PER_CELL for c in cell_counts.values()), \
        "every cell must have exactly 2 prompts"


# --------------------------------------------------------------------------- #
# Output + reporting
# --------------------------------------------------------------------------- #
def write_csv(rows: list[dict], out_path: Path) -> None:
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def balance_report(rows: list[dict]) -> str:
    lines: list[str] = []
    fac = [r for r in rows if r["kind"] == "factorial"]
    ctl = [r for r in rows if r["kind"] == "control"]

    lines.append("=" * 68)
    lines.append("BALANCE REPORT")
    lines.append("=" * 68)
    lines.append(f"total prompts        : {len(rows)}")
    lines.append(f"  factorial          : {len(fac)}")
    lines.append(f"  control            : {len(ctl)}")
    n_hold = sum(1 for r in rows if r["split"] == "holdout")
    lines.append(f"  holdout (of total) : {n_hold} ({100*n_hold/len(rows):.1f}%)")
    lines.append("")

    if pd is None:
        lines.append("(pandas not installed -- install it for marginal/crosstab tables)")
        return "\n".join(lines)

    df = pd.DataFrame(fac)

    def marginal(col: str) -> str:
        vc = df[col].value_counts().sort_index()
        body = "\n".join(f"    {str(k):<16} {v}" for k, v in vc.items())
        spread = f"min={vc.min()} max={vc.max()} spread={vc.max()-vc.min()}"
        return f"  {col} ({spread})\n{body}"

    lines.append("--- MARGINALS (factorial prompts) ---")
    for col in ["template_id", "format_id", "budget_phrasing_id",
                "budget_tier", "use_case", "persona", "split"]:
        lines.append(marginal(col))
        lines.append("")

    lines.append("--- CROSSTABS (factorial prompts) ---")
    for a, b in [("template_id", "format_id"),
                 ("template_id", "budget_phrasing_id"),
                 ("format_id", "budget_phrasing_id"),
                 ("template_id", "budget_tier")]:
        ct = pd.crosstab(df[a], df[b])
        lines.append(f"  {a}  x  {b}")
        for row_line in ct.to_string().splitlines():
            lines.append("    " + row_line)
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate the prompt set.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--no-report", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    rows = generate(cfg, seed=args.seed)
    write_csv(rows, args.out)
    if not args.no_report:
        print(balance_report(rows))
    print(f"\nWrote {len(rows)} prompts -> {args.out}")


if __name__ == "__main__":
    main()
