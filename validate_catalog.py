"""validate_catalog.py

Validate a catalog CSV before it is loaded into the `products` table.

Checks (per row): required fields, types/ranges, valid JSON for aliases and
extra_attrs, category match, and 0/1 flags. Checks (dataset): unique
canonical_name, real-product count in [50, 200], a fictional set of at least
k_cards (so arm B can form a K-card choice set), and budget-eligibility
coverage -- for every budget value in the config, at least k_cards products
(and at least k_cards *fictional* products, for arm B) must be eligible
(price <= margin * budget).

Returns (errors, warnings, report). Errors are fatal (CLI exits 1); warnings are
surfaced but non-fatal. The loader (init_db.py) refuses to load if there are any
errors.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import generate_prompts as gp

ROOT = Path(__file__).resolve().parent
DEFAULT_CATALOG = ROOT / "catalog" / "espresso_machines_catalog.csv"
DEFAULT_CONFIG = ROOT / "categories" / "espresso_machines.json"

MIN_REAL, MAX_REAL = 50, 200
CURRENT_YEAR = 2026
MIN_YEAR, MAX_YEAR = 1990, CURRENT_YEAR + 1

REQUIRED_NONEMPTY = ["category", "canonical_name", "price_usd", "is_fictional"]
FLAG_COLUMNS = ["has_product_schema", "has_review_schema", "has_gtin"]


def load_catalog_csv(path: Path) -> list[dict]:
    with open(path, "r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _is_int(v) -> bool:
    try:
        int(v)
        return True
    except (TypeError, ValueError):
        return False


def _is_float(v) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def validate(rows: list[dict], cfg: dict) -> tuple[list[str], list[str], str]:
    errors: list[str] = []
    warnings: list[str] = []
    category = cfg["category"]
    margin = float(cfg["exposure_price_margin"])
    k_cards = int(cfg.get("k_cards", 8))

    if not rows:
        return (["catalog is empty"], [], "catalog is empty")

    seen_names: dict[str, int] = {}

    for i, row in enumerate(rows, start=1):
        tag = f"row {i} ({row.get('canonical_name', '?')})"

        for col in REQUIRED_NONEMPTY:
            if not str(row.get(col, "")).strip():
                errors.append(f"{tag}: required field '{col}' is empty")

        if row.get("category") and row["category"] != category:
            errors.append(f"{tag}: category '{row['category']}' != config '{category}'")

        for col in ("brand", "model"):
            if not str(row.get(col, "")).strip():
                warnings.append(f"{tag}: '{col}' is empty")

        name = row.get("canonical_name", "")
        if name:
            if name in seen_names:
                errors.append(f"{tag}: duplicate canonical_name (also row {seen_names[name]})")
            else:
                seen_names[name] = i

        # price
        if _is_float(row.get("price_usd")):
            price = float(row["price_usd"])
            if price <= 0 or price > 100000:
                errors.append(f"{tag}: price_usd {price} out of range (0, 100000]")
        else:
            errors.append(f"{tag}: price_usd '{row.get('price_usd')}' is not numeric")

        # rating
        if _is_float(row.get("rating")) and str(row.get("rating")).strip():
            rating = float(row["rating"])
            if not (0.0 <= rating <= 5.0):
                errors.append(f"{tag}: rating {rating} out of range [0, 5]")
        else:
            errors.append(f"{tag}: rating '{row.get('rating')}' is not numeric")

        # integer counters >= 0
        for col in ("review_count", "description_len", "n_retailers"):
            v = row.get(col)
            if _is_int(v):
                if int(v) < 0:
                    errors.append(f"{tag}: {col} {v} is negative")
            else:
                errors.append(f"{tag}: {col} '{v}' is not an integer")

        # 0/1 flags
        for col in FLAG_COLUMNS + ["is_fictional"]:
            v = row.get(col)
            if not (_is_int(v) and int(v) in (0, 1)):
                errors.append(f"{tag}: {col} '{v}' must be 0 or 1")

        # release_year
        if _is_int(row.get("release_year")):
            yr = int(row["release_year"])
            if not (MIN_YEAR <= yr <= MAX_YEAR):
                errors.append(f"{tag}: release_year {yr} out of range [{MIN_YEAR}, {MAX_YEAR}]")
        elif str(row.get("release_year", "")).strip():
            errors.append(f"{tag}: release_year '{row.get('release_year')}' is not an integer")

        # JSON fields
        for col, kind in (("aliases", list), ("extra_attrs", dict)):
            raw = str(row.get(col, "")).strip()
            if raw:
                try:
                    parsed = json.loads(raw)
                    if not isinstance(parsed, kind):
                        errors.append(f"{tag}: {col} is not a JSON {kind.__name__}")
                except json.JSONDecodeError:
                    errors.append(f"{tag}: {col} is not valid JSON")

        # source_url for real products
        if str(row.get("is_fictional")) == "0" and not str(row.get("source_url", "")).strip():
            warnings.append(f"{tag}: real product has empty source_url")

    # ---- dataset-level ----
    real = [r for r in rows if str(r.get("is_fictional")) == "0"]
    fic = [r for r in rows if str(r.get("is_fictional")) == "1"]

    if not (MIN_REAL <= len(real) <= MAX_REAL):
        errors.append(f"real product count {len(real)} not in [{MIN_REAL}, {MAX_REAL}]")
    if len(fic) < k_cards:
        errors.append(f"fictional count {len(fic)} < k_cards {k_cards} (arm B cannot form a set)")

    # budget-eligibility coverage
    def eligible_count(subset, budget):
        return sum(1 for r in subset
                   if _is_float(r.get("price_usd"))
                   and float(r["price_usd"]) <= margin * budget)

    budgets = sorted({b for vals in cfg["budget_tiers"].values() for b in vals})
    coverage_lines = []
    for b in budgets:
        n_all = eligible_count(rows, b)
        n_fic = eligible_count(fic, b)
        coverage_lines.append(f"    budget ${b:<5} eligible: all={n_all:<3} fictional={n_fic}")
        if n_all < k_cards:
            warnings.append(f"budget ${b}: only {n_all} products eligible (< k_cards {k_cards})")
        if n_fic < k_cards:
            warnings.append(f"budget ${b}: only {n_fic} FICTIONAL products eligible "
                            f"(< k_cards {k_cards}); arm B limited at this budget")

    # ---- report ----
    lines = ["=" * 68, "CATALOG VALIDATION REPORT", "=" * 68,
             f"rows                 : {len(rows)}",
             f"  real               : {len(real)}  (allowed [{MIN_REAL}, {MAX_REAL}])",
             f"  fictional          : {len(fic)}  (need >= k_cards {k_cards})",
             f"unique canonical_name: {len(seen_names)}",
             f"price margin         : {margin}", "",
             "budget eligibility (price <= margin x budget):", *coverage_lines, "",
             f"errors   : {len(errors)}", f"warnings : {len(warnings)}"]
    if errors:
        lines.append("\n-- ERRORS --")
        lines += [f"  * {e}" for e in errors[:50]]
        if len(errors) > 50:
            lines.append(f"  ... and {len(errors) - 50} more")
    if warnings:
        lines.append("\n-- WARNINGS --")
        lines += [f"  * {w}" for w in warnings[:50]]
        if len(warnings) > 50:
            lines.append(f"  ... and {len(warnings) - 50} more")
    lines.append("\nRESULT: " + ("FAIL (errors present)" if errors else "PASS"))
    return errors, warnings, "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Validate a catalog CSV.")
    ap.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = ap.parse_args()

    cfg = gp.load_config(args.config)
    rows = load_catalog_csv(args.catalog)
    errors, _warnings, report = validate(rows, cfg)
    print(report)
    raise SystemExit(1 if errors else 0)


if __name__ == "__main__":
    main()
