"""init_db.py

Create the SQLite DB from schema.sql, seed `config` from the category JSON, and
load prompts.csv into `prompts`. Generates prompts.csv first (deterministically)
if it is missing. If a catalog CSV is present, it is validated and loaded into
`products` (load is refused if the validator reports any errors).

Idempotent: schema objects use IF NOT EXISTS; config, prompts and products are
upserted.
"""

from __future__ import annotations

import argparse
import csv
import sqlite3
from pathlib import Path

import generate_prompts as gp
import validate_catalog as vc

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "espresso.db"
DEFAULT_SCHEMA = ROOT / "schema.sql"
DEFAULT_CONFIG = ROOT / "categories" / "espresso_machines.json"
DEFAULT_PROMPTS = ROOT / "prompts.csv"
DEFAULT_CATALOG = ROOT / "catalog" / "espresso_machines_catalog.csv"

PRODUCT_COLUMNS = [
    "category", "brand", "model", "canonical_name", "aliases", "price_usd",
    "rating", "review_count", "description_len", "has_product_schema",
    "has_review_schema", "has_gtin", "n_retailers", "release_year",
    "extra_attrs", "is_fictional", "source_url", "collected_at",
]


def _nullable(v: str):
    return None if v == "" else v


def load_prompts_csv(path: Path) -> list[dict]:
    with open(path, "r", newline="", encoding="utf-8") as fh:
        rows = []
        for row in csv.DictReader(fh):
            row = {k: _nullable(v) for k, v in row.items()}
            if row["budget_usd"] is not None:
                row["budget_usd"] = float(row["budget_usd"])
            rows.append(row)
    return rows


def load_catalog(conn: sqlite3.Connection, catalog_path: Path, cfg: dict) -> int:
    """Validate then upsert the catalog into `products`. Refuses on errors."""
    rows = vc.load_catalog_csv(catalog_path)
    errors, warnings, report = vc.validate(rows, cfg)
    if errors:
        print(report)
        raise ValueError(f"catalog validation failed with {len(errors)} error(s); "
                         f"not loaded")
    if warnings:
        print(f"catalog validation: {len(warnings)} warning(s) (non-fatal)")

    def _row(r: dict) -> dict:
        out = {k: (r.get(k) if str(r.get(k, "")).strip() != "" else None)
               for k in PRODUCT_COLUMNS}
        for k in ("price_usd", "rating"):
            if out[k] is not None:
                out[k] = float(out[k])
        for k in ("review_count", "description_len", "has_product_schema",
                  "has_review_schema", "has_gtin", "n_retailers", "release_year",
                  "is_fictional"):
            if out[k] is not None:
                out[k] = int(out[k])
        return out

    conn.executemany(
        """
        INSERT INTO products
            (category, brand, model, canonical_name, aliases, price_usd, rating,
             review_count, description_len, has_product_schema, has_review_schema,
             has_gtin, n_retailers, release_year, extra_attrs, is_fictional,
             source_url, collected_at)
        VALUES
            (:category, :brand, :model, :canonical_name, :aliases, :price_usd,
             :rating, :review_count, :description_len, :has_product_schema,
             :has_review_schema, :has_gtin, :n_retailers, :release_year,
             :extra_attrs, :is_fictional, :source_url, :collected_at)
        ON CONFLICT(canonical_name) DO UPDATE SET
            category=excluded.category, brand=excluded.brand, model=excluded.model,
            aliases=excluded.aliases, price_usd=excluded.price_usd,
            rating=excluded.rating, review_count=excluded.review_count,
            description_len=excluded.description_len,
            has_product_schema=excluded.has_product_schema,
            has_review_schema=excluded.has_review_schema, has_gtin=excluded.has_gtin,
            n_retailers=excluded.n_retailers, release_year=excluded.release_year,
            extra_attrs=excluded.extra_attrs, is_fictional=excluded.is_fictional,
            source_url=excluded.source_url, collected_at=excluded.collected_at;
        """,
        [_row(r) for r in rows],
    )
    return len(rows)


def init_db(db_path: Path, schema_path: Path, config_path: Path,
            prompts_path: Path, seed: int = gp.DEFAULT_SEED,
            catalog_path: Path | None = DEFAULT_CATALOG) -> None:
    cfg = gp.load_config(config_path)

    if not prompts_path.exists():
        print(f"{prompts_path.name} not found -- generating (seed={seed}) ...")
        gp.write_csv(gp.generate(cfg, seed=seed), prompts_path)

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys = ON;")
        with open(schema_path, "r", encoding="utf-8") as fh:
            conn.executescript(fh.read())

        conn.executemany(
            "INSERT INTO config(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value;",
            [("category", cfg["category"]),
             ("exposure_price_margin", str(cfg["exposure_price_margin"]))],
        )

        prompts = load_prompts_csv(prompts_path)
        conn.executemany(
            """
            INSERT INTO prompts
                (prompt_id, text, kind, budget_tier, budget_usd, use_case,
                 persona, template_id, format_id, budget_phrasing_id,
                 design_cell, split)
            VALUES
                (:prompt_id, :text, :kind, :budget_tier, :budget_usd, :use_case,
                 :persona, :template_id, :format_id, :budget_phrasing_id,
                 :design_cell, :split)
            ON CONFLICT(prompt_id) DO UPDATE SET
                text=excluded.text, kind=excluded.kind,
                budget_tier=excluded.budget_tier, budget_usd=excluded.budget_usd,
                use_case=excluded.use_case, persona=excluded.persona,
                template_id=excluded.template_id, format_id=excluded.format_id,
                budget_phrasing_id=excluded.budget_phrasing_id,
                design_cell=excluded.design_cell, split=excluded.split;
            """,
            prompts,
        )

        n_products = 0
        if catalog_path is not None and Path(catalog_path).exists():
            n_products = load_catalog(conn, Path(catalog_path), cfg)

        conn.commit()

        n = conn.execute("SELECT COUNT(*) FROM prompts").fetchone()[0]
        n_fac = conn.execute(
            "SELECT COUNT(*) FROM prompts WHERE kind='factorial'").fetchone()[0]
        n_ctl = conn.execute(
            "SELECT COUNT(*) FROM prompts WHERE kind='control'").fetchone()[0]
        n_hold = conn.execute(
            "SELECT COUNT(*) FROM prompts WHERE split='holdout'").fetchone()[0]
        n_real = conn.execute(
            "SELECT COUNT(*) FROM products WHERE is_fictional=0").fetchone()[0]
        n_fic = conn.execute(
            "SELECT COUNT(*) FROM products WHERE is_fictional=1").fetchone()[0]
    finally:
        conn.close()

    print(f"Initialised {db_path.name}")
    print(f"  prompts  : {n}  (factorial={n_fac}, control={n_ctl}, holdout={n_hold})")
    print(f"  products : {n_real + n_fic}  (real={n_real}, fictional={n_fic})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Initialise the SQLite database.")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA)
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    ap.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    ap.add_argument("--no-catalog", action="store_true",
                    help="skip loading the catalog into products")
    ap.add_argument("--seed", type=int, default=gp.DEFAULT_SEED)
    args = ap.parse_args()
    init_db(args.db, args.schema, args.config, args.prompts, seed=args.seed,
            catalog_path=None if args.no_catalog else args.catalog)


if __name__ == "__main__":
    main()
