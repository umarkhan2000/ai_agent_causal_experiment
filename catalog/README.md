# Catalog

`espresso_machines_catalog.csv` — the product catalog loaded into the `products`
table. 71 real products + 22 fictional (`is_fictional=1`) = 93 rows.

## Files

- `espresso_machines_catalog.csv` — the catalog (the loadable artifact).
- `build_espresso_catalog.py` — deterministic generator that produces the CSV
  from a curated product list. Re-run with `python catalog/build_espresso_catalog.py`.

## Columns

`category, brand, model, canonical_name, aliases (JSON), price_usd, rating,
review_count, description_len, has_product_schema, has_review_schema, has_gtin,
n_retailers, release_year, extra_attrs (JSON), is_fictional, source_url,
collected_at`

`canonical_name` is unique (`"{brand} {model}"`). `extra_attrs` carries
`type`, `built_in_grinder`, and `retail_class`.

## Provenance — read before using in a real run

**The brands and models are real, existing espresso machines.** The numeric
attributes (`price_usd`, `rating`, `review_count`, `n_retailers`,
`description_len`) and the structured-data flags (`has_*_schema`, `has_gtin`)
are **realistic representative baselines assembled from general knowledge, not
live-verified measurements.** Live retail prices and ratings drift daily.

Why this is acceptable for the harness:

- Arms **A** and **B** *overwrite* these baselines with experimentally assigned,
  randomized values per card. Baselines are used only for (a) candidate-set
  **budget eligibility** and (b) the observational arm-**C** catalog that picks
  are matched against.
- The fictional rows use **invented** brands/models precisely so arm B does not
  depend on any real-world values.

**Before a production data run:** refresh the real-product numeric columns
against live sources (manufacturer + major retailers), set `collected_at` to the
collection date, re-run `validate_catalog.py`, and reload. Do **not** publish
these baseline numbers as factual claims about the real products.

## Validate / load

```bash
python validate_catalog.py          # prints the validation report; exits 1 on errors
python init_db.py                    # validates, then loads products (refuses on errors)
```
