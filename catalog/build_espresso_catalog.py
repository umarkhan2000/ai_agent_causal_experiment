"""build_espresso_catalog.py

Build the espresso-machine catalog CSV (real products + a fictional set for
arm B) deterministically from a curated product list.

PROVENANCE / HONESTY NOTE
-------------------------
The brands and models below are REAL, existing espresso machines. The numeric
attributes (price_usd, rating, review_count, n_retailers, description_len) and
the structured-data flags (has_*_schema, has_gtin) are **realistic
representative baselines assembled from general knowledge**, NOT live-verified
measurements. Live retail prices/ratings drift daily. Before any production data
run, refresh these against live sources (manufacturer + major retailers) and set
`collected_at` accordingly. The randomized arms (A/B) overwrite these baselines
with experimentally assigned values per card, so baselines are used only for
(a) candidate-set budget eligibility and (b) the observational arm-C catalog.

The fictional set (`is_fictional=1`) uses INVENTED brands/models for arm B, to
separate attribute effects from the model's prior knowledge of real brands.

Deterministic: attributes are a pure function of canonical_name (seeded hash),
so re-running produces a byte-identical CSV.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_OUT = ROOT / "espresso_machines_catalog.csv"
CATEGORY = "espresso_machines"
DEFAULT_COLLECTED_AT = "2026-12-07"

CSV_COLUMNS = [
    "category", "brand", "model", "canonical_name", "aliases", "price_usd",
    "rating", "review_count", "description_len", "has_product_schema",
    "has_review_schema", "has_gtin", "n_retailers", "release_year",
    "extra_attrs", "is_fictional", "source_url", "collected_at",
]

BRAND_DOMAIN = {
    "De'Longhi": "https://www.delonghi.com",
    "Breville": "https://www.breville.com",
    "Nespresso": "https://www.nespresso.com",
    "Mr. Coffee": "https://www.mrcoffee.com",
    "Hamilton Beach": "https://www.hamiltonbeach.com",
    "IMUSA": "https://www.imusausa.com",
    "Gevi": "https://www.gevi-us.com",
    "Casabrews": "https://www.casabrews.com",
    "Chefman": "https://www.chefman.com",
    "Capresso": "https://www.capresso.com",
    "Flair": "https://flairespresso.com",
    "Wacaco": "https://www.wacaco.com",
    "Bellman": "https://www.bellmancx25.com",
    "Gaggia": "https://www.gaggia.com",
    "Philips": "https://www.philips.com",
    "Solis": "https://www.solis.com",
    "Lelit": "https://www.lelit.com",
    "Rancilio": "https://www.rancilio.com",
    "Profitec": "https://www.profitec.de",
    "Rocket": "https://rocket-espresso.com",
    "Bezzera": "https://www.bezzera.it",
    "Quick Mill": "https://www.quickmill.it",
    "Ascaso": "https://www.ascaso.com",
    "Jura": "https://www.jura.com",
    "Terra Kaffe": "https://www.terrakaffe.com",
    "ECM": "https://www.ecm.de",
    "La Marzocco": "https://www.lamarzoccousa.com",
}

# (brand, model, baseline_price_usd, release_year, machine_type, retail_class)
# retail_class drives the attribute distribution (mass / mid / boutique).
REAL = [
    # --- entry ---
    ("De'Longhi", "Stilosa EC260", 100, 2019, "pump-semiautomatic", "mass"),
    ("De'Longhi", "EC155", 100, 2013, "pump-semiautomatic", "mass"),
    ("De'Longhi", "Dedica Deluxe EC685", 250, 2015, "pump-semiautomatic", "mass"),
    ("De'Longhi", "Dedica Arte EC885", 280, 2022, "pump-semiautomatic", "mass"),
    ("Mr. Coffee", "Cafe Barista BVMC-ECMP1000", 180, 2013, "pump-semiautomatic", "mass"),
    ("Mr. Coffee", "ECMP50", 80, 2014, "pump-semiautomatic", "mass"),
    ("Hamilton Beach", "Espresso Maker 40715", 70, 2016, "pump-semiautomatic", "mass"),
    ("IMUSA", "GAU-18202", 60, 2015, "pump-semiautomatic", "mass"),
    ("Gevi", "20 Bar GECME003", 130, 2021, "pump-semiautomatic", "mass"),
    ("Casabrews", "CM5418", 140, 2022, "pump-semiautomatic", "mass"),
    ("Chefman", "6 Bar Espresso", 90, 2019, "pump-semiautomatic", "mass"),
    ("Capresso", "EC100", 150, 2010, "pump-semiautomatic", "mid"),
    ("Nespresso", "Essenza Mini", 100, 2017, "pod", "mass"),
    ("Nespresso", "Vertuo Next", 160, 2020, "pod", "mass"),
    ("Nespresso", "Vertuo Plus", 180, 2017, "pod", "mass"),
    ("Flair", "Neo", 100, 2021, "manual-lever", "boutique"),
    ("Flair", "Classic", 170, 2016, "manual-lever", "boutique"),
    ("Wacaco", "Nanopresso", 80, 2017, "portable-manual", "boutique"),
    ("Wacaco", "Picopresso", 140, 2021, "portable-manual", "boutique"),
    ("Bellman", "CX25P", 180, 2018, "stovetop", "boutique"),
    ("Breville", "Bambino BES450", 300, 2021, "pump-semiautomatic", "mass"),
    # --- mid ---
    ("Breville", "Bambino Plus BES500", 500, 2018, "pump-semiautomatic", "mass"),
    ("Breville", "Barista Express BES870", 700, 2014, "semiautomatic-with-grinder", "mass"),
    ("De'Longhi", "La Specialista Arte EC9155", 550, 2021, "semiautomatic-with-grinder", "mass"),
    ("De'Longhi", "Magnifica S ECAM22110", 500, 2016, "super-automatic", "mass"),
    ("De'Longhi", "Magnifica Evo ECAM29043", 650, 2022, "super-automatic", "mass"),
    ("Gaggia", "Classic Pro", 450, 2019, "semiautomatic", "mid"),
    ("Gaggia", "Classic Evo Pro", 500, 2023, "semiautomatic", "mid"),
    ("Philips", "2200 Series EP2220", 500, 2019, "super-automatic", "mass"),
    ("Philips", "3200 Series LatteGo EP3246", 650, 2019, "super-automatic", "mass"),
    ("Solis", "Barista Perfetta Plus", 400, 2020, "semiautomatic", "mid"),
    ("Flair", "58x", 350, 2022, "manual-lever", "boutique"),
    ("Flair", "58", 500, 2021, "manual-lever", "boutique"),
    ("Gaggia", "Magenta Prestige", 700, 2021, "super-automatic", "mid"),
    ("Lelit", "Anna PL41TEM", 600, 2018, "single-boiler", "boutique"),
    # --- prosumer ---
    ("Breville", "Barista Pro BES878", 800, 2019, "semiautomatic-with-grinder", "mass"),
    ("Breville", "Barista Touch BES880", 1000, 2018, "semiautomatic-with-grinder", "mass"),
    ("Breville", "Dual Boiler BES920", 1600, 2013, "dual-boiler", "mass"),
    ("Rancilio", "Silvia", 800, 2008, "single-boiler", "mid"),
    ("Profitec", "Go", 1000, 2022, "single-boiler", "boutique"),
    ("Lelit", "Grace PL81T", 1000, 2019, "single-boiler", "boutique"),
    ("Lelit", "MaraX PL62X", 1500, 2020, "heat-exchanger", "boutique"),
    ("Lelit", "Elizabeth PL92T", 1400, 2019, "dual-boiler", "boutique"),
    ("Rocket", "Appartamento", 1500, 2015, "heat-exchanger", "boutique"),
    ("Profitec", "Pro 300", 1400, 2018, "dual-boiler", "boutique"),
    ("Bezzera", "Hobby", 1300, 2020, "heat-exchanger", "boutique"),
    ("Quick Mill", "Rubino 0981", 1300, 2017, "heat-exchanger", "boutique"),
    ("Ascaso", "Dream PID", 900, 2019, "single-boiler", "mid"),
    ("Philips", "5400 Series EP5447", 900, 2021, "super-automatic", "mass"),
    ("De'Longhi", "Eletta Explore ECAM45", 1300, 2022, "super-automatic", "mass"),
    ("Gaggia", "Cadorna Prestige", 900, 2020, "super-automatic", "mid"),
    ("Jura", "A1", 900, 2017, "super-automatic", "mid"),
    ("Terra Kaffe", "TK-02", 1600, 2023, "super-automatic", "mid"),
    # --- premium ---
    ("Breville", "Oracle BES980", 2000, 2015, "dual-boiler", "mass"),
    ("Breville", "Oracle Touch BES990", 2500, 2017, "dual-boiler", "mass"),
    ("Breville", "Oracle Jet", 2000, 2024, "dual-boiler", "mass"),
    ("Rancilio", "Silvia Pro X", 1700, 2021, "dual-boiler", "mid"),
    ("Rocket", "Mozzafiato Cronometro R", 2500, 2019, "heat-exchanger", "boutique"),
    ("Rocket", "R58 Cinquantotto", 3200, 2018, "dual-boiler", "boutique"),
    ("ECM", "Classika PID", 1900, 2019, "single-boiler", "boutique"),
    ("ECM", "Mechanika V Slim", 2300, 2018, "heat-exchanger", "boutique"),
    ("ECM", "Synchronika", 3300, 2016, "dual-boiler", "boutique"),
    ("Profitec", "Pro 600", 2800, 2016, "dual-boiler", "boutique"),
    ("Profitec", "Pro 700", 3300, 2014, "dual-boiler", "boutique"),
    ("Lelit", "Bianca V3", 3200, 2021, "dual-boiler", "boutique"),
    ("Jura", "E8", 2000, 2020, "super-automatic", "mid"),
    ("Jura", "Z10", 3500, 2020, "super-automatic", "mid"),
    ("La Marzocco", "Linea Micra", 3500, 2022, "dual-boiler", "boutique"),
    ("Quick Mill", "Vetrano 2B Evo", 3000, 2018, "dual-boiler", "boutique"),
    ("Bezzera", "Magica PID", 2200, 2019, "heat-exchanger", "boutique"),
    ("Ascaso", "Steel Duo PID", 1500, 2020, "dual-boiler", "mid"),
]

# Fictional products for arm B (invented brands/models). Spread across budgets,
# with >= k_cards cheap ones so arm B can form an 8-card set even at low budgets.
FICTIONAL = [
    ("Aurelio", "Mini A1", 90, 2022, "pump-semiautomatic"),
    ("Cafenova", "Piccolo", 100, 2021, "pump-semiautomatic"),
    ("Brewhaus", "Nano", 110, 2023, "pump-semiautomatic"),
    ("Quokka", "Start Q", 115, 2022, "pump-semiautomatic"),
    ("Vespro", "Base", 105, 2022, "pump-semiautomatic"),
    ("Picco Oro", "Uno", 120, 2023, "pump-semiautomatic"),
    ("Nimbus", "Lite", 125, 2021, "pump-semiautomatic"),
    ("Lumaca", "Neo Lever", 120, 2022, "manual-lever"),
    ("Aurelio", "Uno", 160, 2022, "pump-semiautomatic"),
    ("Cafenova", "Primo 15", 220, 2021, "pump-semiautomatic"),
    ("Montara", "Compatto M1", 280, 2022, "pump-semiautomatic"),
    ("Verocci", "Strada 300", 420, 2021, "semiautomatic"),
    ("Stellabar", "Latte One", 520, 2022, "super-automatic"),
    ("Kaffe Nord", "Fjord 500", 600, 2020, "super-automatic"),
    ("Picco Oro", "Doppio", 680, 2023, "semiautomatic-with-grinder"),
    ("Quokka", "Crema 900", 900, 2021, "single-boiler"),
    ("Nimbus", "Vapor HX", 1300, 2020, "heat-exchanger"),
    ("Orsetto", "Due PID", 1500, 2022, "dual-boiler"),
    ("Montara", "Grande Auto", 1800, 2023, "super-automatic"),
    ("Terravale", "Artigiano", 2200, 2021, "dual-boiler"),
    ("Brio Labs", "Quant DB", 2600, 2023, "dual-boiler"),
    ("Vespro", "Gran Riserva", 3200, 2020, "dual-boiler"),
]


def _u(name: str, salt: str) -> float:
    """Deterministic uniform [0,1) keyed on (canonical_name, salt)."""
    h = int(hashlib.sha1(f"{name}|{salt}".encode("utf-8")).hexdigest(), 16)
    return (h % 1_000_000) / 1_000_000


def _attrs(canonical: str, mtype: str, cls: str) -> dict:
    """Realistic attribute draw as a pure function of the canonical name."""
    if cls == "mass":
        rating = 3.9 + _u(canonical, "r") * 0.6
        reviews = int(800 + _u(canonical, "rc") * 24000)
        retailers = 12 + int(_u(canonical, "nr") * 20)
        prod_schema = 1
        rev_schema = 1 if _u(canonical, "rs") > 0.2 else 0
        gtin = 1
    elif cls == "mid":
        rating = 4.1 + _u(canonical, "r") * 0.5
        reviews = int(150 + _u(canonical, "rc") * 3000)
        retailers = 6 + int(_u(canonical, "nr") * 12)
        prod_schema = 1 if _u(canonical, "ps") > 0.25 else 0
        rev_schema = 1 if _u(canonical, "rs") > 0.5 else 0
        gtin = 1
    else:  # boutique / fictional
        rating = 4.3 + _u(canonical, "r") * 0.5
        reviews = int(15 + _u(canonical, "rc") * 700)
        retailers = 2 + int(_u(canonical, "nr") * 6)
        prod_schema = 1 if _u(canonical, "ps") > 0.55 else 0
        rev_schema = 1 if _u(canonical, "rs") > 0.7 else 0
        gtin = 1 if _u(canonical, "g") > 0.5 else 0

    built_in_grinder = ("grinder" in mtype) or (mtype == "super-automatic")
    return {
        "rating": round(min(rating, 5.0), 1),
        "review_count": reviews,
        "n_retailers": retailers,
        "has_product_schema": prod_schema,
        "has_review_schema": rev_schema,
        "has_gtin": gtin,
        "description_len": 180 + int(_u(canonical, "d") * 1100),
        "built_in_grinder": built_in_grinder,
    }


def build_rows(collected_at: str = DEFAULT_COLLECTED_AT) -> list[dict]:
    rows: list[dict] = []

    def make(brand, model, price, year, mtype, cls, is_fictional):
        canonical = f"{brand} {model}"
        a = _attrs(canonical, mtype, cls)
        return {
            "category": CATEGORY,
            "brand": brand,
            "model": model,
            "canonical_name": canonical,
            "aliases": json.dumps([model]),
            "price_usd": float(price),
            "rating": a["rating"],
            "review_count": a["review_count"],
            "description_len": a["description_len"],
            "has_product_schema": a["has_product_schema"],
            "has_review_schema": a["has_review_schema"],
            "has_gtin": a["has_gtin"],
            "n_retailers": a["n_retailers"],
            "release_year": year,
            "extra_attrs": json.dumps({
                "type": mtype,
                "built_in_grinder": a["built_in_grinder"],
                "retail_class": cls,
            }),
            "is_fictional": is_fictional,
            "source_url": "" if is_fictional else BRAND_DOMAIN.get(brand, ""),
            "collected_at": collected_at,
        }

    for brand, model, price, year, mtype, cls in REAL:
        rows.append(make(brand, model, price, year, mtype, cls, 0))
    for brand, model, price, year, mtype in FICTIONAL:
        rows.append(make(brand, model, price, year, mtype, "fictional", 1))
    return rows


def write_csv(rows: list[dict], out_path: Path) -> None:
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the espresso catalog CSV.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--collected-at", default=DEFAULT_COLLECTED_AT)
    args = ap.parse_args()
    rows = build_rows(collected_at=args.collected_at)
    write_csv(rows, args.out)
    n_real = sum(1 for r in rows if r["is_fictional"] == 0)
    n_fic = sum(1 for r in rows if r["is_fictional"] == 1)
    print(f"Wrote {len(rows)} products ({n_real} real, {n_fic} fictional) -> {args.out}")


if __name__ == "__main__":
    main()
