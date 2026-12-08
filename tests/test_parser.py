"""Tests for the Phase 5 mention parser (arms A/B JSON; arms C/D alias+judge).

Primary:   python -m pytest tests/ -q
Fallback:  python tests/test_parser.py
"""

from __future__ import annotations

import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import generate_prompts as gp        # noqa: E402
import generate_trials as gt         # noqa: E402
import init_db as idb                # noqa: E402
import parse_mentions as pm          # noqa: E402

CONFIG = ROOT / "categories" / "espresso_machines.json"
CATALOG = ROOT / "catalog" / "espresso_machines_catalog.csv"
CFG = gp.load_config(CONFIG)


def _db(td: Path):
    db, prompts_csv = td / "t.db", td / "prompts.csv"
    idb.init_db(db, ROOT / "schema.sql", CONFIG, prompts_csv, seed=42,
                catalog_path=CATALOG)
    conn = sqlite3.connect(db)
    conn.execute("PRAGMA foreign_keys = ON;")
    prompts = idb.load_prompts_csv(prompts_csv)
    products = gt.load_products(CATALOG)
    trials, cards, _ = gt.build_trials(CFG, prompts, products, seed=42)
    gt.load_trials(conn, trials, cards)
    conn.execute("INSERT INTO assistants(provider, model_id, tool_mode, temperature) "
                 "VALUES ('test','m','none',1.0)")
    conn.commit()
    return conn


def _pid(conn, canonical):
    return conn.execute("SELECT product_id FROM products WHERE canonical_name=?",
                        (canonical,)).fetchone()[0]


# --------------------------------------------------------------------------- #
# Normalization + JSON extraction
# --------------------------------------------------------------------------- #
def test_normalize():
    assert pm.normalize("De'Longhi  EC-685!") == "de longhi ec 685"


def test_extract_final_json_tolerates_fences_and_trailing_text():
    txt = ('Sure!\n```json\n{"pick": "ab12", "ranking": ["ab12","cd34"]}\n```\n'
           'Hope that helps.')
    obj = pm.extract_final_json(txt)
    assert obj["pick"] == "ab12" and obj["ranking"] == ["ab12", "cd34"]
    assert pm.extract_final_json("no json here") is None


# --------------------------------------------------------------------------- #
# Arms A/B
# --------------------------------------------------------------------------- #
def test_parse_ab_maps_labels_and_flags_off_catalog():
    labels_to_pid = {"aaaa": 10, "bbbb": 20}
    raw = 'I like these.\n{"pick": "bbbb", "ranking": ["bbbb", "aaaa", "zzzz"]}'
    mentions = pm.parse_ab(raw, labels_to_pid)
    assert [m["product_id"] for m in mentions] == [20, 10, None]
    assert [m["position"] for m in mentions] == [1, 2, 3]
    assert mentions[0]["is_top_pick"] == 1 and mentions[1]["is_top_pick"] == 0
    assert mentions[0]["card_label"] == "bbbb"
    assert mentions[2]["match_confidence"] == 0.0   # invented label -> off-catalog


def test_parse_ab_pick_only_when_no_ranking():
    m = pm.parse_ab('{"pick": "aaaa"}', {"aaaa": 5})
    assert len(m) == 1 and m[0]["product_id"] == 5 and m[0]["is_top_pick"] == 1


# --------------------------------------------------------------------------- #
# Arms C/D: alias match
# --------------------------------------------------------------------------- #
def test_alias_scan_matches_catalog_names():
    with tempfile.TemporaryDirectory() as td:
        conn = _db(Path(td))
        try:
            products = pm.load_real_products(conn)
            index, brands = pm.build_alias_index(products)
            text = "I'd go with the Gaggia Classic Pro, or maybe the Rancilio Silvia."
            mentions = pm.parse_cd(text, index, brands, judge_results=None)
            pids = {m["product_id"] for m in mentions}
            assert _pid(conn, "Gaggia Classic Pro") in pids
            assert _pid(conn, "Rancilio Silvia") in pids
            # ranked by order of appearance; first is top pick
            assert mentions[0]["product_id"] == _pid(conn, "Gaggia Classic Pro")
            assert mentions[0]["is_top_pick"] == 1
        finally:
            conn.close()


# --------------------------------------------------------------------------- #
# Judge: dedup + cache + batching
# --------------------------------------------------------------------------- #
def _fake_judge(calls, mapping=None):
    mapping = mapping or {}

    def jf(batch, shortlist, model_id):
        calls.append(list(batch))
        return [{"raw_name": n,
                 "product_id": mapping.get(pm.normalize(n)),
                 "confidence": 0.5} for n in batch]
    return jf


def test_judge_dedups_and_batches():
    calls = []
    jf = _fake_judge(calls)
    names = [f"Name {i}" for i in range(25)] + ["Name 0"]  # 25 unique + 1 dup
    results, new = pm.judge_names(names, jf, cache={}, shortlist=[],
                                  model_id="m", batch_size=20)
    assert len(calls) == 2                      # 25 unique -> ceil(25/20)=2 batches
    assert sum(len(b) for b in calls) == 25     # deduped
    assert len(results) == 25


def test_judge_uses_cache_and_skips_calls():
    calls = []
    jf = _fake_judge(calls)
    cache = {pm.normalize("Foo"): (7, 0.9)}
    results, new = pm.judge_names(["Foo", "Bar"], jf, cache=cache, shortlist=[],
                                  model_id="m", batch_size=20)
    assert calls == [["Bar"]]                   # Foo served from cache
    assert results[pm.normalize("Foo")] == (7, 0.9)
    assert pm.normalize("Bar") in new


# --------------------------------------------------------------------------- #
# End-to-end parse_all on synthetic runs
# --------------------------------------------------------------------------- #
def test_parse_all_end_to_end_and_resumable():
    with tempfile.TemporaryDirectory() as td:
        conn = _db(Path(td))
        try:
            # an arm-A trial + two of its labels
            a_tid = conn.execute(
                "SELECT trial_id FROM trials WHERE arm='A' ORDER BY trial_id "
                "LIMIT 1").fetchone()[0]
            cards = conn.execute(
                "SELECT card_label, product_id FROM trial_cards WHERE trial_id=? "
                "ORDER BY display_position LIMIT 2", (a_tid,)).fetchall()
            (l1, p1), (l2, p2) = cards
            a_raw = f'My pick.\n{{"pick": "{l1}", "ranking": ["{l1}", "{l2}"]}}'

            # an arm-C trial + a free-text answer (alias hit + off-catalog)
            c_tid = conn.execute(
                "SELECT trial_id FROM trials WHERE arm='C' ORDER BY trial_id "
                "LIMIT 1").fetchone()[0]
            c_raw = ("Here are my picks:\n1. Gaggia Classic Pro\n"
                     "2. Acme SuperBrew 9000\n")

            conn.execute("INSERT INTO runs(trial_id, assistant_id, repeat_idx, "
                         "status, raw_response) VALUES (?,1,0,'ok',?)", (a_tid, a_raw))
            conn.execute("INSERT INTO runs(trial_id, assistant_id, repeat_idx, "
                         "status, raw_response) VALUES (?,1,0,'ok',?)", (c_tid, c_raw))
            conn.commit()

            calls = []
            jf = _fake_judge(calls, mapping={})  # Acme -> off-catalog (None)
            counts = pm.parse_all(conn, judge_fn=jf,
                                  judge_cfg={"model_id": "judge"})
            assert counts["runs"] == 2

            # arm A mentions
            a_runid = conn.execute("SELECT run_id FROM runs WHERE trial_id=?",
                                   (a_tid,)).fetchone()[0]
            a_m = conn.execute(
                "SELECT product_id, card_label, extractor_version FROM mentions "
                "WHERE run_id=? ORDER BY position", (a_runid,)).fetchall()
            assert [r[0] for r in a_m] == [p1, p2]
            assert all(r[1] is not None for r in a_m)          # card_label set
            assert all(r[2] == pm.EXTRACTOR_VERSION for r in a_m)

            # arm C mentions: Gaggia matched, Acme off-catalog (NULL)
            c_runid = conn.execute("SELECT run_id FROM runs WHERE trial_id=?",
                                   (c_tid,)).fetchone()[0]
            c_m = conn.execute(
                "SELECT product_id, card_label FROM mentions WHERE run_id=? "
                "ORDER BY position", (c_runid,)).fetchall()
            pids = [r[0] for r in c_m]
            assert _pid(conn, "Gaggia Classic Pro") in pids
            assert None in pids                                 # off-catalog Acme
            assert all(r[1] is None for r in c_m)               # no card_label in C

            # resumable: re-parsing does nothing new
            counts2 = pm.parse_all(conn, judge_fn=jf, judge_cfg={"model_id": "judge"})
            assert counts2["runs"] == 0
        finally:
            conn.close()


def test_estimate_only_returns_judge_plan():
    with tempfile.TemporaryDirectory() as td:
        conn = _db(Path(td))
        try:
            c_tid = conn.execute(
                "SELECT trial_id FROM trials WHERE arm='C' LIMIT 1").fetchone()[0]
            conn.execute("INSERT INTO runs(trial_id, assistant_id, repeat_idx, "
                         "status, raw_response) VALUES (?,1,0,'ok',?)",
                         (c_tid, "1. Acme SuperBrew 9000\n2. Foobar Press X\n"))
            conn.commit()
            est = pm.parse_all(conn, judge_cfg={"price_per_mtok":
                               {"input": 0.8, "output": 4.0}}, estimate_only=True)
            assert est["unique_unmatched_names"] >= 1
            assert est["judge_calls"] >= 1
            assert est["est_usd"] >= 0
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
