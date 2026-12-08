"""Tests for the Phase 4 runner and cost estimator (fake adapter; no network).

Primary:   python -m pytest tests/ -q
Fallback:  python tests/test_runner.py
"""

from __future__ import annotations

import asyncio
import sqlite3
import sys
import tempfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import generate_prompts as gp        # noqa: E402
import generate_trials as gt         # noqa: E402
import init_db as idb                # noqa: E402
import cost_estimate as ce           # noqa: E402
import run_experiment as run         # noqa: E402

CONFIG = ROOT / "categories" / "espresso_machines.json"
CATALOG = ROOT / "catalog" / "espresso_machines_catalog.csv"
PROMPTS = ROOT / "prompts.csv"
ASSISTANTS = ROOT / "assistants.json"

CFG = gp.load_config(CONFIG)
PROMPTS_ROWS = idb.load_prompts_csv(PROMPTS)
PRODUCTS = gt.load_products(CATALOG)
ASSIST_CFG, DEFAULTS = ce.load_assistants_cfg(ASSISTANTS)
MESSAGES = ce.build_all_messages(CFG, PROMPTS_ROWS, PRODUCTS, seed=42)


# --------------------------------------------------------------------------- #
# Fake async adapter
# --------------------------------------------------------------------------- #
def make_fake(fail_times=0):
    attempts: dict = {}

    async def call_fn(assistant, message):
        attempts[message] = attempts.get(message, 0) + 1
        if attempts[message] <= fail_times:
            raise RuntimeError("transient boom")
        return {"status": "ok", "raw_response": "answer {\"pick\": \"a3f9\"}",
                "raw_json": "{}", "input_tokens": 11, "output_tokens": 7}
    return call_fn, attempts


async def _instant_sleep(*_a, **_k):
    return None


def _fresh_db(td: Path):
    db, prompts_csv = td / "t.db", td / "prompts.csv"
    idb.init_db(db, ROOT / "schema.sql", CONFIG, prompts_csv, seed=42,
                catalog_path=CATALOG)
    conn = sqlite3.connect(db)
    conn.execute("PRAGMA foreign_keys = ON;")
    prompts = idb.load_prompts_csv(prompts_csv)
    products = gt.load_products(CATALOG)
    trials, cards, _ = gt.build_trials(CFG, prompts, products, seed=42)
    gt.load_trials(conn, trials, cards)
    return conn


# --------------------------------------------------------------------------- #
# Messages & planning
# --------------------------------------------------------------------------- #
def test_messages_ab_have_cards_c_is_prompt_text():
    ptext = {p["prompt_id"]: p["text"] for p in PROMPTS_ROWS}
    a = next(m for m in MESSAGES.values() if m["arm"] == "A")
    c = next(m for m in MESSAGES.values() if m["arm"] == "C")
    assert '"pick"' in a["message"] and "[" in a["message"]
    assert c["message"] == ptext[c["prompt_id"]]


def test_plan_task_counts_and_arm_compatibility():
    n_none = sum(1 for a in ASSIST_CFG if a["tool_mode"] == "none")
    tasks = ce.plan_tasks(MESSAGES, ASSIST_CFG, repeats=1,
                          max_trials_per_assistant=200)
    # each 'none' assistant x 200 trials x 1 repeat
    assert len(tasks) == n_none * 200
    # web_search assistant would get 0 here (no arm-D trials)
    ws = [dict(a, tool_mode="web_search") for a in ASSIST_CFG[:1]]
    assert ce.plan_tasks(MESSAGES, ws, repeats=1) == []


def test_plan_respects_existing_runs():
    tasks = ce.plan_tasks(MESSAGES, ASSIST_CFG[:1], repeats=2,
                          max_trials_per_assistant=3)
    assert len(tasks) == 6
    existing = {(tasks[0]["trial_id"], tasks[0]["assistant"]["assistant_id"],
                 tasks[0]["repeat_idx"])}
    tasks2 = ce.plan_tasks(MESSAGES, ASSIST_CFG[:1], repeats=2,
                           max_trials_per_assistant=3, existing=existing)
    assert len(tasks2) == 5


def test_cost_estimate_scales_with_repeats():
    t1 = ce.plan_tasks(MESSAGES, ASSIST_CFG, repeats=1, max_trials_per_assistant=200)
    t3 = ce.plan_tasks(MESSAGES, ASSIST_CFG, repeats=3, max_trials_per_assistant=200)
    e1 = ce.estimate_cost(t1, DEFAULTS)
    e3 = ce.estimate_cost(t3, DEFAULTS)
    assert e1["total"]["cost"] > 0
    assert abs(e3["total"]["cost"] - 3 * e1["total"]["cost"]) < 1e-6


def test_full_batch_exceeds_approval_threshold():
    tasks = ce.plan_tasks(MESSAGES, ASSIST_CFG, repeats=10)
    assert len(tasks) > ce.APPROVAL_THRESHOLD   # => runner requires --approve


# --------------------------------------------------------------------------- #
# ensure_assistants
# --------------------------------------------------------------------------- #
def test_ensure_assistants_idempotent():
    with tempfile.TemporaryDirectory() as td:
        conn = _fresh_db(Path(td))
        try:
            a1 = run.ensure_assistants(conn, ASSIST_CFG, DEFAULTS)
            a2 = run.ensure_assistants(conn, ASSIST_CFG, DEFAULTS)
            assert [a["assistant_id"] for a in a1] == [a["assistant_id"] for a in a2]
            assert conn.execute("SELECT COUNT(*) FROM assistants").fetchone()[0] \
                == len(ASSIST_CFG)
        finally:
            conn.close()


# --------------------------------------------------------------------------- #
# run_batch: insert, resume, retry, error
# --------------------------------------------------------------------------- #
def test_run_batch_inserts_then_resumes():
    with tempfile.TemporaryDirectory() as td:
        conn = _fresh_db(Path(td))
        try:
            assistants = run.ensure_assistants(conn, ASSIST_CFG[:1], DEFAULTS)
            tasks = ce.plan_tasks(MESSAGES, assistants, repeats=2,
                                  max_trials_per_assistant=3,
                                  existing=ce.existing_runs(conn))
            assert len(tasks) == 6
            call_fn, _ = make_fake()
            counts = asyncio.run(run.run_batch(conn, tasks, call_fn,
                                               concurrency=3, rpm=0))
            assert counts["ok"] == 6
            rows = conn.execute(
                "SELECT status, input_tokens FROM runs").fetchall()
            assert len(rows) == 6
            assert all(s == "ok" and it == 11 for s, it in rows)

            # resume: nothing new to do
            tasks2 = ce.plan_tasks(MESSAGES, assistants, repeats=2,
                                   max_trials_per_assistant=3,
                                   existing=ce.existing_runs(conn))
            assert tasks2 == []
        finally:
            conn.close()


def test_run_batch_retries_then_succeeds():
    with tempfile.TemporaryDirectory() as td:
        conn = _fresh_db(Path(td))
        try:
            assistants = run.ensure_assistants(conn, ASSIST_CFG[:1], DEFAULTS)
            tasks = ce.plan_tasks(MESSAGES, assistants, repeats=1,
                                  max_trials_per_assistant=2)
            call_fn, attempts = make_fake(fail_times=2)
            with mock.patch("asyncio.sleep", _instant_sleep):
                counts = asyncio.run(run.run_batch(conn, tasks, call_fn,
                                                   concurrency=2, rpm=0,
                                                   max_retries=3))
            assert counts["ok"] == len(tasks)
            assert all(v == 3 for v in attempts.values())  # 2 fails + 1 success
        finally:
            conn.close()


def test_run_batch_records_error_after_exhausting_retries():
    with tempfile.TemporaryDirectory() as td:
        conn = _fresh_db(Path(td))
        try:
            assistants = run.ensure_assistants(conn, ASSIST_CFG[:1], DEFAULTS)
            tasks = ce.plan_tasks(MESSAGES, assistants, repeats=1,
                                  max_trials_per_assistant=1)
            call_fn, _ = make_fake(fail_times=99)
            with mock.patch("asyncio.sleep", _instant_sleep):
                counts = asyncio.run(run.run_batch(conn, tasks, call_fn,
                                                   concurrency=1, rpm=0,
                                                   max_retries=2))
            assert counts["error"] == len(tasks)
            status, resp = conn.execute(
                "SELECT status, raw_response FROM runs").fetchone()
            assert status == "error" and "RuntimeError" in resp
        finally:
            conn.close()


def test_rate_limiter_spaces_calls():
    async def go():
        limiter = run.RateLimiter(rpm=600)  # 0.1s interval
        loop = asyncio.get_event_loop()
        t0 = loop.time()
        for _ in range(3):
            await limiter.wait()
        return loop.time() - t0
    elapsed = asyncio.run(go())
    assert elapsed >= 0.2 - 1e-3   # 3 calls => >= 2 intervals of 0.1s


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
