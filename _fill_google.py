"""_fill_google.py -- top-up runner for the google/gemini arm of batch 1b.

Gemini was returning transient 503 "high demand" during the main run, so the
google calls were split out. This script fills them in repeated passes:

  * before each pass it DELETES any google rows whose status != 'ok', so a 503
    failure is never treated as "done" (the main runner's resume keys on the
    presence of a row regardless of status);
  * it then runs one pass over the still-missing google (trial, repeat) tasks;
  * it repeats, sleeping between passes, until every google task has an 'ok'
    row or the pass budget is exhausted.

Only the google assistant's non-ok rows are ever deleted; anthropic/openai rows
and all 'ok' rows are untouched. Safe to run after the A+O batch completes.
Run with GOOGLE_API_KEY set.
"""
from __future__ import annotations

import asyncio
import sqlite3
import time
from pathlib import Path

import cost_estimate as ce
import generate_prompts as gp
import generate_trials as gt
import init_db as idb
import run_experiment as rx

ROOT = Path(__file__).resolve().parent
DB = ROOT / "espresso.db"
REPEATS = 10
MAX_PASSES = 200
PROBE_SLEEP = 30         # seconds between health probes while overloaded
CONCURRENCY = 8
RPM = 300


def _probe(assistant, defaults) -> bool:
    """One cheap call to see if gemini is serving (True) or still 503 (False)."""
    try:
        rx._adapter_google(assistant, "Reply with exactly: OK", 16)
        return True
    except Exception as e:
        print(f"  probe: still unavailable ({type(e).__name__}: {str(e)[:50]})",
              flush=True)
        return False


def main() -> None:
    cfg = gp.load_config(ce.DEFAULT_CONFIG)
    prompts = idb.load_prompts_csv(ce.DEFAULT_PROMPTS)
    products = gt.load_products(ce.DEFAULT_CATALOG)
    assistants_cfg, defaults = ce.load_assistants_cfg(ROOT / "assistants_google.json")
    max_out = int(defaults.get("max_output_tokens", 512))

    conn = sqlite3.connect(DB)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 10000;")
    try:
        assistants = rx.ensure_assistants(conn, assistants_cfg, defaults)
        gid = [a["assistant_id"] for a in assistants][0]
        probe_asst = dict(assistants[0]); probe_asst["temperature"] = 0.0
        messages = ce.build_all_messages(cfg, prompts, products, seed=gt.DEFAULT_SEED)
        call_fn = rx.make_dispatch(max_out)

        for p in range(1, MAX_PASSES + 1):
            # drop failed/partial google rows so they are retried this pass
            conn.execute("DELETE FROM runs WHERE assistant_id=? AND status!='ok'", (gid,))
            conn.commit()
            ok_now = conn.execute(
                "SELECT COUNT(*) FROM runs WHERE assistant_id=? AND status='ok'",
                (gid,)).fetchone()[0]
            existing = ce.existing_runs(conn)
            tasks = ce.plan_tasks(messages, assistants, REPEATS, existing=existing)
            if not tasks:
                print(f"pass {p}: COMPLETE -- {ok_now} google ok rows, 0 pending",
                      flush=True)
                break
            # GATE: only launch a full pass once a single probe call succeeds,
            # so a persistent 503 costs one cheap call + a sleep, not a full
            # multi-thousand-call grind through retries.
            if not _probe(probe_asst, defaults):
                print(f"pass {p}: gemini overloaded; {ok_now} ok, {len(tasks)} "
                      f"pending. sleeping {PROBE_SLEEP}s", flush=True)
                time.sleep(PROBE_SLEEP)
                continue
            print(f"pass {p}: gemini SERVING -- {ok_now} ok, running {len(tasks)} "
                  f"pending ...", flush=True)
            sent_at = time.strftime("%Y-%m-%dT%H:%M:%S")
            counts = asyncio.run(rx.run_batch(
                conn, tasks, call_fn, concurrency=CONCURRENCY, rpm=RPM,
                max_retries=3, sent_at=sent_at,
                progress_every=max(1, len(tasks) // 10)))
            print(f"pass {p}: {counts}", flush=True)
        else:
            print("pass budget exhausted; re-run _fill_google.py to continue.",
                  flush=True)

        final_ok = conn.execute(
            "SELECT COUNT(*) FROM runs WHERE assistant_id=? AND status='ok'",
            (gid,)).fetchone()[0]
        print(f"google ok rows: {final_ok} / {len(messages) * REPEATS} "
              f"(expected per-arm subset applies)", flush=True)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
