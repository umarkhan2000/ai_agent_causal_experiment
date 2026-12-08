"""run_experiment.py

Phase 4: async API runner. Sends each pending (trial x assistant x repeat) to the
assistant's provider and records the raw result in `runs`. Append-only: raw rows
are never edited.

Safeguards:
  * RESUMABLE   -- skips (trial, assistant, repeat) triples already recorded,
                   using the runs UNIQUE constraint; INSERT OR IGNORE on write.
  * RATE LIMIT  -- a per-provider async limiter spaces requests (requests/min).
  * RETRIES     -- transient exceptions retried with exponential backoff.
  * COST GATE   -- any batch over 500 pending calls refuses to run without
                   --approve, printing the cost estimate first.
  * DRY RUN     -- --dry-run prints the estimate and exits without any API call.

Provider calls go through official SDKs only (anthropic / openai / google-genai),
imported lazily so this module loads (and the cost estimate / tests run) with no
SDKs, no keys, and no network. Never scrape consumer chat apps.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sqlite3
import time
from pathlib import Path

import cost_estimate as ce
import generate_prompts as gp
import generate_trials as gt
import init_db as idb

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "espresso.db"


# --------------------------------------------------------------------------- #
# Assistants in the DB
# --------------------------------------------------------------------------- #
def ensure_assistants(conn: sqlite3.Connection, assistants: list[dict],
                      defaults: dict) -> list[dict]:
    """Upsert assistant rows; return the list with DB-assigned assistant_id."""
    out = []
    for a in assistants:
        temp = a.get("temperature", defaults.get("temperature"))
        system = a.get("system_prompt", defaults.get("system_prompt", ""))
        conn.execute(
            """INSERT INTO assistants(provider, model_id, tool_mode, temperature,
                                      system_prompt, notes)
               VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(provider, model_id, tool_mode, temperature, system_prompt)
               DO UPDATE SET notes=excluded.notes""",
            (a["provider"], a["model_id"], a["tool_mode"], temp, system,
             a.get("notes", "")),
        )
        aid = conn.execute(
            """SELECT assistant_id FROM assistants
               WHERE provider=? AND model_id=? AND tool_mode=? AND temperature=?
                 AND system_prompt=?""",
            (a["provider"], a["model_id"], a["tool_mode"], temp, system),
        ).fetchone()[0]
        a = dict(a)
        a["assistant_id"] = aid
        a["temperature"] = temp
        a["system_prompt"] = system
        out.append(a)
    conn.commit()
    return out


# --------------------------------------------------------------------------- #
# Rate limiter
# --------------------------------------------------------------------------- #
class RateLimiter:
    """Spaces calls to >= one per `interval` seconds (rpm -> interval)."""

    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self._lock = asyncio.Lock()
        self._next = 0.0

    async def wait(self) -> None:
        if self.interval <= 0:
            return
        async with self._lock:
            now = asyncio.get_event_loop().time()
            delay = max(0.0, self._next - now)
            self._next = max(now, self._next) + self.interval
        if delay:
            await asyncio.sleep(delay)


# --------------------------------------------------------------------------- #
# Provider adapters (lazy; real SDK calls). Not exercised offline.
# --------------------------------------------------------------------------- #
def _adapter_anthropic(assistant, message, max_tokens):
    import anthropic
    client = anthropic.Anthropic()
    tools = ([{"type": "web_search_20250305", "name": "web_search"}]
             if assistant["tool_mode"] == "web_search" else [])
    kwargs = dict(model=assistant["model_id"], max_tokens=max_tokens,
                  system=assistant.get("system_prompt", ""),
                  messages=[{"role": "user", "content": message}])
    if tools:
        kwargs["tools"] = tools
    # Anthropic SDK >=2.0 removed `temperature` as a top-level parameter; those
    # models (e.g. claude-haiku-4-5) sample at the API default. Older 1.x SDKs
    # still accept it, so pass it when supported and fall back otherwise.
    try:
        resp = client.messages.create(
            temperature=assistant.get("temperature", 1.0), **kwargs)
    except TypeError:
        resp = client.messages.create(**kwargs)
    text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
    return {"raw_response": text, "raw_json": resp.model_dump_json(),
            "input_tokens": resp.usage.input_tokens,
            "output_tokens": resp.usage.output_tokens}


def _adapter_openai(assistant, message, max_tokens):
    import openai
    client = openai.OpenAI()
    tools = [{"type": "web_search"}] if assistant["tool_mode"] == "web_search" else []
    resp = client.responses.create(
        model=assistant["model_id"], instructions=assistant.get("system_prompt", ""),
        input=message, max_output_tokens=max_tokens,
        temperature=assistant.get("temperature", 1.0),
        tools=tools or None)
    usage = resp.usage
    return {"raw_response": resp.output_text,
            "raw_json": resp.model_dump_json(),
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None)}


def _adapter_google(assistant, message, max_tokens):
    from google import genai
    from google.genai import types
    client = genai.Client()
    tools = [types.Tool(google_search=types.GoogleSearch())] \
        if assistant["tool_mode"] == "web_search" else None
    cfg = types.GenerateContentConfig(
        system_instruction=assistant.get("system_prompt", ""),
        temperature=assistant.get("temperature", 1.0),
        max_output_tokens=max_tokens, tools=tools)
    resp = client.models.generate_content(
        model=assistant["model_id"], contents=message, config=cfg)
    um = resp.usage_metadata
    return {"raw_response": resp.text, "raw_json": resp.model_dump_json(),
            "input_tokens": getattr(um, "prompt_token_count", None),
            "output_tokens": getattr(um, "candidates_token_count", None)}


_ADAPTERS = {"anthropic": _adapter_anthropic, "openai": _adapter_openai,
             "google": _adapter_google}


def make_dispatch(max_tokens: int):
    """Return an async call_fn(assistant, message) -> payload dict using the
    real provider SDKs (run in a thread). Raises on transient errors so the
    retry loop can catch them."""
    async def call_fn(assistant, message):
        adapter = _ADAPTERS[assistant["provider"]]
        payload = await asyncio.to_thread(adapter, assistant, message, max_tokens)
        payload["status"] = "ok"
        return payload
    return call_fn


# --------------------------------------------------------------------------- #
# Core async batch runner
# --------------------------------------------------------------------------- #
async def _call_with_retry(call_fn, task, max_retries):
    delay = 1.0
    for attempt in range(max_retries + 1):
        t0 = asyncio.get_event_loop().time()
        try:
            payload = await call_fn(task["assistant"], task["message"])
            payload["latency_ms"] = int((asyncio.get_event_loop().time() - t0) * 1000)
            return payload
        except Exception as e:  # transient -> backoff; terminal -> record error
            if attempt >= max_retries:
                return {"status": "error", "raw_response": f"{type(e).__name__}: {e}",
                        "raw_json": None, "input_tokens": None,
                        "output_tokens": None,
                        "latency_ms": int((asyncio.get_event_loop().time() - t0) * 1000)}
            await asyncio.sleep(delay)
            delay *= 2


async def run_batch(conn, tasks, call_fn, concurrency=4, rpm=0, max_retries=3,
                    sent_at=None, progress_every=0):
    """Execute tasks concurrently and record each result. Returns a status
    Counter-like dict. Resumable: uses INSERT OR IGNORE on the runs UNIQUE key."""
    sem = asyncio.Semaphore(concurrency)
    limiters = {}
    for t in tasks:
        limiters.setdefault(t["assistant"]["provider"], RateLimiter(rpm))
    write_lock = asyncio.Lock()
    counts = {"ok": 0, "error": 0}
    done = 0

    async def worker(task):
        nonlocal done
        async with sem:
            await limiters[task["assistant"]["provider"]].wait()
            payload = await _call_with_retry(call_fn, task, max_retries)
        async with write_lock:
            conn.execute(
                """INSERT OR IGNORE INTO runs
                     (trial_id, assistant_id, repeat_idx, sent_at, status,
                      raw_response, raw_json, input_tokens, output_tokens, latency_ms)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (task["trial_id"], task["assistant"]["assistant_id"],
                 task["repeat_idx"], sent_at, payload.get("status"),
                 payload.get("raw_response"), payload.get("raw_json"),
                 payload.get("input_tokens"), payload.get("output_tokens"),
                 payload.get("latency_ms")))
            conn.commit()
            counts[payload.get("status", "error")] = \
                counts.get(payload.get("status", "error"), 0) + 1
            done += 1
            if progress_every and done % progress_every == 0:
                print(f"  ... {done}/{len(tasks)} done")

    await asyncio.gather(*(worker(t) for t in tasks))
    return counts


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _keys_present(assistants) -> list[str]:
    env = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY",
           "google": "GOOGLE_API_KEY"}
    missing = []
    for a in assistants:
        var = env.get(a["provider"])
        if var and not os.environ.get(var):
            missing.append(f"{a['provider']} ({var})")
    return sorted(set(missing))


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the experiment batch.")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--config", type=Path, default=ce.DEFAULT_CONFIG)
    ap.add_argument("--catalog", type=Path, default=ce.DEFAULT_CATALOG)
    ap.add_argument("--prompts", type=Path, default=ce.DEFAULT_PROMPTS)
    ap.add_argument("--assistants", type=Path, default=ce.DEFAULT_ASSISTANTS)
    ap.add_argument("--seed", type=int, default=gt.DEFAULT_SEED)
    ap.add_argument("--repeats", type=int, default=10,
                    help="repeats per (trial, assistant); plan 1b uses 10")
    ap.add_argument("--max-trials-per-assistant", type=int, default=200,
                    help="safety pilot cap (200). Use 0 for all 730 trials (full 1b)")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--rpm", type=float, default=60)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--max-output-tokens", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true",
                    help="estimate only; make no API calls")
    ap.add_argument("--approve", action="store_true",
                    help="required to run a batch over 500 calls")
    args = ap.parse_args()

    cfg = gp.load_config(args.config)
    prompts = idb.load_prompts_csv(args.prompts)
    products = gt.load_products(args.catalog)
    assistants_cfg, defaults = ce.load_assistants_cfg(args.assistants)
    max_out = args.max_output_tokens or int(defaults.get("max_output_tokens", 1024))
    max_tpa = args.max_trials_per_assistant or None

    conn = sqlite3.connect(args.db)
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        assistants = ensure_assistants(conn, assistants_cfg, defaults)
        messages = ce.build_all_messages(cfg, prompts, products, seed=args.seed)
        existing = ce.existing_runs(conn)
        tasks = ce.plan_tasks(messages, assistants, args.repeats,
                              max_trials_per_assistant=max_tpa, existing=existing)

        est = ce.estimate_cost(tasks, defaults)
        print(ce.format_estimate(
            est, f"PENDING BATCH (repeats={args.repeats}, "
                 f"max_trials/assistant={max_tpa or 'all'})"))
        n = est["total"]["calls"]
        print(f"\npending calls: {n}  (already recorded: {len(existing)})")

        if args.dry_run:
            print("dry-run: no API calls made.")
            return
        if n == 0:
            print("nothing to do.")
            return
        if n > ce.APPROVAL_THRESHOLD and not args.approve:
            print(f"\nREFUSING: {n} calls exceeds the {ce.APPROVAL_THRESHOLD}-call "
                  f"safety threshold. Re-run with --approve to proceed.")
            return

        missing = _keys_present(assistants)
        if missing:
            print(f"\nREFUSING: missing API keys for: {', '.join(missing)}. "
                  f"Set them and re-run.")
            return

        call_fn = make_dispatch(max_out)
        sent_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        print(f"\nrunning {n} calls (concurrency={args.concurrency}, rpm={args.rpm}) ...")
        counts = asyncio.run(run_batch(
            conn, tasks, call_fn, concurrency=args.concurrency, rpm=args.rpm,
            max_retries=args.max_retries, sent_at=sent_at,
            progress_every=max(1, n // 20)))
        print(f"done: {counts}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
