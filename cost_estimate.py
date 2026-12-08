"""cost_estimate.py

Estimate the token usage and USD cost of an experiment batch BEFORE spending any
money. The runner (run_experiment.py) imports this module and refuses to execute
any batch over 500 calls unless it is explicitly approved.

Also holds the shared helpers the runner needs (message building, task planning,
arm/tool-mode compatibility), so run_experiment can import from here without a
circular import.

Token estimate is deliberately simple and provider-agnostic: ~4 characters per
token for the input, plus a configured expected output length. It is an estimate
for budgeting, not a billing figure -- confirm provider pricing (in
assistants.json) and expected output length before approving a paid batch.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import generate_prompts as gp
import generate_trials as gt
import init_db as idb

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "categories" / "espresso_machines.json"
DEFAULT_CATALOG = ROOT / "catalog" / "espresso_machines_catalog.csv"
DEFAULT_PROMPTS = ROOT / "prompts.csv"
DEFAULT_ASSISTANTS = ROOT / "assistants.json"
DEFAULT_DB = ROOT / "espresso.db"

APPROVAL_THRESHOLD = 500  # batches larger than this require explicit approval

# Which trial arms each assistant tool_mode is allowed to run.
#   'none'       -> cards shown (A, B) or open-ended training-knowledge (C)
#   'web_search' -> open-ended with the provider search tool (D), never pooled
ASSISTANT_ARMS = {"none": {"A", "B", "C"}, "web_search": {"D"}}

CHARS_PER_TOKEN = 4


# --------------------------------------------------------------------------- #
# Messages
# --------------------------------------------------------------------------- #
def build_all_messages(cfg, prompts, products, seed=gt.DEFAULT_SEED,
                       arms=("A", "B", "C")):
    """Return {trial_id: {'arm','prompt_id','message'}} for the given arms.

    Deterministic from (cfg, catalog, seed) -- the same inputs that generated
    the trials loaded in the DB, so trial_id <-> message is consistent.
    """
    trials, cards, _ = gt.build_trials(cfg, prompts, products, arms=arms, seed=seed)
    cards_by: dict[int, list] = {}
    for c in cards:
        cards_by.setdefault(c["trial_id"], []).append(c)
    ptext = {p["prompt_id"]: p["text"] for p in prompts}
    pfmt = {p["prompt_id"]: (p.get("format_id") or "free") for p in prompts}

    out: dict[int, dict] = {}
    for t in trials:
        if t["arm"] in ("A", "B"):
            msg = gt.render_trial_prompt(ptext[t["prompt_id"]],
                                         cards_by[t["trial_id"]], cfg)
        else:
            msg = ptext[t["prompt_id"]]
        out[t["trial_id"]] = {"arm": t["arm"], "prompt_id": t["prompt_id"],
                              "message": msg, "format_id": pfmt[t["prompt_id"]]}
    return out


# --------------------------------------------------------------------------- #
# Task planning
# --------------------------------------------------------------------------- #
def existing_runs(conn: sqlite3.Connection) -> set:
    """(trial_id, assistant_id, repeat_idx) already recorded (resume support)."""
    try:
        rows = conn.execute(
            "SELECT trial_id, assistant_id, repeat_idx FROM runs").fetchall()
    except sqlite3.OperationalError:
        return set()
    return {(r[0], r[1], r[2]) for r in rows}


def plan_tasks(messages, assistants, repeats, max_trials_per_assistant=None,
               existing=frozenset()):
    """Return the list of pending (assistant, trial, repeat) tasks.

    Skips tasks already present in `existing` (resumability). Each assistant only
    runs trials whose arm is compatible with its tool_mode.
    """
    tasks = []
    for a in assistants:
        arms = ASSISTANT_ARMS.get(a["tool_mode"], set())
        applicable = sorted(tid for tid, m in messages.items() if m["arm"] in arms)
        if max_trials_per_assistant:
            applicable = applicable[:max_trials_per_assistant]
        for tid in applicable:
            for rep in range(repeats):
                key = (tid, a["assistant_id"], rep)
                if key in existing:
                    continue
                tasks.append({"assistant": a, "trial_id": tid,
                              "repeat_idx": rep, "message": messages[tid]["message"],
                              "format_id": messages[tid].get("format_id", "free")})
    return tasks


# --------------------------------------------------------------------------- #
# Cost
# --------------------------------------------------------------------------- #
def _est_tokens(message: str, system: str, expected_out: int) -> tuple[int, int]:
    in_tok = (len(system) + len(message)) // CHARS_PER_TOKEN + 8
    return in_tok, expected_out


def estimate_cost(tasks, defaults) -> dict:
    """Aggregate estimated tokens + USD cost per assistant and overall."""
    expected_out = int(defaults.get("expected_output_tokens", 600))
    system = defaults.get("system_prompt", "")

    per: dict[int, dict] = {}
    for t in tasks:
        a = t["assistant"]
        aid = a["assistant_id"]
        in_tok, out_tok = _est_tokens(t["message"], system, expected_out)
        price = a.get("price_per_mtok", {"input": 0.0, "output": 0.0})
        cost = in_tok / 1e6 * price["input"] + out_tok / 1e6 * price["output"]
        d = per.setdefault(aid, {
            "label": f"{a['provider']}/{a['model_id']} ({a['tool_mode']})",
            "calls": 0, "in_tokens": 0, "out_tokens": 0, "cost": 0.0})
        d["calls"] += 1
        d["in_tokens"] += in_tok
        d["out_tokens"] += out_tok
        d["cost"] += cost

    total = {
        "calls": sum(d["calls"] for d in per.values()),
        "in_tokens": sum(d["in_tokens"] for d in per.values()),
        "out_tokens": sum(d["out_tokens"] for d in per.values()),
        "cost": sum(d["cost"] for d in per.values()),
    }
    return {"per_assistant": per, "total": total}


def estimate_cost_optimized(tasks, defaults, assistants, optimization) -> dict:
    """Optimized estimate applying three honest levers:

      1. per-format output sizing   -- top1/top3 answers are shorter than `free`,
         so bill expected output by the prompt's requested format;
      2. prompt-cache read discount  -- the shared system prompt is identical
         across calls, so bill it at `prompt_cache_read_discount` of input price;
      3. model tiering               -- run the premium (Opus) model on only
         `opus_fraction` of its trials and the cheaper `downgrade_to` model on
         the rest (a QA subsample on the expensive model).
    """
    system = defaults.get("system_prompt", "")
    sys_tok = len(system) // CHARS_PER_TOKEN + 8
    by_format = defaults.get("expected_output_by_format", {})
    flat_out = int(defaults.get("expected_output_tokens", 600))
    cache_disc = float(optimization.get("prompt_cache_read_discount", 1.0))
    opus_frac = float(optimization.get("opus_fraction", 1.0))
    downgrade_to = optimization.get("downgrade_to")
    price_by_model = {a["model_id"]: a.get("price_per_mtok", {"input": 0, "output": 0})
                      for a in assistants}

    total = {"calls": 0, "in_tokens": 0, "out_tokens": 0, "cost": 0.0}
    per: dict[int, dict] = {}
    # deterministic Opus subsample: keep tasks whose index hashes into the fraction
    opus_counter: dict[int, int] = {}
    for t in tasks:
        a = t["assistant"]
        msg_tok = len(t["message"]) // CHARS_PER_TOKEN
        out_tok = int(by_format.get(t.get("format_id", "free"), flat_out))
        price = a.get("price_per_mtok", {"input": 0.0, "output": 0.0})
        model_label = a["model_id"]

        if "opus" in a["model_id"] and downgrade_to and opus_frac < 1.0:
            opus_counter[a["assistant_id"]] = opus_counter.get(a["assistant_id"], 0) + 1
            if (opus_counter[a["assistant_id"]] % round(1 / opus_frac)) != 0:
                price = price_by_model.get(downgrade_to, price)
                model_label = f"{a['model_id']}->{downgrade_to}"

        in_cost = (sys_tok * cache_disc + msg_tok) / 1e6 * price["input"]
        out_cost = out_tok / 1e6 * price["output"]
        d = per.setdefault(model_label, {"label": f"{a['provider']}/{model_label}",
                                         "calls": 0, "in_tokens": 0,
                                         "out_tokens": 0, "cost": 0.0})
        d["calls"] += 1
        d["in_tokens"] += sys_tok + msg_tok
        d["out_tokens"] += out_tok
        d["cost"] += in_cost + out_cost
        total["calls"] += 1
        total["in_tokens"] += sys_tok + msg_tok
        total["out_tokens"] += out_tok
        total["cost"] += in_cost + out_cost
    return {"per_assistant": per, "total": total}


def format_estimate(est: dict, title: str = "") -> str:
    lines = []
    if title:
        lines.append(title)
    lines.append(f"  {'assistant':<42} {'calls':>7} {'in(k)':>9} "
                 f"{'out(k)':>8} {'USD':>10}")
    for d in est["per_assistant"].values():
        lines.append(f"  {d['label']:<42} {d['calls']:>7} "
                     f"{d['in_tokens']/1e3:>9.0f} {d['out_tokens']/1e3:>8.0f} "
                     f"{d['cost']:>10.2f}")
    t = est["total"]
    lines.append(f"  {'TOTAL':<42} {t['calls']:>7} {t['in_tokens']/1e3:>9.0f} "
                 f"{t['out_tokens']/1e3:>8.0f} {t['cost']:>10.2f}")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def load_assistants_cfg(path: Path) -> tuple[list, dict]:
    with open(path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    defaults = cfg.get("defaults", {})
    assistants = []
    for i, a in enumerate(cfg["assistants"], start=1):
        a = dict(a)
        a.setdefault("assistant_id", i)  # provisional id when no DB is used
        a.setdefault("system_prompt", defaults.get("system_prompt", ""))
        assistants.append(a)
    return assistants, defaults


def main() -> None:
    ap = argparse.ArgumentParser(description="Estimate batch token/USD cost.")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    ap.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    ap.add_argument("--assistants", type=Path, default=DEFAULT_ASSISTANTS)
    ap.add_argument("--db", type=Path, default=None,
                    help="if given, subtract already-recorded runs")
    ap.add_argument("--seed", type=int, default=gt.DEFAULT_SEED)
    args = ap.parse_args()

    cfg = gp.load_config(args.config)
    prompts = idb.load_prompts_csv(args.prompts)
    products = gt.load_products(args.catalog)
    assistants, defaults = load_assistants_cfg(args.assistants)
    messages = build_all_messages(cfg, prompts, products, seed=args.seed)

    existing = set()
    if args.db and Path(args.db).exists():
        conn = sqlite3.connect(args.db)
        try:
            existing = existing_runs(conn)
        finally:
            conn.close()

    n_trials = len(messages)
    print("=" * 78)
    print("COST ESTIMATE  (ESTIMATE ONLY -- verify pricing in assistants.json)")
    print("=" * 78)
    print(f"trials available: {n_trials}   assistants: {len(assistants)}   "
          f"expected_output_tokens: {defaults.get('expected_output_tokens')}")
    print(f"approval threshold: batches > {APPROVAL_THRESHOLD} calls need --approve\n")

    scenarios = [
        ("PILOT     (200 trials/assistant x 10 repeats)", 200, 10),
        ("FULL 1b   (all trials x 10 repeats)  <- chosen plan", None, 10),
    ]
    for title, max_tpa, repeats in scenarios:
        tasks = plan_tasks(messages, assistants, repeats,
                           max_trials_per_assistant=max_tpa, existing=existing)
        est = estimate_cost(tasks, defaults)
        gate = "" if est["total"]["calls"] <= APPROVAL_THRESHOLD else "  [needs --approve]"
        print(format_estimate(est, f"{title}{gate}"))
        print()

    full = plan_tasks(messages, assistants, 10, existing=existing)
    full_cost = estimate_cost(full, defaults)["total"]["cost"]
    print(f"CHOSEN PLAN 1b total (all {n_trials} trials x 3 models x 10 repeats): "
          f"{len(full)} calls, ~${full_cost:,.2f}")
    print("  (estimate at placeholder prices -- confirm provider pricing before "
          "running; see estimate_cost_optimized() for further levers.)")


if __name__ == "__main__":
    main()
