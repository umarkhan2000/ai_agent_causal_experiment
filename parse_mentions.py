"""parse_mentions.py

Phase 5: extract product mentions from raw run responses into `mentions`.

Two paths, by arm:

  Arms A/B (cards shown)  -- DETERMINISTIC, FREE.
      Parse the final JSON line {"pick": "<label>", "ranking": [...]} and map
      each neutral card_label back to its product_id via trial_cards. A label
      the model invented (not in the card set) is recorded off-catalog
      (product_id NULL). match_confidence = 1.0 for exact label hits.

  Arms C/D (open-ended)   -- ALIAS MATCH FIRST, LLM-JUDGE FALLBACK.
      1. Scan the answer for catalog aliases (free, high precision).
      2. Extract candidate product names the matcher missed.
      3. Send only the still-unmatched names to a cheap LLM judge.
      Mentions the judge cannot map to the catalog are recorded off-catalog.

Cost optimization of the fallback:
  * alias match resolves the common cases for free;
  * the judge uses a cheap model (assistants.json -> "judge");
  * decisions are DEDUPED and CACHED in judge_cache, so each distinct name is
    judged once across the whole dataset;
  * names are BATCHED per judge call.

`extractor_version` is recorded on every mention and in parsed_runs. Parsing is
resumable: runs already parsed at the current version are skipped. Raw rows are
never edited.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import time
from pathlib import Path

import cost_estimate as ce

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "espresso.db"
DEFAULT_ASSISTANTS = ROOT / "assistants.json"
EXTRACTOR_VERSION = "mentions-v1"

# Single-word model/alias tokens that are too generic to match on their own
# (they collide with ordinary words or other products' names).
GENERIC_KEYS = {
    "classic", "pro", "go", "mini", "plus", "evo", "touch", "compact", "base",
    "lite", "uno", "duo", "start", "grande", "deluxe", "arte", "prestige",
    "next", "dream", "grace", "anna", "hobby", "explore",
}


def _usable_key(nk: str) -> bool:
    """A normalized alias/model key is safe to match only if it is multi-word,
    contains a digit, or is a long non-generic single word."""
    if not nk:
        return False
    if " " in nk or any(ch.isdigit() for ch in nk):
        return True
    return len(nk) >= 5 and nk not in GENERIC_KEYS


# --------------------------------------------------------------------------- #
# Normalization + alias index
# --------------------------------------------------------------------------- #
def normalize(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", (s or "").lower())).strip()


def load_real_products(conn: sqlite3.Connection) -> list[dict]:
    rows = conn.execute(
        "SELECT product_id, canonical_name, brand, model, aliases "
        "FROM products WHERE is_fictional=0").fetchall()
    return [{"product_id": r[0], "canonical_name": r[1], "brand": r[2],
             "model": r[3], "aliases": r[4]} for r in rows]


def build_alias_index(products: list[dict]):
    """Return (index: norm_key -> (product_id, confidence, raw_key), brands)."""
    index: dict[str, tuple] = {}
    brands: set[str] = set()

    def add(key: str, conf: float, pid: int, gated: bool):
        nk = normalize(key)
        if not nk or (gated and not _usable_key(nk)):
            return
        if nk not in index or conf > index[nk][1]:
            index[nk] = (pid, conf, key)

    for p in products:
        pid = p["product_id"]
        # canonical + brand+model always include the brand -> safe (multi-word).
        add(p["canonical_name"], 0.97, pid, gated=False)
        if p.get("brand") and p.get("model"):
            add(f"{p['brand']} {p['model']}", 0.97, pid, gated=False)
        if p.get("brand"):
            brands.add(p["brand"])
        # alias / model-only keys are gated to avoid generic-word collisions.
        for a in json.loads(p.get("aliases") or "[]"):
            add(a, 0.90, pid, gated=True)
        if p.get("model"):
            add(p["model"], 0.75, pid, gated=True)
    return index, brands


# --------------------------------------------------------------------------- #
# Arms A/B: JSON + label mapping
# --------------------------------------------------------------------------- #
def extract_final_json(text: str):
    if not text:
        return None
    for m in reversed(re.findall(r"\{[^{}]*\}", text, re.S)):
        try:
            obj = json.loads(m)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and ("pick" in obj or "ranking" in obj):
            return obj
    return None


def parse_ab(raw_response: str, card_label_to_pid: dict[str, int]) -> list[dict]:
    obj = extract_final_json(raw_response)
    mentions: list[dict] = []
    if not obj:
        return mentions
    pick = obj.get("pick")
    ranking = obj.get("ranking") or ([pick] if pick else [])
    seen = set()
    pos = 0
    for label in ranking:
        if not isinstance(label, str) or label in seen:
            continue
        seen.add(label)
        pos += 1
        pid = card_label_to_pid.get(label)
        mentions.append({
            "product_id": pid, "raw_name": label, "card_label": label,
            "position": pos, "is_top_pick": 1 if label == pick or pos == 1 else 0,
            "match_confidence": 1.0 if pid is not None else 0.0,
        })
    return mentions


# --------------------------------------------------------------------------- #
# Arms C/D: alias scan + candidate extraction
# --------------------------------------------------------------------------- #
def alias_scan(text: str, index: dict) -> dict[int, tuple]:
    """product_id -> (first_position, confidence, raw_key)."""
    ntext = " " + normalize(text) + " "
    found: dict[int, tuple] = {}
    for nk, (pid, conf, raw) in index.items():
        pos = ntext.find(" " + nk + " ")
        if pos != -1 and (pid not in found or pos < found[pid][0]):
            found[pid] = (pos, conf, raw)
    return found


_LIST_RE = re.compile(
    r"^\s*(?:[-*]|\d+[.)])\s*\**([A-Z][\w'&.-]*(?:\s+[A-Z0-9][\w'&.-]*){0,4})")


def extract_candidates(text: str, brands: set[str]) -> list[str]:
    cands: list[str] = []
    seen: set[str] = set()

    def add(c: str):
        c = c.strip(" *.-")
        if c and normalize(c) not in seen:
            seen.add(normalize(c))
            cands.append(c)

    for line in (text or "").splitlines():
        m = _LIST_RE.match(line)
        if m:
            add(m.group(1))
    for b in sorted(brands, key=len, reverse=True):
        for m in re.finditer(
                re.escape(b) + r"\s+([A-Z0-9][\w'&.-]*(?:\s+[A-Z0-9][\w'&.-]*){0,3})",
                text or ""):
            add(f"{b} {m.group(1)}")
    return cands


def parse_cd(text: str, index: dict, brands: set[str], judge_results: dict | None,
             pid_to_name: dict | None = None) -> list[dict]:
    """judge_results: norm_name -> (product_id|None, confidence) for names the
    alias matcher missed. If None, no judge was run (alias-only)."""
    order: list[tuple] = []  # (position, product_id, raw_name, conf, is_judge)

    for pid, (pos, conf, raw) in alias_scan(text, index).items():
        order.append((pos, pid, raw, conf, False))

    if judge_results:
        matched_pids = {pid for _, pid, *_ in order}
        ntext = " " + normalize(text) + " "
        for raw in extract_candidates(text, brands):
            nn = normalize(raw)
            if nn not in judge_results:
                continue
            pid, conf = judge_results[nn]
            if pid is not None and pid in matched_pids:
                continue  # already found via alias
            pos = ntext.find(" " + nn + " ")
            pos = pos if pos != -1 else len(ntext)
            order.append((pos, pid, raw, conf, True))
            if pid is not None:
                matched_pids.add(pid)

    order.sort(key=lambda t: t[0])
    mentions = []
    for i, (pos, pid, raw, conf, _is_judge) in enumerate(order, start=1):
        mentions.append({
            "product_id": pid, "raw_name": raw, "card_label": None,
            "position": i, "is_top_pick": 1 if i == 1 else 0,
            "match_confidence": conf,
        })
    return mentions


# --------------------------------------------------------------------------- #
# Judge: cache + batching
# --------------------------------------------------------------------------- #
def load_judge_cache(conn) -> dict:
    cache = {}
    for nn, pid, conf in conn.execute(
            "SELECT raw_name_norm, product_id, confidence FROM judge_cache"):
        cache[nn] = (pid, conf)
    return cache


def save_judge_cache(conn, cache_updates: dict, model_id: str):
    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    conn.executemany(
        "INSERT INTO judge_cache(raw_name_norm, product_id, confidence, model_id, "
        "decided_at) VALUES (?,?,?,?,?) ON CONFLICT(raw_name_norm) DO UPDATE SET "
        "product_id=excluded.product_id, confidence=excluded.confidence, "
        "model_id=excluded.model_id, decided_at=excluded.decided_at",
        [(nn, pid, conf, model_id, ts) for nn, (pid, conf) in cache_updates.items()])


def judge_names(names: list[str], judge_fn, cache: dict, shortlist, model_id,
                batch_size=20):
    """Resolve names via cache, calling judge_fn only for the uncached unique
    ones (batched). Mutates+returns (results, new_decisions)."""
    results, todo, todo_norm = {}, [], set()
    for n in names:
        nn = normalize(n)
        if not nn:
            continue
        if nn in cache:
            results[nn] = cache[nn]
        elif nn not in todo_norm:
            todo_norm.add(nn)
            todo.append(n)
    new_decisions = {}
    for i in range(0, len(todo), batch_size):
        batch = todo[i:i + batch_size]
        for r in judge_fn(batch, shortlist, model_id):
            nn = normalize(r["raw_name"])
            decision = (r.get("product_id"), float(r.get("confidence", 0.6)))
            new_decisions[nn] = decision
            results[nn] = decision
    return results, new_decisions


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def _unparsed_runs(conn, arms):
    qmarks = ",".join("?" * len(arms))
    return conn.execute(
        f"""SELECT r.run_id, r.raw_response, t.trial_id, t.arm
            FROM runs r JOIN trials t ON t.trial_id = r.trial_id
            WHERE r.status='ok' AND t.arm IN ({qmarks})
              AND r.run_id NOT IN (SELECT run_id FROM parsed_runs
                                   WHERE extractor_version=?)""",
        (*arms, EXTRACTOR_VERSION)).fetchall()


def _card_maps(conn) -> dict[int, dict]:
    maps: dict[int, dict] = {}
    for tid, label, pid in conn.execute(
            "SELECT trial_id, card_label, product_id FROM trial_cards"):
        maps.setdefault(tid, {})[label] = pid
    return maps


def parse_all(conn, judge_fn=None, judge_cfg=None, arms=("A", "B", "C", "D"),
              estimate_only=False, batch_size=20) -> dict:
    products = load_real_products(conn)
    index, brands = build_alias_index(products)
    pid_to_name = {p["product_id"]: p["canonical_name"] for p in products}
    shortlist = [{"product_id": p["product_id"],
                  "canonical_name": p["canonical_name"]} for p in products]
    card_maps = _card_maps(conn)
    cache = load_judge_cache(conn)

    rows = _unparsed_runs(conn, arms)

    # Gather the unique unmatched names needing the judge (for estimate + run).
    unmatched_unique: set[str] = set()
    cd_rows = []
    for run_id, raw, tid, arm in rows:
        if arm in ("C", "D"):
            cd_rows.append((run_id, raw, tid, arm))
            matched = {normalize(index[nk][2]) for nk in index
                       if (" " + normalize(raw or "") + " ").find(" " + nk + " ") != -1}
            for cand in extract_candidates(raw or "", brands):
                nn = normalize(cand)
                if nn and nn not in matched and nn not in cache:
                    unmatched_unique.add(nn)

    if estimate_only:
        return _estimate_judge(unmatched_unique, judge_cfg, batch_size,
                               n_runs=len(rows), n_cd=len(cd_rows))

    # Run judge once for all unique unmatched names (cheap model, batched).
    judge_results = dict(cache)
    if judge_fn and unmatched_unique:
        names = sorted(unmatched_unique)
        model_id = (judge_cfg or {}).get("model_id", "judge")
        res, new = judge_names(names, judge_fn, cache, shortlist, model_id,
                               batch_size=batch_size)
        judge_results.update(res)
        if new:
            save_judge_cache(conn, new, model_id)

    ts = time.strftime("%Y-%m-%dT%H:%M:%S")
    counts = {"runs": 0, "mentions": 0, "off_catalog": 0}
    for run_id, raw, tid, arm in rows:
        if arm in ("A", "B"):
            mentions = parse_ab(raw, card_maps.get(tid, {}))
        else:
            mentions = parse_cd(raw, index, brands,
                                judge_results if judge_fn else None, pid_to_name)
        for m in mentions:
            conn.execute(
                """INSERT INTO mentions(run_id, product_id, raw_name, card_label,
                       position, is_top_pick, match_confidence, extractor_version)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (run_id, m["product_id"], m["raw_name"], m["card_label"],
                 m["position"], m["is_top_pick"], m["match_confidence"],
                 EXTRACTOR_VERSION))
            counts["mentions"] += 1
            if m["product_id"] is None:
                counts["off_catalog"] += 1
        conn.execute(
            "INSERT OR IGNORE INTO parsed_runs(run_id, extractor_version, "
            "n_mentions, parsed_at) VALUES (?,?,?,?)",
            (run_id, EXTRACTOR_VERSION, len(mentions), ts))
        counts["runs"] += 1
    conn.commit()
    return counts


def _estimate_judge(unmatched_unique, judge_cfg, batch_size, n_runs, n_cd):
    judge_cfg = judge_cfg or {}
    price = judge_cfg.get("price_per_mtok", {"input": 0.8, "output": 4.0})
    n = len(unmatched_unique)
    calls = (n + batch_size - 1) // batch_size
    # ~ shortlist(~2k tokens) + names; output small per name.
    in_tok = calls * 2000 + sum(len(x) for x in unmatched_unique) // 4
    out_tok = n * 20
    cost = in_tok / 1e6 * price["input"] + out_tok / 1e6 * price["output"]
    return {"runs_to_parse": n_runs, "cd_runs": n_cd,
            "unique_unmatched_names": n, "judge_calls": calls,
            "est_input_tokens": in_tok, "est_output_tokens": out_tok,
            "est_usd": round(cost, 4)}


# --------------------------------------------------------------------------- #
# Real judge adapter (lazy; cheap model). Not exercised offline.
# --------------------------------------------------------------------------- #
def make_judge_dispatch(judge_cfg):
    def judge_fn(names, shortlist, model_id):
        import anthropic
        client = anthropic.Anthropic()
        catalog = "\n".join(f'{s["product_id"]}: {s["canonical_name"]}'
                            for s in shortlist)
        prompt = (
            "Map each candidate product name to a catalog product_id, or null if "
            "it is not in the catalog (off-catalog).\n\nCATALOG:\n" + catalog +
            "\n\nCANDIDATES:\n" + "\n".join(f"- {n}" for n in names) +
            '\n\nReturn ONLY JSON: '
            '[{"raw_name": "...", "product_id": <int|null>, "confidence": <0-1>}]')
        # Anthropic SDK >=2.0 dropped the top-level `temperature` parameter;
        # pass it when the installed SDK accepts it, otherwise fall back.
        _kw = dict(model=model_id, max_tokens=1024,
                   messages=[{"role": "user", "content": prompt}])
        try:
            resp = client.messages.create(
                temperature=judge_cfg.get("temperature", 0.0), **_kw)
        except TypeError:
            resp = client.messages.create(**_kw)
        text = "".join(b.text for b in resp.content
                       if getattr(b, "type", "") == "text")
        m = re.search(r"\[.*\]", text, re.S)
        return json.loads(m.group(0)) if m else []
    return judge_fn


def main() -> None:
    ap = argparse.ArgumentParser(description="Parse run responses into mentions.")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--assistants", type=Path, default=DEFAULT_ASSISTANTS)
    ap.add_argument("--arms", default="A,B,C,D")
    ap.add_argument("--estimate", action="store_true",
                    help="estimate the judge-fallback cost; do not parse")
    ap.add_argument("--no-judge", action="store_true",
                    help="arms C/D: alias match only, skip the LLM judge")
    ap.add_argument("--approve-judge", action="store_true")
    args = ap.parse_args()

    with open(args.assistants, "r", encoding="utf-8") as fh:
        judge_cfg = json.load(fh).get("judge", {})
    batch_size = int(judge_cfg.get("batch_size", 20))
    arms = tuple(a.strip().upper() for a in args.arms.split(",") if a.strip())

    conn = sqlite3.connect(args.db)
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        if args.estimate:
            est = parse_all(conn, judge_cfg=judge_cfg, arms=arms,
                            estimate_only=True, batch_size=batch_size)
            print("JUDGE-FALLBACK ESTIMATE (cost optimization: cheap model + "
                  "dedup/cache + batching)")
            for k, v in est.items():
                print(f"  {k:<24}: {v}")
            if est["judge_calls"] > ce.APPROVAL_THRESHOLD:
                print(f"  [needs --approve-judge: > {ce.APPROVAL_THRESHOLD} calls]")
            return

        judge_fn = None
        if not args.no_judge and ("C" in arms or "D" in arms):
            est = parse_all(conn, judge_cfg=judge_cfg, arms=arms,
                            estimate_only=True, batch_size=batch_size)
            if est["judge_calls"] > ce.APPROVAL_THRESHOLD and not args.approve_judge:
                print(f"REFUSING judge: {est['judge_calls']} calls (est "
                      f"${est['est_usd']}) exceeds {ce.APPROVAL_THRESHOLD}. "
                      f"Re-run with --approve-judge or --no-judge.")
                return
            import os
            if os.environ.get("ANTHROPIC_API_KEY"):
                judge_fn = make_judge_dispatch(judge_cfg)
            else:
                print("note: no ANTHROPIC_API_KEY; parsing C/D with alias match "
                      "only (no judge).")

        counts = parse_all(conn, judge_fn=judge_fn, judge_cfg=judge_cfg, arms=arms,
                           batch_size=batch_size)
        print(f"parsed: {counts}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
