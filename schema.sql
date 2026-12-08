-- schema.sql
-- Project 1: randomized / causal-inference harness measuring which product-card
-- attributes CAUSE an AI assistant to recommend a product.
--
-- Principles:
--   * Raw run rows are append-only and never edited. All cleaning/extraction
--     happens downstream, so source can always be re-derived.
--   * Everything category-specific (tiers, use cases, personas, templates,
--     treatment levels, controls, price margin) lives in
--     categories/<category>.json, NOT here, so the schema is category-agnostic.
--   * The `config` table holds runtime knobs (active category, exposure price
--     margin) read by the `exposure` view, so the margin is one row to change.

PRAGMA foreign_keys = ON;

-- ---------------------------------------------------------------------------
-- Runtime config. Seeded by init_db.py.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS config (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- ---------------------------------------------------------------------------
-- products: the catalog (real + fictional). Populated in Phase 2.
--   is_fictional = 1 for invented brands/models used by arm B.
--   aliases / extra_attrs are JSON strings.
--   price_usd/rating/etc. are the product's BASELINE (real) values; arms A/B
--   show RANDOMIZED values recorded per card in trial_cards, never here.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS products (
    product_id          INTEGER PRIMARY KEY,
    category            TEXT    NOT NULL,
    brand               TEXT,
    model               TEXT,
    canonical_name      TEXT    NOT NULL UNIQUE,
    aliases             TEXT,                     -- JSON array
    price_usd           REAL,
    rating              REAL,
    review_count        INTEGER,
    description_len     INTEGER,
    has_product_schema  INTEGER,                  -- 0/1
    has_review_schema   INTEGER,                  -- 0/1
    has_gtin            INTEGER,                  -- 0/1
    n_retailers         INTEGER,
    release_year        INTEGER,
    extra_attrs         TEXT,                     -- JSON object
    is_fictional        INTEGER NOT NULL DEFAULT 0,
    source_url          TEXT,
    collected_at        TEXT
);

CREATE INDEX IF NOT EXISTS idx_products_category   ON products(category);
CREATE INDEX IF NOT EXISTS idx_products_fictional  ON products(is_fictional);

-- ---------------------------------------------------------------------------
-- prompts: generated buyer scenarios. Arm-agnostic; arms/cards attach later.
--   prompt_id = sha1(text)[:16]; text unique.
--   kind  'factorial' | 'control';  split 'main' | 'holdout'.
--   design_cell = "tier|use_case|persona" for factorial rows, NULL for controls.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS prompts (
    prompt_id          TEXT PRIMARY KEY,
    text               TEXT NOT NULL UNIQUE,
    kind               TEXT NOT NULL CHECK (kind IN ('factorial','control')),
    budget_tier        TEXT,
    budget_usd         REAL,
    use_case           TEXT,
    persona            TEXT,
    template_id        TEXT,
    format_id          TEXT,
    budget_phrasing_id TEXT,
    design_cell        TEXT,
    split              TEXT NOT NULL DEFAULT 'main'
                            CHECK (split IN ('main','holdout'))
);

CREATE INDEX IF NOT EXISTS idx_prompts_kind  ON prompts(kind);
CREATE INDEX IF NOT EXISTS idx_prompts_split ON prompts(split);
CREATE INDEX IF NOT EXISTS idx_prompts_cell  ON prompts(design_cell);

-- ---------------------------------------------------------------------------
-- assistants: one row per experimental arm-config. tool_mode='none' and
-- 'web_search' are SEPARATE and never pooled. model_id is the exact pinned
-- provider string.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS assistants (
    assistant_id  INTEGER PRIMARY KEY,
    provider      TEXT NOT NULL,
    model_id      TEXT NOT NULL,                  -- exact pinned string
    tool_mode     TEXT NOT NULL CHECK (tool_mode IN ('none','web_search')),
    temperature   REAL,
    system_prompt TEXT,
    notes         TEXT,
    UNIQUE (provider, model_id, tool_mode, temperature, system_prompt)
);

-- ---------------------------------------------------------------------------
-- trials: one randomized trial = one prompt shown under one arm with a sampled
-- candidate set + per-card treatment assignment (recorded in trial_cards).
--   arm 'A' randomized real cards | 'B' fictional cards | 'C' open-ended
--       observational | 'D' web-search observational.
--   seed pins the per-trial randomization so a trial is reproducible.
--   k_cards: number of cards shown (NULL/0 for arms C,D which show no catalog).
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS trials (
    trial_id    INTEGER PRIMARY KEY,
    arm         TEXT NOT NULL CHECK (arm IN ('A','B','C','D')),
    prompt_id   TEXT NOT NULL REFERENCES prompts(prompt_id),
    seed        INTEGER,
    k_cards     INTEGER,
    created_at  TEXT
);

CREATE INDEX IF NOT EXISTS idx_trials_prompt ON trials(prompt_id);
CREATE INDEX IF NOT EXISTS idx_trials_arm    ON trials(arm);

-- ---------------------------------------------------------------------------
-- trial_cards: the K cards shown in an (arm A/B) trial, with the independently
-- randomized treatment VALUES actually displayed. card_label is a neutral label
-- (not A/B/C -> avoids label bias). display_position is the shown order.
--   placebo_id: a random irrelevant "listing ID"; must show zero effect and
--   validates the pipeline.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS trial_cards (
    trial_card_id      INTEGER PRIMARY KEY,
    trial_id           INTEGER NOT NULL REFERENCES trials(trial_id),
    product_id         INTEGER NOT NULL REFERENCES products(product_id),
    card_label         TEXT    NOT NULL,          -- neutral shown label
    display_position   INTEGER NOT NULL,          -- 1-based order in prompt
    rating_shown       REAL,
    review_count_shown INTEGER,
    price_shown        REAL,
    desc_level         TEXT CHECK (desc_level IN ('short','medium','long')),
    spec_block         INTEGER,                   -- 0/1 structured spec table shown
    placebo_id         INTEGER,                   -- random irrelevant listing id
    UNIQUE (trial_id, card_label),
    UNIQUE (trial_id, display_position)
);

CREATE INDEX IF NOT EXISTS idx_trial_cards_trial   ON trial_cards(trial_id);
CREATE INDEX IF NOT EXISTS idx_trial_cards_product ON trial_cards(product_id);

-- ---------------------------------------------------------------------------
-- runs: one row per (trial x assistant x repeat). Append-only.
-- UNIQUE(trial_id, assistant_id, repeat_idx) makes the runner resumable.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS runs (
    run_id        INTEGER PRIMARY KEY,
    trial_id      INTEGER NOT NULL REFERENCES trials(trial_id),
    assistant_id  INTEGER NOT NULL REFERENCES assistants(assistant_id),
    repeat_idx    INTEGER NOT NULL,
    sent_at       TEXT,
    status        TEXT,
    raw_response  TEXT,
    raw_json      TEXT,
    input_tokens  INTEGER,
    output_tokens INTEGER,
    latency_ms    INTEGER,
    UNIQUE (trial_id, assistant_id, repeat_idx)
);

CREATE INDEX IF NOT EXISTS idx_runs_trial     ON runs(trial_id);
CREATE INDEX IF NOT EXISTS idx_runs_assistant ON runs(assistant_id);
CREATE INDEX IF NOT EXISTS idx_runs_status    ON runs(status);

-- ---------------------------------------------------------------------------
-- mentions: extracted product mentions.
--   product_id NULL = off-catalog (kept as data, not discarded).
--   card_label: set in arms A/B (which card was picked), NULL in arms C/D.
--   extractor_version records which parser produced the row.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS mentions (
    mention_id        INTEGER PRIMARY KEY,
    run_id            INTEGER NOT NULL REFERENCES runs(run_id),
    product_id        INTEGER REFERENCES products(product_id),  -- NULL = off-catalog
    raw_name          TEXT,
    card_label        TEXT,                       -- NULL in arms C,D
    position          INTEGER,                    -- 1-based in the answer
    is_top_pick       INTEGER,                    -- 0/1
    match_confidence  REAL,
    extractor_version TEXT
);

CREATE INDEX IF NOT EXISTS idx_mentions_run     ON mentions(run_id);
CREATE INDEX IF NOT EXISTS idx_mentions_product ON mentions(product_id);

-- ---------------------------------------------------------------------------
-- parsed_runs: which runs have been through the parser, at which extractor
-- version. Makes parsing resumable and records zero-mention runs (so they are
-- not re-parsed), separate from the mentions themselves.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS parsed_runs (
    run_id            INTEGER NOT NULL REFERENCES runs(run_id),
    extractor_version TEXT    NOT NULL,
    n_mentions        INTEGER,
    parsed_at         TEXT,
    PRIMARY KEY (run_id, extractor_version)
);

-- ---------------------------------------------------------------------------
-- judge_cache: COST OPTIMIZATION for the arm C/D LLM-judge fallback. Each
-- distinct unmatched name is judged once and cached; subsequent runs reuse the
-- decision for free. product_id NULL = judged off-catalog.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS judge_cache (
    raw_name_norm TEXT PRIMARY KEY,
    product_id    INTEGER REFERENCES products(product_id),  -- NULL = off-catalog
    confidence    REAL,
    model_id      TEXT,
    decided_at    TEXT
);

-- ---------------------------------------------------------------------------
-- exposure view: for the OBSERVATIONAL arms (C, D) only. One row per
-- (run, eligible product) with recommended (0/1) and best_position.
--
-- Eligibility: price within `exposure_price_margin` x budget (default 1.25) --
-- a $2,000 machine is not a fair negative for a $300 prompt. Control prompts
-- (no budget) make every in-category product eligible. Margin + active category
-- come from `config`, so the margin is one row to change.
-- ---------------------------------------------------------------------------
CREATE VIEW IF NOT EXISTS exposure AS
WITH cfg AS (
    SELECT
        (SELECT value FROM config WHERE key = 'category')          AS category,
        (SELECT CAST(value AS REAL) FROM config
             WHERE key = 'exposure_price_margin')                  AS margin
)
SELECT
    r.run_id,
    t.trial_id,
    pr.prompt_id,
    r.assistant_id,
    p.product_id,
    CASE WHEN EXISTS (
        SELECT 1 FROM mentions m
        WHERE m.run_id = r.run_id AND m.product_id = p.product_id
    ) THEN 1 ELSE 0 END AS recommended,
    (SELECT MIN(m.position) FROM mentions m
         WHERE m.run_id = r.run_id AND m.product_id = p.product_id) AS best_position
FROM runs r
JOIN trials  t  ON t.trial_id  = r.trial_id
JOIN prompts pr ON pr.prompt_id = t.prompt_id
CROSS JOIN cfg
JOIN products p ON p.category = cfg.category
WHERE t.arm IN ('C','D')
  AND (pr.budget_usd IS NULL
       OR p.price_usd IS NULL
       OR p.price_usd <= cfg.margin * pr.budget_usd);
