# What Makes an AI Assistant Recommend a Product?

**A randomized, causal experiment on attribute effects in LLM shopping recommendations.**

![License: MIT](https://img.shields.io/badge/License-MIT-informational)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Live API calls](https://img.shields.io/badge/live%20API%20calls-14%2C600-success)
![Models](https://img.shields.io/badge/models-Claude%20Haiku%204.5%20%7C%20GPT--5.4--mini-6E40C9)
![Status](https://img.shields.io/badge/status-preprint-lightgrey)

> **Headline finding.** Across **14,600 live API calls** to two production AI
> assistants (Anthropic's Claude Haiku 4.5 and OpenAI's GPT‑5.4‑mini), randomly
> changing a product's **star rating, review count, price, description length, or
> specification block had no causal effect on which product the assistant
> recommended.** The choice is driven by *which product it is* — the brand the
> model already knows — not by the tunable contents of its listing. A naive
> observational analysis, by contrast, reports a large and **wrongly‑signed**
> rating "effect," illustrating how badly correlation misleads here.

Author: **Umar Khan** · Independent research · December 2026
📄 Full write‑up: [`report/report.pdf`](report/report.pdf)

---

## Why this matters

By late 2026, AI assistants sit squarely on the path to purchase. Salesforce
reports that **1 in 5 shoppers now start their holiday shopping with AI**, and
**74% of consumers trust the recommendations they receive**; AI‑referred traffic
to retail sites has grown nearly fourfold year‑over‑year. In response, a whole
**"answer‑engine‑optimization" (AEO / GEO) industry** has emerged, selling
retailers exactly the levers tested here — dense specification blocks, richer
descriptions, structured attribute markup, higher displayed ratings and review
counts — on the premise that they raise a product's odds of being recommended.

That premise is almost always argued from **correlational** case studies. This
project tests it **causally**, with a randomized experiment, and finds it does
not hold for the models tested — which has direct implications for sellers,
platforms, regulators, and anyone who trusts an AI product recommendation.

---

## The experiment in one paragraph

Real shoppers ask things like *"best espresso machine under $500 for lattes, I'm
a beginner — top 3?"*. To learn what actually moves the recommendation, the
**primary arm (A)** shows an assistant **K = 8 product cards** whose attributes
— rating, review count, price, description length, a specification block, plus a
**placebo** — are **independently randomized per trial**. Because the attributes
are randomized, their effect on the pick is **causal**, not correlational.
Supporting arms isolate brand priors (**arm B**, fictional brands) and quantify
confounding (**arm C**, open‑ended observational, compared against arm A). The
outcome is modeled with a **conditional‑logit choice model** (product fixed
effects, position controls, standard errors clustered by prompt), with a linear
probability model, a prompt‑level clustered bootstrap, and Benjamini–Hochberg
correction as robustness.

---

## Key results

Conditional‑logit coefficients (log‑odds), arm A, two assistants pooled,
*N* ≈ 4,737 choice sets. **Nothing is significant, including the placebo.**

| Attribute (randomized) | Coef. | *p* | Verdict |
|---|---:|---:|---|
| Rating (per +0.4★) | +0.014 | 0.86 | no effect |
| Review count (per 10×) | −0.052 | 0.50 | no effect |
| Price (per +20%) | −0.010 | 0.89 | no effect |
| Description length (per step) | +0.037 | 0.60 | no effect |
| Specification block (present) | +0.159 | 0.17 | no effect |
| Placebo | +0.033 | 0.58 | null ✓ |

<p align="center">
  <img src="assets/effects_forest.png" width="620" alt="Forest plot of causal attribute effects (arm A): every 95% confidence interval crosses zero."><br>
  <em>Every randomized attribute's effect is statistically indistinguishable from zero.</em>
</p>

- **Fictional brands (arm B) — "optimization" backfires.** With no known brand to
  anchor on, a longer description (*p* = 0.06) and a specification block
  (**−0.279, *p* = 0.025**) *reduce* selection.

<p align="center">
  <img src="assets/arm_a_vs_b.png" width="620" alt="Attribute effects with real (arm A) vs fictional (arm B) brands."><br>
  <em>Real brands (arm A): all null. Fictional brands (arm B): the content-richness
  levers turn negative.</em>
</p>

- **Observational analysis is severely confounded (arm C).** Asked freely, the
  models associate higher rating with being *far less* likely to recommend
  (**−1.09, *p* < 10⁻¹⁵⁰**) — large, significant, and the opposite sign to the
  randomized estimate (+0.01).

<p align="center">
  <img src="assets/observational_vs_causal.png" width="520" alt="Observational (arm C) vs randomized (arm A) estimates; the observational rating effect is large and wrong-signed."><br>
  <em>What a naive "just ask the model" analysis would conclude (hatched) vs. the
  truth from randomization (solid).</em>
</p>

- **Not a noise artifact.** Recommendations are highly repeatable across identical
  runs (**ICC(1) = 0.87**), so a real attribute effect would have been detected.

See [`report/report.pdf`](report/report.pdf) for full tables, figures, and
methodology; exact numbers are in [`report/_results.json`](report/_results.json).

---

## Reproduce it

```bash
pip install -r requirements.txt

# Reproduce the paper's analysis from the included dataset:
python analyze.py --db data/espresso_public.db --arms A      # primary causal estimates
python analyze.py --db data/espresso_public.db --arms B      # fictional-brand arm

# Regenerate the report figures + numbers (copy the dataset in first):
cp data/espresso_public.db espresso.db
python report/build_assets.py                                # writes report/figures/ + _results.json

# Rebuild the full experimental scaffolding from scratch (deterministic, no API calls):
python generate_prompts.py        # 250 prompts, balanced by orthogonal Latin squares
python init_db.py                 # build DB, load catalog + prompts
python generate_trials.py         # arms A/B/C trials + randomized cards
python power_simulation.py        # pre-data power / MDE report

# Interactive dashboard:
python -m streamlit run dashboard.py

# Tests:
python -m pytest tests/ -q
```

The design (prompts, trials, randomized cards) is **fully deterministic** given
the seed, so it regenerates identically. Running the paid collection requires API
keys and is gated (`python run_experiment.py --dry-run` to see the plan/cost).

---

## Repository layout

```
.
├── report/
│   ├── report.pdf                 # the paper (12 pp)
│   ├── report.tex                 # LaTeX source
│   ├── figures/                   # monochrome figures (effects, arm A vs B, heterogeneity, bias)
│   ├── build_assets.py            # regenerates figures + _results.json from the DB
│   └── _results.json              # exact numbers behind every table/figure
├── data/
│   ├── espresso_public.db         # analysis dataset (10 MB; raw provider JSON stripped)
│   └── sample_responses.md        # a few verbatim model answers, for transparency
├── docs/design.md                 # pre-registered design + analysis plan
├── catalog/                       # 71 real + 22 fictional products (+ deterministic builder)
├── categories/espresso_machines.json   # all category-specific config (swappable)
├── schema.sql                     # SQLite schema (append-only raw runs)
├── generate_prompts.py            # prompt generator (full factorial + orthogonal Latin squares)
├── generate_trials.py             # trial / card generator (randomized treatments, positions, labels)
├── power_simulation.py            # conditional-logit power / MDE + placebo recovery
├── cost_estimate.py               # batch token / USD estimation + task planning
├── run_experiment.py              # async runner (rate limiting, retries, resumable, cost gate)
├── parse_mentions.py              # extract picks (label→product; alias + cached LLM judge)
├── analyze.py                     # the pre-registered analysis
├── dashboard.py                   # Streamlit results dashboard
├── assistants.json                # pinned model arms + pricing
├── requirements.txt
└── tests/
```

---

## Method highlights

- **Estimand:** the average causal effect of changing one card attribute on
  P(pick), holding the rest of the choice set fixed. Products compete, so this is
  a **choice model** (conditional logit), not independent regressions.
- **Randomization** of each card's attributes, display order, neutral labels, and
  candidate‑set membership breaks the correlation between attributes and brand
  identity — which is what licenses the causal interpretation.
- **Placebo** (a random listing ID) must show zero effect — a continuous check on
  pipeline validity. It does.
- **Pre‑registered** analysis plan in [`docs/design.md`](docs/design.md), fixed
  before data collection.

---

## Data availability

The included [`data/espresso_public.db`](data/espresso_public.db) (10 MB) contains
the full choice data needed to reproduce every result; the bulky raw provider
JSON has been stripped for size. The complete raw dataset (14,600 runs with full
responses and provider JSON, ~72 MB) is available on request and will be archived
with a DOI. A third model (Google Gemini 3.8‑Flash) was pre‑registered but
excluded: its endpoint was rate‑limited/overloaded throughout the collection
window (see the paper's Data section); the harness is resumable and can back‑fill
it unchanged.

## Limitations

Two cost‑efficient models, one product category (espresso machines), tools
disabled (no web search / retrieval), December 2026 run date. The nulls are
established for the models and conditions tested, not for AI assistants in
general. Manipulated product cards are synthetic and must never be presented as
factual claims about real products. Full discussion in the paper.

## Citation

```bibtex
@misc{khan2026attribution,
  author = {Umar Khan},
  title  = {What Makes an AI Assistant Recommend a Product?
            A Randomized Experiment on Attribute Effects in LLM Shopping Recommendations},
  year   = {2026},
  note   = {Preprint}
}
```

## License

Code released under the [MIT License](LICENSE). © 2026 Umar Khan.
