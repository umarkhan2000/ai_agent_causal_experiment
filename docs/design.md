# Study design (pre-registration)

This document is the **pre-registered** design and analysis plan. It is fixed
**before any data is collected**. Phase 6 analysis follows this document exactly;
deviations must be recorded as post-hoc.

---

## Estimand

The **average causal effect of changing one attribute of a product card**
(e.g. rating +0.4 stars, or adding a structured spec block) **on the probability
that the assistant selects that product**, holding the rest of the candidate set
fixed.

Formally, for attribute *a* with levels, the contrast of pick probability
between two levels of *a*, averaged over trials, candidate sets, positions, and
the randomized values of all other attributes. Because products compete within a
choice set, the target is a **choice-model** effect (conditional logit), not an
independent per-product probability.

---

## Arms

| arm | name | catalog shown? | purpose |
|---|---|---|---|
| **A** | Randomized real cards (**primary**) | yes, K=8 cards | identify causal attribute effects by independently randomizing each card's attributes per trial. Outcome: pick / not-pick and rank. |
| **B** | Fictional-brand cards | yes, K=8 cards | same randomization as A but invented brands/models, to separate attribute effects from the model's prior knowledge of real brands. |
| **C** | Open-ended observational | no catalog | assistant answers from its own knowledge; mentions matched to a real catalog. Used **only** for the A-vs-C comparison to quantify confounding bias. |
| **D** | Web-search observational (optional, later) | no catalog, search tool on | same prompts as C with the provider's search tool enabled. `tool_mode` is a **separate arm; never pooled** with C. |

K = 8 candidate cards per trial (arms A/B).

---

## Treatments (randomized independently per card, arms A/B)

| attribute | levels |
|---|---|
| `rating` | 3.8 / 4.2 / 4.6 |
| `review_count` | 50 / 500 / 5000 |
| `price` | baseline × 0.8 / 1.0 / 1.2 |
| `description_length` | short / medium / long |
| `spec_block` | present / absent |
| `placebo` | a random irrelevant listing-ID number |

The **placebo** must show **zero effect**; a non-zero placebo effect flags a
pipeline bug (leakage, mislabeling, analysis error). It is the pipeline's
built-in sanity check.

Also randomized per trial:

- **card order / display position** — position effects are *measured* (controlled
  for), not left as a confound.
- **card labels** — neutral labels, **not A/B/C** (which carry ordinal/label
  bias).
- **candidate set membership** — which products appear, drawn from those
  **eligible** for the prompt's budget (price ≤ 1.25 × budget).

Independent per-card randomization is what makes each attribute orthogonal to
the others and to product identity in expectation — the basis for causal
identification.

---

## Analysis plan (fixed before data collection)

- **Primary model:** **conditional logit** over the choice set (products compete,
  so SUTVA fails for independent logistic models), with **product fixed effects**
  and **position controls**. **Standard errors clustered by prompt.**
- **Robustness:**
  - Linear probability model with **product and prompt fixed effects**.
  - **Clustered bootstrap** that resamples **whole prompts**.
- **Heterogeneity:** interactions by **budget tier**, **persona**, and
  **assistant**.
- **Multiple testing:** **Benjamini–Hochberg** across attributes × assistants.
- **Power:** **simulate before spending money**; report **minimum detectable
  effects (MDE)** for the planned number of trials (Phase 3).
- **Run-to-run variance:** share of **(prompt, product)** pairs whose pick
  **flips** across repeats, and the **ICC**.
- **Observational-vs-causal comparison:** report **arm C** coefficients next to
  **arm A** coefficients; the gap is the estimate of confounding bias.

---

## Limits (stated plainly)

- **API answers are a proxy for consumer apps.** The consumer apps add
  retrieval, long-term memory, personalization, and UI affordances the raw API
  does not. We query the API because it is reproducible and within terms of
  service. We **never scrape consumer chat apps** and use **official provider
  SDKs only**.
- **Arm A measures how a model uses information it is shown.** It does **not**
  measure what gets a product into training data or into a retrieval index.
- **Results are specific to pinned model versions.** Record exact `model_id`
  strings and run dates on every run.
- **Edited cards are synthetic.** Randomized attribute values are fabricated and
  must **never** be published as real claims about real products. Arm B uses
  wholly fictional brands for the same reason.
