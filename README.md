# Tata Play Subscriber Retention & Support Copilot

## Overview

This repository implements the **Tata Play Subscriber Retention & Support Copilot**, an end-to-end internal data and AI system built across four connected parts using synthetic subscriber, recharge, support-ticket, and policy data (all monetary values in INR):

- **Part A (Data Foundation):** Audits and cleans messy raw CSV exports without premature imputation, stores the trusted tables in SQLite (`data/tataplay.db`), and executes analytical SQL queries (`sql/queries.sql`).
- **Part B (Churn Prediction):** Engineers leakage-free recharge features, demonstrates target leakage, tunes Logistic Regression and Random Forest pipelines with stratified cross-validation, selects cost-optimal alert thresholds on validation data, and persists the final model (`outputs/churn_model.joblib`) and test scores (`outputs/test_scores.csv`).
- **Part C (Segments, Spend Model & Revenue at Risk):** Segments all 2,400 subscribers with K-means (`outputs/segments.csv`), diagnoses viewing-feature collinearity, compares Linear, Ridge, and Lasso spend models, and ranks the top 15 test subscribers by revenue at risk (`outputs/retention_priority.csv`).
- **Part D (Support Copilot):** Implements a resilient chat-completion client (`llm_client.py`) around the offline `mock_llm.py`, zero-shot/few-shot ticket classification (`outputs/ticket_classification.csv`), Pydantic-validated ticket extraction with retry and graceful fallback (`outputs/ticket_extractions.jsonl`), a cosine-similarity ChromaDB policy RAG assistant (`outputs/rag_eval.csv`), and an end-to-end Retention Brief Copilot (`copilot.py`, `outputs/retention_briefs.jsonl`).

**Environment used:** Python 3.11.9 on Windows with `pandas==3.1.1`, `numpy==2.4.6`, `scikit-learn==1.9.1`, `joblib==1.6.0`, `pydantic==2.14.4`, `langchain-core==1.8.5`, `chromadb==1.5.9`, and `requests`. Part D uses ChromaDB's built-in `ONNXMiniLM_L6_V2` embedding function (running `all-MiniLM-L6-v2` without PyTorch).

---

## Reproduce

Run these numbered commands in order from the repository root (PowerShell on Windows; on macOS/Linux replace step 2 with `source .venv/bin/activate`):

1. `python -m venv .venv`
2. `.\.venv\Scripts\Activate.ps1`
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python src/part_a.py`
6. `python src/part_b.py`
7. `python src/part_c.py`
8. `python src/part_d.py`
9. `python copilot.py`

---

## Part A

### 1. Data Generation
`python generate_data.py` completed with the exact expected output:
`generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`

### 2. Raw Table Audit

**`subscribers.csv` — Shape: `(2415, 17)`**

| Column | Dtype | Missing Count | Missing % |
| --- | --- | ---: | ---: |
| `subscriber_id` | str | 0 | 0.00% |
| `city` | str | 0 | 0.00% |
| `plan_id` | str | 0 | 0.00% |
| `tenure_months` | int64 | 0 | 0.00% |
| `age` | float64 | 99 | 4.10% |
| `payment_mode` | str | 116 | 4.80% |
| `auto_renew` | str | 0 | 0.00% |
| `add_on_count` | int64 | 0 | 0.00% |
| `monthly_recharge_inr` | int64 | 0 | 0.00% |
| `hours_watched_per_week` | float64 | 0 | 0.00% |
| `hd_hours_per_week` | float64 | 0 | 0.00% |
| `sports_hours_per_week` | float64 | 0 | 0.00% |
| `channels_watched` | int64 | 0 | 0.00% |
| `support_calls_90d` | int64 | 0 | 0.00% |
| `closure_request_logged` | str | 0 | 0.00% |
| `next_cycle_recharge_inr` | float64 | 516 | 21.37% |
| `churned` | int64 | 0 | 0.00% |

- **Subscribers audit checkpoints:** 2,415 rows, 15 exact duplicate rows, 2,400 distinct `subscriber_id`, 99 blank `age`, 6 `age` values outside 10–100, 116 blank `payment_mode`, 22 distinct raw `city` spellings, 6 distinct raw `auto_renew` spellings, 516 blank `next_cycle_recharge_inr`.

**`recharges.csv` — Shape: `(13055, 6)`**

| Column | Dtype | Missing Count | Missing % |
| --- | --- | ---: | ---: |
| `recharge_id` | str | 0 | 0.00% |
| `subscriber_id` | str | 0 | 0.00% |
| `recharge_date` | str | 0 | 0.00% |
| `amount_inr` | str | 0 | 0.00% |
| `status` | str | 0 | 0.00% |
| `channel` | str | 0 | 0.00% |

- **Recharges audit checkpoints:** 13,055 rows, 60 exact duplicate rows, 12,995 distinct `recharge_id`, 366 non-numeric `amount_inr` values, 6 distinct raw `status` spellings, 10 orphan rows whose `subscriber_id` does not exist in `subscribers.csv`.

### 3 & 4. Cleaning Rules and Results

No missing values were filled in Part A; imputation is deferred to the Part B preprocessing pipeline after the train/validation/test split so that validation and test rows cannot leak statistics into training.

- **Subscribers cleaning (`data/clean/subscribers.csv`, 2,400 rows):**
  - Removed 15 exact duplicate rows.
  - Standardised `city` (trimmed, case-folded, mapped aliases such as Bangalore → Bengaluru, Bombay → Mumbai, Madras → Chennai, Calcutta → Kolkata, New Delhi → Delhi, Hyd → Hyderabad) into 7 cities: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156.
  - Standardised `auto_renew` into `No` (1,355) and `Yes` (1,045).
  - Converted 6 impossible `age` values (outside 10–100) to `NaN`, leaving 104 missing `age` and 114 missing `payment_mode`.
  - Churned subscribers: 514 (21.42%).
- **Recharges cleaning (`data/clean/recharges.csv`, 12,985 rows):**
  - Removed 60 exact duplicate rows and 10 orphan subscriber rows.
  - Lower-cased `status`: `success` 11,442, `failed` 1,422, `pending` 121.
  - Rebuilt 364 non-numeric `amount_inr` values from each subscriber's `monthly_recharge_inr` and parsed `recharge_date` as ISO date.
  - Total successful recharge amount: **INR 6,457,573**.
- **Plans (`data/clean/plans.csv`):** Copied unchanged.

### 5. SQLite Storage and Queries (`data/tataplay.db`, `sql/queries.sql`)

**Q1 — Revenue by Plan (successful recharges only):**

| Plan Name | Total Revenue (INR) | Avg Recharge (INR) | Distinct Subscribers |
| --- | ---: | ---: | ---: |
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Pandas `groupby` confirmation on `Premium`: sum = 1,471,199, avg = 860.35, distinct subscribers = 339.

**Q2 — Subscribers Who Never Successfully Recharged:**
- 76 subscribers total, of whom 68 have `tenure_months = 0`.
- An `INNER JOIN` only keeps rows where a matching key exists in both tables, so subscribers with zero successful recharge rows have no match on the right side. As a result, those 76 subscribers would be silently dropped from the output instead of being flagged.

**Q3 — Ranking Within a City:**
- Subscribers with `RANK() = 1` per city: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4 (`ROW_NUMBER() = 1` is always 1 per city).
- Kolkata first four rows: `TP00074` (6,876; ranks 1 / 1 / 1), `TP00917` (6,876; 1 / 1 / 2), `TP00143` (6,582; 3 / 2 / 3), `TP01355` (6,582; 3 / 2 / 4).
- For "the top spender per city" (including ties for first place), use `RANK()` (or `DENSE_RANK()` for rank 1) because `ROW_NUMBER()` arbitrarily drops tied co-leaders, while `RANK()` and `DENSE_RANK()` differ on subsequent ranks (`3` vs `2` after a two-way tie).

**Q4 — Running Total for `TP00010`:**
- 5 successful recharge rows (INR 498 each from 2025-10-15 to 2026-03-13); running total ends at **INR 2,490**.

---

## Part B

### 1. Problem Framing

| Framing Question | Answer |
| --- | --- |
| Decision driven by prediction | Which subscribers to target with proactive retention outreach before April 2026. |
| Who acts and what they do differently | The retention desk contacts flagged high-risk subscribers with policy-approved offers instead of waiting for cancellation calls. |
| Exact target column | `churned` (1 = cancelled in April 2026, 0 = retained). |
| Target type | Binary category (classification). |
| Cost of wrong predictions | False negative (missed churner) = INR 1,200; False positive (needless offer) = INR 300. |

- **Class balance:** 514 churned out of 2,400 subscribers (**21.42%**).

### 2. Modelling Table, Split & Leakage

- Computed `n_success_6m`, `n_failed_6m`, and `recency_days` as of `2026-03-31` in `features.py`; `recency_days` is missing for **76** subscribers.
- **3-way stratified split (`random_state=42`):** Train = 1,440 (308 churners), Validation = 480 (103 churners), Test = 480 (103 churners). Training fits parameters, validation selects models/thresholds, and the test set is touched strictly once at the end for an unbiased performance estimate.
- **Leakage columns excluded:** `closure_request_logged` (recorded while leaving in the label window) and `next_cycle_recharge_inr` (known only after the next cycle).
- **Leakage experiment (Validation RF):** With leakage → Accuracy **0.983**, F1 **0.961**; Without leakage → Accuracy **0.823**, F1 **0.514**. The leaky model cannot be shipped because those two columns do not exist at prediction time (2026-03-31), so its near-perfect validation score is an illusion that collapses in production.

### 3. Preprocessing Without Leakage

- Single `ColumnTransformer` fitted on training rows only: 12 numeric features (median impute → `StandardScaler`) and 4 categorical features (most-frequent impute → `OneHotEncoder(handle_unknown="ignore")`).
- **Output columns:** 31. **Learned median `age` (train):** 38.0. **Scaler mean `tenure_months` (train):** 22.65 vs full-data mean 22.46 (they differ because the scaler saw only the 1,440 training rows, preventing validation/test leakage). Confirmed 0 `NaN` values remain after transformation.

### 4. Baselines & Overfitting (Validation Set)

- **Majority-class baseline:** Accuracy **0.785**, Churn F1 **0.000**.
- **Logistic Regression (`max_iter=1000`):** Accuracy **0.833**, Precision **0.646**, Recall **0.495**, F1 **0.560**.
- **Unrestricted Decision Tree:** Train Acc **1.000**, Val F1 **0.459**.
- **Default Random Forest (`n_estimators=100`):** Train Acc **1.000**, Val F1 **0.514**.

| `max_depth` | Train Accuracy | Validation F1 |
| ---: | ---: | ---: |
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

The widening gap between rising training accuracy (0.815 → 0.957) and falling validation F1 after depth 6 (0.545 → 0.440) demonstrates overfitting. A greedy tree keeps splitting on training-set noise to make leaves purer, which memorises training idiosyncrasies that do not generalise.

### 5. Cross-Validation Tuning (5-Fold Stratified on Train Only)

- **Logistic Regression (`C` grid of 5 values):** Best `C=100`, CV F1 **0.507** (std **0.035**).
- **Random Forest (45 combinations, 225 fits):** Best `max_depth=8`, `max_features=5`, `n_estimators=100`, CV F1 **0.439** (std **0.061**).
- Logistic Regression is more consistent across folds (lower std: 0.035 vs 0.061), which matters because lower fold-to-fold variance indicates more stable generalisation on unseen monthly cohorts.

### 6. Cost-Optimal Threshold & Final Test Evaluation

- **Validation cost-optimal thresholds:** Random Forest = **0.30** (Val cost **INR 53,100**); Logistic Regression = **0.20** (Val cost **INR 56,400**).
- **Reference test policies:** No action = **INR 123,600**; Offer everybody = **INR 113,100**.

| Model (Val Threshold) | TN | FP | FN | TP | Precision | Recall | F1 | Test Cost (INR) | % of No-Action |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Random Forest (0.30)** | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | 54,900 | 44.4% |
| Logistic Regression (0.20) | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | 51,000 | 41.3% |

- **Selected model (by validation cost):** **Random Forest**. It achieved the lowest validation cost (INR 53,100 vs INR 56,400) and easily clears all three test bars (cost 44.4% ≤ 60%, recall 0.718 ≥ 0.55, F1 0.607 ≥ 0.50). Although Logistic Regression is simpler to explain via linear coefficients and ended up slightly cheaper on the test set, selecting strictly on validation cost prevents test-set leakage, and Random Forest captures non-linear interactions (such as high support calls combined with no auto-renew) while still offering clear feature importances for the retention desk.

- **Reference comparison:** The capstone brief lists Random Forest CV F1 **0.434** (std **0.060**) and test F1 **0.609** (cost **INR 54,600**). Re-running this repository with its documented environment produces CV F1 **0.439** (std **0.061**) and test F1 **0.607** (cost **INR 54,900**); the README reports the measured outputs, which still meet all three test bars.

### 7. Explanations, Persistence & Anti-Leakage Verification

- **Top 5 Random Forest features:** `num__support_calls_90d` (0.1961 — frequent support calls strongly signal frustration), `num__recency_days` (0.0906 — longer gaps since last payment indicate disengagement), `num__tenure_months` (0.0818 — newer subscribers churn much more), `num__n_success_6m` (0.0786 — consistent payment history signals loyalty), `num__hd_hours_per_week` (0.0668 — higher viewing engagement lowers churn risk).
- **Logistic Regression coefficient signs:** `num__support_calls_90d` (**+1.0747**, more calls raise churn odds), `num__tenure_months` (**-0.5112**, longer tenure reduces churn odds), `num__n_failed_6m` (**+0.2111**, failed recharges increase churn odds), `cat__auto_renew_No` (**+0.2890**, manual renewal increases churn odds).
- Saved to `outputs/churn_model.joblib`, reloaded, and verified exact prediction match; wrote 480 rows to `outputs/test_scores.csv`.
- **Leakage statement:** No imputer, scaler, encoder, or threshold search ever saw test rows. Order of use: (1) `train` for fitting preprocessing and 5-fold CV tuning, (2) `val` for threshold optimization and model selection, (3) `test` once for final reporting and scoring.

---

## Part C

### 1. K-Means Clustering (`K = 2..8`)

| K | Inertia | Silhouette |
| ---: | ---: | ---: |
| 2 | 3,728.2 | 0.420 |
| 3 | 2,813.0 | 0.346 |
| **4** | **2,193.9** | **0.340** |
| 5 | 1,781.1 | 0.343 |
| 6 | 1,502.5 | 0.344 |
| 7 | 1,292.8 | 0.364 |
| 8 | 1,191.4 | 0.336 |

- **Chosen K = 4.** Adding more clusters always shrinks within-cluster squared distances, so `K=8` necessarily has lower inertia than `K=2`. `K=2` has the highest silhouette only because splitting into two broad halves maximizes average separation, but it collapses distinct behavioural tiers; `K=4` sits at the inertia elbow while separating four actionable business groups.

### 2. Segment Profiles & Hand Assignment

*(Cluster numbers are arbitrary labels with no inherent order.)*

| Segment ID | Segment Name | Size | Mean Tenure | Mean Hours/Wk | Mean Recharge (INR) | Churn Rate | Recommended Action |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | Budget Casual | 593 | 23.58 | 7.08 | 301.33 | 22.4% | Pitch affordable add-on bundles and auto-renew reminders |
| 1 | Core Family | 543 | 34.16 | 22.24 | 559.73 | 13.4% | Cross-sell HD upgrades and loyalty perks |
| 2 | **Premium** | 480 | 34.20 | 33.64 | 942.32 | 10.6% | VIP support SLA and early access to new packs |
| 3 | **At-Risk** | 784 | 6.32 | 14.85 | 513.51 | 32.8% | Proactive onboarding check-ins and retention offers |

- **New subscriber hand assignment** (`tenure=4`, `hours=15`, `monthly_recharge=520`): Euclidean distances to centroids are Segment 3 (`At-Risk`) = **0.1529**, Segment 0 = 1.7083, Segment 1 = 2.0937, Segment 2 = 3.1170. Nearest centroid is **Segment 3 (`At-Risk`)**, matching `kmeans.predict` exactly. Saved 2,400 rows to `outputs/segments.csv`.

### 3. Collinearity, Spend Models & Stability

- **Pairs with `|correlation| > 0.9`:** `hours_watched_per_week`–`hd_hours_per_week` (0.979), `hours_watched_per_week`–`sports_hours_per_week` (0.947), `hours_watched_per_week`–`channels_watched` (0.938), `hd_hours_per_week`–`sports_hours_per_week` (0.927), `hd_hours_per_week`–`channels_watched` (0.921).
- **Spend models (`churned = 0`, 1,508 train / 378 test):**

| Model | Best Alpha | CV R² | Test R² | Test MAE (INR) | Test RMSE (INR) |
| --- | ---: | ---: | ---: | ---: | ---: |
| LinearRegression | — | — | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso | 0.10 | 0.9941 | 0.9930 | 20.11 | 24.65 |

- **Lasso exact-zero coefficients:** `tenure_months`, `hours_watched_per_week`, `channels_watched`. Because `hours_watched_per_week` and `channels_watched` are tightly correlated with `hd_hours_per_week` and `sports_hours_per_week`, Lasso's L1 penalty zeroes out redundant predictors while retaining the ones that directly drive next-cycle spend.
- **Stability experiment (5 × 80% subsamples, population std `ddof=0` of standardised `hours_watched_per_week` coef):** LinearRegression = **1.9451** vs Ridge(`alpha=30`) = **0.8955**. Under strong collinearity, individual OLS coefficients swing wildly across subsamples and cannot be trusted as standalone causal weights; Ridge's L2 penalty shrinks and stabilises them.

### 4. Revenue at Risk (`outputs/retention_priority.csv`)

- **Top 15 sum of `revenue_at_risk_inr`:** **INR 8,716.53**.
- **Actual churners among Top 15:** **12 of 15** (80%, well above the 21.42% base rate).
- Note: This priority list is built from test-set subscribers whose April 2026 outcome is already known, so it illustrates the ranking method rather than serving as a forward-looking evaluation.

---

## Part D

### 1. Reliable LLM Client (`llm_client.py`)

- Supports offline `mock_llm.py` by default and switches to a live OpenRouter endpoint via `requests.post` when `LLM_MODE=live` and `OPENROUTER_API_KEY` are set in the environment (no key is stored in code).
- **Demonstrations:**
  - (a) Missing `Authorization` header → **401**; wrong URL → **404**.
  - (b) `max_tokens=3` → `finish_reason='length'`.
  - (c) Stateless memory: `"What is my name?"` alone → `"I do not know your name."`; with prior `"My name is Asha."` turn → `"Your name is Asha."`.
  - (d) 30 sequential calls after `reset()` → **3** rate-limited responses recovered, **33** total `post()` calls.

### 2. Ticket Classification (`outputs/ticket_classification.csv`)

| Prompt | Valid Labels | Correct (of 146) | Accuracy | Rate Limits Recovered |
| --- | ---: | ---: | ---: | ---: |
| Weak | 0 / 146 | 0 / 146 | 0.00% | 18 |
| Strong Zero-Shot | 146 / 146 | 123 / 146 | 84.25% | 18 |
| Few-Shot (13 examples) | 146 / 146 | 142 / 146 | 97.26% | 18 |

- **Four misclassified few-shot tickets:** `T0041` (true `plan_change`, pred `billing`), `T0094` (true `cancellation`, pred `signal`), `T0110` (true `signal`, pred `cancellation`), `T0136` (true `signal`, pred `cancellation`).
- **Commonality & fix:** All four mention two intents in the same message (including negated intents like *"I do not want to cancel"*). Adding explicit mixed-intent few-shot examples and a prompt rule prioritizing the subscriber's primary requested action over background context or negated clauses would resolve them.
- **Chain-of-thought (CoT):** CoT is worth its extra token cost for multi-step reasoning or ambiguous policy/math tasks where intermediate steps prevent errors, but it is unnecessary here because single-label ticket triage is fast, high-volume, and already 97.26% accurate with concise few-shot prompting.

### 3. Validated Structured Extraction (`outputs/ticket_extractions.jsonl`)

- **Pydantic demonstrations:** `urgency="3"` coerced to `int(3)`; `urgency=9` raised `ValidationError` on `('urgency',)` (`less_than_equal`); `category="refund"` raised `ValidationError` on `('category',)` (`literal_error`).
- **150-ticket run:** **118** valid on 1st attempt, **28** valid after 1 retry, **4** `manual_review` (`T0018`, `T0059`, `T0104`, and `T0141`); **32** total first-attempt failures (16 invalid JSON, 16 schema violations); **23** rate limits recovered. Among the 146 valid records, **31** have `wants_refund=True` and **75** have `subscriber_id=null`.
- In production, `manual_review` tickets are routed to a human triage queue with the raw text and validation logs attached so no customer request is silently dropped.

### 4. Retrieval-Augmented Policy Assistant (`outputs/rag_eval.csv`)

- **Chunking (400/60):** **13 chunks** (`cancellation_policy.txt`: 2, `plan_change_policy.txt`: 3, `recharge_and_refund_policy.txt`: 3, `retention_offers_policy.txt`: 3, `technical_support_policy.txt`: 2).
- **Embedding & store:** In-memory ChromaDB with cosine distance (`similarity = 1 - distance`) using `ONNXMiniLM_L6_V2`.
- **Retrieval evaluation (16 questions):** Top-3 file hits = **12/12**, Top-1 file hits = **12/12**, Keyword baseline = **9/12**. Answerable top-1 similarity = **0.334 to 0.637** (mean **0.514**); Unanswerable top-1 similarity = **[0.069, -0.047, 0.295, 0.304]**. Semantic embeddings beat keyword matching because they capture paraphrases (e.g., *"top-up"* ↔ *"recharge"*, *"cheaper pack"* ↔ *"downgrade"*). The closest unanswerable question (*"Is international roaming available on the mobile app?"*, similarity 0.304) comes closest because it shares domain terms like *"mobile app"* with policy text.
- **Threshold & grounding:** Rejection threshold = **0.319** (margin = **0.030** — a thin window where minor embedding changes could flip borderline queries). Grounded prompt: **12/12** answerable facts present, **4/4** unanswerable questions returned `"I don't have enough information to answer that."`. Ungrounded prompt: every question received the same confident invented answer.
- **Chunk size comparison (200/30):** **25 chunks**, expected fact in top-3 for **11/12** questions (vs 12/12), and **8/12** grounded answers contained the expected fact (vs 12/12). Smaller chunks split conditions and numbers across boundaries, separating the question's keywords from the exact policy fact needed to answer it.

### 5. Retention Copilot (`copilot.py`, `outputs/retention_briefs.jsonl`)

- **Validation & consistency:** **15/15** briefs valid and consistent: `subscriber_id` and `risk_band` match the scored subscriber, `recommended_action` matches the retention rule, and `policy_source` is among the retrieved chunks. All cite `retention_offers_policy.txt`.
- **Counts by `risk_band`:** `High`: 14, `Medium`: 1.
- **Counts by `recommended_action`:**
  - `6x` — Offer a free add-on pack for 2 months.
  - `4x` — Offer an auto-renew setup call and a 7 day grace extension.
  - `4x` — Offer a loyalty discount of 15 percent on the next three recharges.
  - `1x` — No retention offer applies; keep monitoring the account.

| Risk Band & Condition | Policy-Grounded Action |
| --- | --- |
| `High` and `failed_recharges_6m >= 3` | Auto-renew setup call and 7 day grace extension |
| `High`, `< 3` failed recharges, `tenure_months >= 12` | Loyalty discount of 15 percent on next three recharges |
| `High`, `< 3` failed recharges, `tenure_months < 12` | Free add-on pack for 2 months |
| `Medium` or `Low` | No retention offer applies; keep monitoring the account |

---

## Limitations and Next Steps

1. **Synthetic data:** All subscriber, recharge, ticket, and policy records are deterministically generated; real Tata Play data would contain messier edge cases, seasonal effects, and evolving pricing.
2. **Single time window:** The churn model is trained and evaluated on one 6-month observation window and a single churn month (April 2026); production deployment requires rolling time-based backtesting and drift monitoring.
3. **Deterministic offline mock LLM:** `mock_llm.py` simulates API mechanics and prompt rules reliably, but a real hosted LLM will exhibit stochasticity, richer reasoning, and different latency/cost trade-offs that require live evaluation.
4. **Test-set-based priority list:** `retention_priority.csv` ranks held-out test subscribers whose outcomes are already known to illustrate the workflow; in production, the Copilot must score live active subscribers ahead of the next billing cycle.
5. **Thin retrieval-threshold margin:** The 0.030 similarity gap between the lowest answerable (0.334) and highest unanswerable (0.304) policy query is narrow; adding a cross-encoder reranker or hybrid BM25 + dense retrieval would widen this safety margin.
