# Results report: IRCoT reproduction and ECARS on HotpotQA

Run date: December 2026. Raw outputs: [`results/published/flan-t5-large_t4/`](../results/published/flan-t5-large_t4/).
Figures: [`docs/figures/`](figures/), drawn by `scripts/make_report_figures.py` from those files.

## 1. Summary

* **The IRCoT direction reproduces.** On 500 held-out HotpotQA questions, IRCoT
  beats one-shot retrieval (OneR) by **+6.2 answer F1** (95% CI [3.3, 9.3]) and
  **+6.6 EM** ([3.6, 9.6]), and finds more gold paragraphs (+3.0 points of set
  recall, [0.9, 5.1]). The gain comes from bridge questions, as in the paper.
* **ECARS gave no benefit.** The setting chosen on the tune split gave exactly
  the same answers as IRCoT on all 500 test questions. It saved some reasoning
  calls but spent one extra LLM call per question on decomposition, so it cost
  more LLM calls than IRCoT (3.63 vs 2.99) and more than a plain fixed budget of
  two retrievals (2.00), which also matches IRCoT exactly.
* **The decomposition step never worked with Flan-T5-large** (500/500 parse
  failures), so ECARS ran with the whole question as its only requirement. This
  test therefore checks the stopping controller and the judge, not the full
  method.
* **With this model, IRCoT almost always stops after two retrievals.** That is
  why the fixed-budget curve is flat from budget 2 up, and why there was little
  room for any stopping rule to save retrieval.

ECARS is not claimed to be novel (closest prior work: HALT, arXiv 2608.02009;
see [`ecars_design.md`](ecars_design.md) §2). These results give no reason to
claim it helps.

## 2. Setup

| Item | Value |
|---|---|
| Dataset | HotpotQA (distractor setting), tune = 100 questions, test = 500 questions, both drawn from the dev set as in the paper's protocol |
| Corpus | 24,835 paragraphs pooled from the HotpotQA distractor contexts (not full Wikipedia) |
| Retriever | BM25 over title + text, K = 6 per query (OneR: one query, K = 15) |
| Model | `google/flan-t5-large` (0.8B), local, greedy decoding, context 6,000 tokens |
| Prompts | Official IRCoT prompt set 1 only, direct reader |
| ECARS | Requirement extractor: LLM (same Flan-T5-large); support judge: extractive QA (`deepset/roberta-base-squad2`), top 3 paragraphs, support threshold 0.75, patience 2 |
| Hardware | Tesla T4 (fp32), torch 2.11.0+cu130, transformers 5.20.2, Python 3.13 |
| Runs | Colab and Kaggle T4 sessions, resumed from the saved per-question records and LLM cache |

**Protocol** ([`experiments.md`](experiments.md)): run OneR, IRCoT, the
fixed-budget curve `ircot_fixed1..8` and six ECARS settings (aggregation
`fraction` or `soft_mean` × coverage threshold 0.5, 0.75, 1.0) on tune; pick one
ECARS setting by tune F1 (ties: fewer retrieval calls, then higher threshold);
then run every system once on test. The chosen setting was **`soft_mean`,
threshold 1.0** (`tune/chosen_settings.json`).

Confidence intervals are paired bootstrap intervals over questions (10,000
resamples, seed 0, 95%), computed with `scripts/paired_bootstrap.py`. All
differences below are in percentage points.

## 3. IRCoT reproduction

### Test split (500 questions)

| System | EM | F1 | Gold-paragraph recall (≤15) | Answer string in pool | Retrieval calls | LLM calls | Input tokens / question |
|---|---|---|---|---|---|---|---|
| OneR (K=15) | 42.6 | 53.7 | 85.7 | 77.8 | 1.00 | 1.00 | 5,532 |
| IRCoT | **49.2** | **59.9** | **88.7** | **84.4** | 1.99 | 2.99 | 16,423 |

| Difference | Value | 95% CI |
|---|---|---|
| IRCoT − OneR, F1 | +6.2 | [3.3, 9.3] |
| IRCoT − OneR, EM | +6.6 | [3.6, 9.6] |
| IRCoT − OneR, set recall | +3.0 | [0.9, 5.1] |
| IRCoT − OneR, answer in pool | +6.6 | [3.6, 9.8] |

IRCoT got 46 questions right (EM) that OneR missed and lost 13 that OneR got.

**Retrieval quality.** Both systems rank the first paragraphs identically
(recall@2 = 60.2, recall@5 = 74.2, MRR = 0.90), because IRCoT's first query is
the question itself. The gain is in what the second, reasoning-guided query
adds: recall@15 is 88.7 for IRCoT against 85.7 for OneR, while IRCoT's pool is
smaller (9.6 paragraphs on average against 15).

**By question type** (figure: [`f1_by_question_type.png`](figures/f1_by_question_type.png)):

| Type | n | OneR F1 | IRCoT F1 | OneR recall | IRCoT recall |
|---|---|---|---|---|---|
| Bridge | 403 | 52.4 | 59.8 | 82.4 | 86.6 |
| Comparison | 97 | 58.8 | 60.5 | 99.5 | 97.4 |

Bridge questions need a fact found in the first paragraph to find the second,
which is exactly what interleaved retrieval provides. Comparison questions name
both entities in the question, so one retrieval already finds them.

![F1 by question type](figures/f1_by_question_type.png)

**Against the paper.** The paper reports, for Flan-T5-XXL on HotpotQA, +7.9
recall and +9.4 F1 for IRCoT over OneR (see [`paper_analysis.md`](paper_analysis.md)).
Our gains are in the same direction and smaller. The absolute numbers are not
comparable: our corpus is much smaller and easier than full Wikipedia (OneR
already reaches 85.7 recall), the model is 14 times smaller, and only one
prompt set was run.

### Tune split (100 questions)

| System | EM | F1 | Set recall | Retrieval calls |
|---|---|---|---|---|
| OneR | 45.0 | 58.7 | 86.0 | 1.00 |
| IRCoT | 52.0 | 65.8 | 92.5 | 1.98 |

## 4. How IRCoT behaves with Flan-T5-large

IRCoT stopped because the chain of thought wrote "answer is" on all 500 test
questions. It took two reasoning steps on 491 of them (one step on 7, three on
1, five on 1). In practice the loop is: retrieve with the question, write one
bridging sentence, retrieve with it, then write "So the answer is …".

The fixed-budget control shows what that means
(figure: [`f1_vs_retrieval_calls.png`](figures/f1_vs_retrieval_calls.png)):

| System | F1 | Retrieval calls | LLM calls | Input tokens | LLM time / question |
|---|---|---|---|---|---|
| `ircot_fixed1` | 52.3 | 1.00 | 1.00 | 5,523 | 8.2 s |
| `ircot_fixed2` | 59.9 | 1.99 | 2.00 | 10,970 | 14.2 s |
| `ircot_fixed3`–`8` | 59.9 | 1.99 | 2.99 | 16,379–16,423 | — |
| IRCoT (budget 8) | 59.9 | 1.99 | 2.99 | 16,423 | 20.7 s |

`ircot_fixed2` gives the same answer as IRCoT on all 500 test questions with a
third fewer LLM calls and input tokens, because it skips the final reasoning step
whose only content is "answer is …"; the reader produces the answer anyway. One
retrieval is clearly not enough (IRCoT − fixed1: +7.6 F1, [4.7, 10.6]; +12.3
recall, [10.5, 14.2]).

![Quality against retrieval calls](figures/f1_vs_retrieval_calls.png)

## 5. ECARS

### Tune sweep (100 questions)

| Setting | EM | F1 | Set recall | Retrieval calls | LLM calls |
|---|---|---|---|---|---|
| fraction 0.5 / 0.75 / 1.0, soft_mean 0.75 | 51.0 | 64.9 | 89.5 | 1.81 | 3.27 |
| soft_mean 0.5 | 46.0 | 59.1 | 86.0 | 1.69 | 2.99 |
| **soft_mean 1.0 (chosen)** | 52.0 | 65.8 | 92.5 | 1.98 | 3.64 |
| IRCoT, for reference | 52.0 | 65.8 | 92.5 | 1.98 | 2.98 |

Four settings behave identically because, with a single requirement (see below),
`fraction` coverage is either 0 or 1 and thresholds 0.5–1.0 give the same rule.
Against IRCoT, the earlier-stopping settings lost F1: −0.8 [−3.0, 0.5] for
`fraction 1.0` (4 answers changed) and −6.6 [−11.5, −2.3] for `soft_mean 0.5`.
For `fraction 1.0`, 20 questions stopped on `coverage_reached`, 18 of them
right after the first retrieval, i.e. the judge declared the question
answerable from the first six paragraphs alone. The selection rule therefore picked the setting that
stops latest, which behaves almost like IRCoT.

### Test (500 questions)

| System | EM | F1 | Set recall | Retrieval calls | LLM calls | Input tokens | LLM time / question |
|---|---|---|---|---|---|---|---|
| IRCoT | 49.2 | 59.9 | 88.7 | 1.99 | 2.99 | 16,423 | 20.7 s |
| `ircot_fixed2` | 49.2 | 59.9 | 88.7 | 1.99 | 2.00 | 10,970 | 14.2 s |
| ECARS (soft_mean 1.0) | 49.2 | 59.9 | 88.7 | 1.99 | 3.63 | 14,926 | 20.3 s + judge |

* Answers are identical to IRCoT on 500/500 questions; the final pools are
  identical on 499/500.
* Stop reasons: `cot_answered` 322, `no_progress` 178. `coverage_reached` never
  fired at threshold 1.0.
* LLM calls per question: decompose 1.00, reason 1.63, read 1.00. ECARS saved
  0.37 reasoning calls per question against IRCoT (the 178 `no_progress` stops
  skip the "answer is" step) and spent 1.00 on decomposition.
* The judge ran 2,635 checks: 2,158 `NOT_SUPPORTED`, 276 `PARTIAL`, 201
  `SUPPORTED`. Its compute (a RoBERTa-base forward pass per paragraph) is **not**
  included in the token or time columns.

![LLM cost per question](figures/llm_cost.png)

### Why decomposition failed

Flan-T5-large did not produce valid JSON for the decomposition prompt on any
question. Its typical output was `["id": 1, "question": "..."]`, a list with
key-value pairs but no braces. ECARS then falls back to the whole question as a
single requirement (`requirements_parse_error` on 500/500). The earlier CPU
check with Flan-T5-base showed the same thing. So the per-requirement part of
ECARS, the part that should matter most for bridge questions, was never
exercised. Testing it needs a model that follows the JSON format, such as an
instruction-tuned 7B+ model or an API model.

### Verdict

On this setup ECARS adds cost and no quality. The simple control it has to beat,
a fixed budget of two retrievals, matches IRCoT with fewer calls than either
IRCoT or ECARS. A fair second test needs: a model that can decompose and judge,
a harder corpus where IRCoT takes more than two steps, and more than one prompt
set.

## 6. Caveats

* **Easier corpus.** The corpus is pooled from HotpotQA distractor paragraphs
  (24,835), not the paper's full Wikipedia index. Absolute numbers are not
  comparable with the paper; only the comparison between systems on the same
  corpus is.
* **One prompt set, one seed.** The paper reports mean ± std over three prompt
  sets. We ran set 1 only, so no variance across prompts is shown.
* **Smaller model.** Flan-T5-large (0.8B) instead of Flan-T5-XXL (11B) or GPT-3.
* **Tune split is small.** 100 questions; the ECARS settings differ by a few
  answers, so the choice among them is noisy.
* **Judge cost not counted.** ECARS's token and time columns exclude the
  extractive-QA judge.
* **Wall-clock time is not meaningful.** Runs were resumed across Colab and
  Kaggle and reuse cached LLM responses. The time columns above are LLM time per
  question as first measured (kept in the cache), on a T4 in fp32. The
  `avg_latency_s` column in `summary.csv` includes cache hits and should not be
  quoted.
* **`error_rate` for ECARS is 1.0** in `metrics.json` because every question
  recorded the decomposition parse error, not because runs crashed. All 500
  questions have answers.

## 7. Reproducing this report

```bash
# the runs (GPU): follow notebooks/colab_runner.ipynb, or docs/experiments.md
# confidence intervals, e.g. IRCoT vs OneR on test
python scripts/paired_bootstrap.py results/published/flan-t5-large_t4/hotpotqa/test ircot oner --metric f1
# the figures
python scripts/make_report_figures.py --root results/published/flan-t5-large_t4 --out docs/figures
```

The tables in this report were computed from the committed `metrics.json` and
`per_question.csv` files. The per-question prediction records (30 MB) are not
committed.
