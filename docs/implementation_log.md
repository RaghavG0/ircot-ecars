# Implementation log

A record of what was built, what was checked, and what is still open. Dates are
2026-12-19 to 2026-12-20.

## 1. Sources read

* The IRCoT paper (ACL 2023), read in full from the ACL Anthology PDF. Numbers
  transcribed into `paper_analysis.md` were checked against the PDF text.
* The official code, StonyBrookNLP/ircot at commit
  `3c1820f698eea5eeddb4fba3c56b64c961e063e4`: `commaqa/inference/ircot.py`,
  `prompt_reader.py`, the generators, `run.py` (prompt sets) and the
  `base_configs/`. Where the paper and code differ, the code was followed and
  the difference documented.
* Related work for ECARS (HALT, Stop-RAG, TASR, Sufficient Context, and others;
  see `ecars_design.md` §2). MAGNET (arXiv 2612.16618) could not be fetched.

## 2. What is implemented

| Area | Status |
|---|---|
| Config system (strict YAML, `extends`, `--set`) | Done, tested |
| Data preparation for HotpotQA (download, splits, pooled corpus, manifest) | Done, run on real data |
| Loaders for 2WikiMultihopQA, MuSiQue, IRCoT-processed files | Done, unit-tested on small samples; not run on the full files |
| BM25 (title + text fields), dense (FAISS or numpy), hybrid (RRF, weighted), cross-encoder reranker | Done, tested; BM25 built on real data |
| LLM clients: local Hugging Face, Anthropic, OpenAI-compatible, scripted mock; SQLite cache; usage ledger | Done; HF client run on real data; API clients tested against fake SDK clients (request shape, usage, refusal, errors) but never called live, because no API key was available |
| Vendored IRCoT prompts and prompt sets, prompt fitting | Done, tested |
| IRCoT loop with explicit state, CoT exit policy, fixed-budget variant | Done, tested, run on real data |
| One-shot RAG baseline | Done, tested, run on real data |
| ECARS: requirement extraction, LLM and extractive-QA judges, evidence tracker, coverage, controller, policy | Done, tested; run on real data with a model too small to judge (see §4). The extractive-QA judge was checked with the real SQuAD 2.0 model |
| Metrics and evaluator, run summaries, sweep script | Done, tested |
| Analysis notebook (6 plots, refuses to plot without results) | Done; executed against the CPU check outputs and against an empty folder |

## 3. Checks run

| Check | Result |
|---|---|
| `pytest` (unit + integration + offline smoke test) | 127 passed on Python 3.13 with all extras (about 7 s), including one slow test that loads the real SQuAD 2.0 model. On Python 3.10 with core + dev + API extras only: 125 passed, 1 skipped (FAISS not installed), 1 deselected (slow) |
| `ruff check src scripts tests` | Clean |
| `mypy src` | Clean (Python 3.13 with all extras, and Python 3.10 with core + API extras) |
| `scripts/smoke_test.py` (mock LLM, fixture corpus, all systems) | Runs; numbers are plumbing only |
| `prepare_data.py` on HotpotQA dev distractor | 7,405 questions → 100 tune, 500 test, 2,000 extra; 24,835 paragraphs; ~7 s |
| `build_index.py` (BM25) | ~3 s to build, 6.5 MB on disk |

**Retrieval-only check** (BM25, question as query, tune split, 100 questions,
pooled corpus). This is a property of the corpus and retriever, not a result of
the method:

| Query | Recall@2 | Recall@6 | Recall@15 |
|---|---|---|---|
| Raw question | 0.620 | 0.775 | 0.860 |
| Wh-words removed (as the official code does) | 0.625 | 0.785 | 0.860 |

All gold titles are present in the corpus for 100/100 tune questions.

## 4. Small CPU runs with a real model

Flan-T5-**base** (250M parameters) on a 4-core CPU, first 5 tune questions,
default settings otherwise (K = 6, M = 2, prompt set 1, direct reader). The
purpose was to check that each system runs end to end on real data with a real
model. **Five questions cannot support any claim about quality**, and
Flan-T5-base is far weaker than the paper's models.

| System | EM | F1 | Set recall | Retrieval calls | LLM calls | Wall time |
|---|---|---|---|---|---|---|
| OneR | 0.8 | 0.8 | 1.0 | 1.0 | 1.0 | ~13 s / question |
| IRCoT | 0.6 | 0.6 | 0.9 | 6.8 | 7.8 | ~2 min / question |
| ECARS (fraction, τ = 1.0, LLM judge) | 0.8 | 0.8 | 0.9 | 2.0 | 9.0 | ~13 s / question (reasoning prompts came from the IRCoT run's cache) |

What the runs showed:

* **IRCoT behaves as specified.** One question stopped on "So the answer is:
  Fox."; four hit the 8-step cap, and on those the exit happened right after
  the 8th sentence, before another retrieval, as in the official code.
* **Flan-T5-base repeats itself.** On the capped questions it produced the same
  CoT sentence again and again, so IRCoT issued the same query repeatedly. The
  paper's rules have no guard for this; ECARS's repeated-query rule is one.
* **Flan-T5-base cannot act as the ECARS decomposer or judge.** All 5
  decompositions failed to parse (fallback: the question as the only
  requirement) and all 30 judge outputs were `UNPARSEABLE`. Coverage stayed 0
  and ECARS stopped on `no_progress` after 2 retrieval calls every time. This
  confirms the fallbacks work, and that ECARS needs a stronger model as judge.
* LLM-call totals include ECARS's decomposition and judge calls (1 + 6 per
  question here).

The model download needed `HF_HUB_DISABLE_XET=1` in this environment because
the network proxy blocks the Xet storage host; normal machines do not need it.

## 4b. Gemini API check (2026-12-20)

A `gemini` provider was added (REST `generateContent`, standard library only)
and tried with a free-tier Gemini API key:

* `gemini-4-hydrogen` and `gemini-4-helium` returned 503 "high demand" on every
  try; the Pro models returned 429 (no free-tier quota).
* `gemini-3.8-flash` worked. OneR on the first 10 tune questions: EM 0.8,
  F1 0.96, set recall 1.0, about 10,800 input tokens per question. **Ten
  questions are a plumbing check, not a result.** Latency is not meaningful:
  it includes waits for 429/503 retries (1 s to 312 s per question).
* IRCoT then hit the free tier's requests-per-day cap for that model after
  fewer than 30 requests in total (the API said it resets in about 18 hours). The
  client now stops a run cleanly on a daily-quota error, keeps the finished
  questions, and resumes on the next run.

At roughly 10 LLM calls per IRCoT question (more for ECARS), the protocol in
`experiments.md` needs thousands of requests, so it needs a paid Gemini tier,
another API, or a GPU.

## 4c. Full HotpotQA run on a GPU (2026-12-20)

* Flan-T5-large on a Tesla T4 (fp32), torch 2.11.0+cu130, transformers 5.20.2,
  run with `notebooks/colab_runner.ipynb` (Colab, then resumed on Kaggle).
* Tune (100 questions): OneR, IRCoT, `ircot_fixed1..8`, six ECARS settings with
  the extractive-QA judge. Chosen setting: `soft_mean`, threshold 1.0.
* Test (500 questions): OneR, IRCoT, `ircot_fixed1..8`, chosen ECARS.
* Checked before writing the report: every run has n = 100 or 500, the test
  question ids match the local split, and `ircot_fixed6..8` reproduce IRCoT's
  aggregate numbers exactly.
* Results, figures and caveats: `results_report.md`. Compact outputs are in
  `results/published/flan-t5-large_t4/`; the 30 MB prediction records are not
  committed.

## 5. Fixes made along the way

* The sentence splitter treated "no." as an abbreviation, so "So the answer is:
  no. So …" did not split. "no" now blocks a split only before a digit.
* The first draft kept wh-words in the initial query. The official code removes
  them from every query, so this was changed to match.
* The first draft of `paper_analysis.md` said demonstrations were dropped with
  `removal_method="last_first"`. The released configs disable that step; the
  dropping that applies is `fit_prompt_into_given_limit(remove_method="first")`
  at generation time, which is what the code here does. The doc was corrected.
* Judge raw outputs were stored on the verdict object but not in the exported
  evidence records. They are now exported (`judge_raw_output`), with a test.
* The extractive-QA judge used the transformers `question-answering` pipeline,
  which transformers 5 removed. It now runs the model directly; a test with the
  real model checks that a supporting paragraph is SUPPORTED and a merely
  similar one is NOT_SUPPORTED.
* Third-party type stubs (transformers, anthropic, openai) caused five mypy
  errors once those packages were installed; fixed without `# type: ignore`.
* The FAISS test failed when FAISS was not installed. It now skips in that
  case, and a new test checks the numpy fallback gives the same scores.
* **Sweep bug.** `run_sweep.py` shares one set of components across runs, and
  `build_pipeline` read the budget and ECARS threshold from the components'
  config instead of each run's config. Every fixed-budget run failed, and every
  ECARS threshold run would have used the same threshold. Found by a dry run of
  the Colab notebook; fixed, with a regression test.
* On GPUs without native bfloat16 (such as the Colab T4), Flan-T5 now runs in
  float32; T5 overflows in float16.
* LLM responses served from the local cache are now counted
  (`local_cache_hits`), because they keep their original latency.

## 6. Open items

* Re-run ECARS with a decomposer and judge that follow the JSON format
  (instruction-tuned 7B+ or an API model).
* Run all three demonstration sets for mean ± std.
* Run 2WikiMultihopQA and MuSiQue.
* Read MAGNET (arXiv 2612.16618) and update `ecars_design.md` §2.
* Measure requirement-extraction accuracy on a hand-labelled sample.
