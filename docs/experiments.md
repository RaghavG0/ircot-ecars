# Experiments

This document describes the experiments the code supports and how to run them.
**No full experiment has been run yet.** The numbers in
`implementation_log.md` are plumbing checks on a handful of questions, not
results. Nothing in this repository reports an ECARS improvement.

## 1. Questions the experiments answer

1. **Reproduction.** Does our IRCoT beat one-shot retrieval (OneR) on retrieval
   recall and answer F1, in the same direction as the paper (Tables 1–4)?
2. **Extension.** At a matched average number of retrieval calls, does ECARS
   reach the same or better recall and F1 than IRCoT stopped after a fixed
   number of retrieval calls? Does it use fewer calls than full IRCoT for similar
   quality?
3. **Ablations.** Which coverage aggregation and threshold work best on the tune
   split? Does letting ECARS keep retrieving after the CoT says "answer is"
   (`override_cot_exit`) help?

## 2. Systems

| ID | System | Command | Run name |
|---|---|---|---|
| A | One-shot RAG (OneR): one BM25 call with the question, K = 15, then the reader | `scripts/run_baseline_rag.py` | `oner` |
| B | IRCoT (faithful): CoT exit, step cap 8 | `scripts/run_ircot.py` | `ircot` |
| B′ | IRCoT stopped after *n* retrieval calls (fixed-budget control) | `scripts/run_sweep.py --budgets` | `ircot_fixed{n}` |
| C | IRCoT + ECARS | `scripts/run_ecars.py` | `ecars_{aggregation}{threshold}_{judge}` |
| C′ | ECARS with `override_cot_exit` (ablation) | `run_ecars.py --set ecars.override_cot_exit=true` | `..._override` |

All systems share the same retriever, corpus, LLM, prompts, reader and pool
rules. Only the stopping policy differs between B, B′ and C.

**Why B′ matters.** A stopping rule that retrieves less will look efficient and
one that retrieves more will look accurate. The fixed-budget sweep draws the
recall/F1 versus retrieval-calls curve for plain IRCoT. ECARS is only useful if
its point lies **above** that curve. Comparing ECARS only with full IRCoT would
not show this.

## 3. Data and splits

* Default dataset: HotpotQA dev (distractor setting), see `data/README.md`.
* `questions_tune.jsonl`: 100 questions, for choosing K, M, the ECARS threshold,
  aggregation and patience. Same size as the paper's tuning set.
* `questions_test.jsonl`: 500 questions, run **once** with the settings chosen
  on tune. Same size as the paper's test set.
* The two splits are disjoint and exclude every question used as a few-shot
  demonstration (`split_questions` checks this; a test enforces it).
* The final answer is never used in any stopping decision. ECARS sees only the
  question, the requirements, the retrieved paragraphs and the judge's verdicts.

## 4. Metrics

| Group | Metrics | Source |
|---|---|---|
| Answer | EM, token F1 (SQuAD normalisation, max over gold answers) | `evaluation/answer_metrics.py` |
| Retrieval | Set recall of gold supporting titles over the final pool (the paper's metric); Recall@k, Precision@k, MRR and nDCG@k for k ∈ {2, 5, 10, 15} over the pool in retrieval order; answer-in-pool | `evaluation/retrieval_metrics.py` |
| Efficiency | Retrieval calls, reasoning iterations, LLM calls by purpose (reason, read, decompose, judge), input/output tokens (including cache tokens), latency, retrieved documents, cost estimate, stop-reason counts | `evaluation/efficiency_metrics.py` |

ECARS's judge and decomposition calls are counted in its LLM calls and tokens.
Leaving them out would make ECARS look cheaper than it is.

The paper reports mean ± std over three demonstration sets. Our scripts take
the set as `--set prompts.prompt_set=1|2|3`; run all three for a faithful
comparison, or report one set and say so.

## 5. Running

Prepare data and the index once (see `README.md` for installation):

```bash
python scripts/prepare_data.py                 # HotpotQA dev distractor → data/processed/hotpotqa
python scripts/build_index.py                  # BM25 index → indexes/hotpotqa/bm25
```

Tune split, one config at a time:

```bash
python scripts/run_baseline_rag.py --config configs/default.yaml --split tune
python scripts/run_ircot.py        --config configs/ircot_baseline.yaml --split tune
python scripts/run_ecars.py        --config configs/ecars.yaml --split tune
```

The full sweep on the tune split (B, B′ for budgets 1–8, C for every threshold
and aggregation), with one shared retriever and LLM cache:

```bash
python scripts/run_sweep.py --config configs/ecars.yaml --split tune --with-baselines \
    --budgets 1,2,3,4,5,6,7,8 --thresholds 0.5,0.75,1.0 --aggregations fraction,soft_mean
python scripts/evaluate.py --runs results/runs --out results/summary.csv
```

Then pick the settings on tune, and run each chosen system once on test:

```bash
python scripts/run_ecars.py --config configs/ecars.yaml --split test \
    --set ecars.coverage.threshold=<chosen> --set ecars.coverage.aggregation=<chosen>
```

**On Colab:** `notebooks/colab_runner.ipynb` runs all of the above with
`configs/colab_gpu.yaml` (Flan-T5 for reasoning and reading, the extractive-QA
model as the ECARS judge), chooses the ECARS setting on tune with
`scripts/choose_settings.py` (highest tune F1; ties go to fewer retrieval calls),
runs test once, and packages the outputs with `scripts/package_results.py`.

Switch the model with a config (`configs/anthropic.yaml`, `configs/gemini.yaml`, `configs/ollama.yaml`)
or `--set llm.model=...`. Use `--limit N` for a quick partial run.

## 6. Cost and time (estimates, not measurements)

* IRCoT makes up to 8 reasoning calls plus one reader call per question. Each
  prompt holds the demonstrations plus up to 15 paragraphs, so prompts are
  several thousand tokens.
* ECARS adds one decomposition call per question and up to
  `judge_top_n × open requirements` judge calls per retrieval round (cached, and
  never repeated for the same paragraph and requirement).
* On CPU, Flan-T5 is only practical for a handful of questions (see the timing
  in `implementation_log.md`). Use a GPU (Colab T4 or better) for Flan-T5-large
  or XL, or an API model.
* `configs/anthropic.yaml` carries prices for cost estimates. Check current
  prices before relying on them.

## 7. Reporting rules

* Report test numbers from one run of the settings chosen on tune.
* Report the fixed-budget curve next to ECARS.
* Report ECARS's extra LLM calls and tokens.
* State the corpus: the pooled HotpotQA corpus is much easier than the paper's
  full Wikipedia corpus, so absolute numbers are **not** comparable with the
  paper's tables. Compare directions and gaps, not absolute values.
* If ECARS does not help, report that.
