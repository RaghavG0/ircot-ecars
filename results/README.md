# Results

This folder receives run outputs, which are git-ignored by default (every
subfolder of `results/`, `results/*.csv`, `results/*.json`). The one exception is
`results/published/`, which holds the compact outputs of complete runs of the
protocol in `docs/experiments.md`:

* `published/flan-t5-large_t4/`: HotpotQA, Flan-T5-large on a T4, tune and
  test. Metrics, per-question CSVs, configs, summaries, the chosen ECARS
  setting and the environment. Prediction records are left out (30 MB). Report:
  `docs/results_report.md`.

## Layout

```
results/runs/<experiment>/<dataset>/<split>/<run_name>/
├── config.yaml          full config snapshot for the run
├── predictions.jsonl    one PipelineState record per question (queries, CoT steps,
│                        pool, stop decision and reason, usage per purpose, trace,
│                        and for ECARS: requirements, judge verdicts with raw outputs,
│                        coverage per round)
├── metrics.json         aggregate answer, retrieval and efficiency metrics
└── per_question.csv     one row of metrics per question
results/summary.csv      one row per run (scripts/evaluate.py or run_sweep.py)
```

Run names: `oner`, `ircot`, `ircot_fixed{n}`, and
`ecars_{aggregation}{threshold}_{judge}` (plus `_override` for the ablation).

## Sharing results

`python scripts/package_results.py --config <config> --out-dir <dir>` writes
`results_compact.zip` (metrics, per-question CSVs, configs, summaries, the chosen
setting) and `results_full.zip` (plus every prediction record).

## Making the plots

`notebooks/analysis.ipynb` reads `results/summary.csv` and the per-run folders.
If there are no results, it says so and draws nothing.

## Reporting

* Quote test-split numbers only from the settings chosen on the tune split.
* Show ECARS next to the fixed-budget IRCoT curve, with its judge and
  decomposition calls included in the cost.
* Mention the pooled corpus whenever you compare with the paper.
