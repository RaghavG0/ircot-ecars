# Data

Nothing in `data/raw/` or `data/processed/` is committed (see `.gitignore`).
`scripts/prepare_data.py` downloads or reads the raw file and writes the
processed files described below.

## Datasets

| Dataset | Status here | Source | Licence | Split used |
|---|---|---|---|---|
| HotpotQA (distractor) | Wired end to end (default) | Downloaded automatically from the Hugging Face Hub (`hotpotqa/hotpot_qa`, `distractor/validation`). Original: <https://hotpotqa.github.io/> | CC BY-SA 4.0 | dev (7,405 questions) |
| 2WikiMultihopQA | Loader and prompts ready, not run | <https://github.com/Alab-NII/2wikimultihop> (`dev.json`) | Apache-2.0 | dev |
| MuSiQue (answerable) | Loader and prompts ready, not run | <https://github.com/StonyBrookNLP/musique> (`musique_ans_v1.0_dev.jsonl`) | CC BY 4.0 | dev, answerable questions only |
| IRCoT processed files | Loader ready | Produced by the official repo's processing scripts | as the source dataset | any |

The few-shot demonstrations come from each dataset's **training** set (IRCoT
annotated 20 training questions per dataset). `prepare_data.py` also removes
any demonstration question it finds in the source file, as a safeguard; for
HotpotQA dev it found none.

## Commands

```bash
# HotpotQA: downloads a ~27 MB parquet file on first use
python scripts/prepare_data.py

# 2WikiMultihopQA / MuSiQue: download the dev file yourself, then
python scripts/prepare_data.py --set data.dataset=2wikimultihopqa --raw-path data/raw/2wiki/dev.json
python scripts/prepare_data.py --set data.dataset=musique --raw-path data/raw/musique/musique_ans_v1.0_dev.jsonl
```

## Processed layout (`data/processed/<dataset>/`)

| File | Contents |
|---|---|
| `questions_tune.jsonl` | 100 questions for choosing settings (`QAExample`: qid, question, answers, supporting titles, contexts) |
| `questions_test.jsonl` | 500 questions, used once for final numbers |
| `corpus.jsonl` | Retrieval corpus (`Paragraph`: pid, title, text) |
| `manifest.json` | Source file, SHA-256, seed, counts and how the corpus was built |

## Splits and leakage

* Tune and test are sampled with a fixed seed (`experiment.seed`, default
  13370) and are disjoint. Sizes match the paper (100 tune, 500 test).
* Settings are chosen on tune only. Test is run once with those settings.
* Gold answers and gold supporting titles are used only by the evaluator,
  never inside the retrieval loop.

## Corpus construction

The paper retrieves from full Wikipedia for HotpotQA. That is too large for a
notebook, so we pool the dataset-provided context paragraphs (the gold
paragraphs and the distractors) of the tune, test and 2,000 extra dev questions,
de-duplicated by content. With the defaults this gives 24,835 paragraphs.

This makes retrieval **much easier** than in the paper: every gold paragraph is
in the corpus, and there are far fewer distractors. Absolute recall and F1 are
therefore not comparable with the paper's tables. All systems here use the
same corpus, so comparisons between them are fair.

Reference counts from the default HotpotQA run (`manifest.json`): 7,405 source
questions, 100 tune, 500 test, 2,000 extra, 24,835 paragraphs, source SHA-256
`c20b638c…`.
