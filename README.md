# IRCoT + ECARS

A reproduction of **Interleaving Retrieval with Chain-of-Thought Reasoning
(IRCoT)** (Trivedi et al., ACL 2023, [paper](https://aclanthology.org/2023.acl-long.557/),
[official code](https://github.com/StonyBrookNLP/ircot)), with one proposed
extension: **ECARS, Evidence-Coverage-Aware Retrieval Stopping**.

> **Status.** Code, tests and documentation are complete, and the full HotpotQA
> protocol has been run once with Flan-T5-large (500 test questions). IRCoT beats
> one-shot retrieval by +6.2 F1; ECARS gave no benefit. See
> [`docs/results_report.md`](docs/results_report.md).

## What it does

**IRCoT** answers multi-hop questions by alternating two steps: write the next
sentence of a chain of thought, then use that sentence as a search query. Each
new fact found helps decide what to search for next. A separate reader answers
from the collected paragraphs.

**ECARS** changes only *when that loop stops*. IRCoT stops when the chain of
thought writes "answer is" or after 8 steps. ECARS breaks the question into
requirements (the facts it needs), asks a judge whether the retrieved paragraphs
actually support each one, and stops once they are all covered, when retrieval
stops adding support, or when the budget runs out. The idea is close to
HALT (2026), so ECARS is **not claimed to be novel**; see
[`docs/ecars_design.md`](docs/ecars_design.md) §2.

```mermaid
flowchart TD
    Q[Question] --> REQ[ECARS: identify requirements]
    Q --> R0[BM25: question as query]
    R0 --> POOL[(Paragraph pool, at most 15)]
    POOL --> TRACK[ECARS: judge support per requirement]
    TRACK --> COV[Coverage estimator]
    COV --> CTRL{Stopping controller}
    CTRL -- "STOP: all requirements supported, or no new evidence" --> READ
    CTRL -- BUDGET_EXHAUSTED --> READ
    CTRL -- CONTINUE --> REASON[IRCoT: next chain-of-thought sentence]
    REASON --> EXIT{"says 'answer is'?"}
    EXIT -- yes --> READ[Reader answers from the pool]
    EXIT -- no --> QRY[Query = that sentence, wh-words removed]
    QRY --> RET[BM25: retrieve K] --> POOL
```

Plain IRCoT is the same diagram without the ECARS boxes. Both run through one
shared loop and differ only in the stopping-policy object, so any difference in
results comes from the stopping rule.

## Repository layout

```
configs/      YAML configs (default, IRCoT, ECARS, Anthropic API, Gemini API, Ollama, offline smoke test)
data/         raw and processed data (git-ignored) + data/README.md
docs/         paper analysis, architecture, design, experiments, limitations, interview prep, log
notebooks/    analysis.ipynb (6 plots; draws nothing until results exist)
results/      run outputs (git-ignored) + results/README.md
scripts/      prepare_data, build_index, run_baseline_rag, run_ircot, run_ecars, run_sweep, evaluate, smoke_test
src/ircot_ecars/
  retrieval/  BM25, dense (FAISS), hybrid, reranker
  reasoning/  LLM clients, prompts, reasoning-step / query / answer generation
  pipeline/   state, evidence pool, stopping policies, IRCoT and one-shot RAG
  ecars/      requirements, support judges, evidence tracker, coverage, controller
  evaluation/ answer, retrieval and efficiency metrics
  datasets/   loaders, preprocessing, splits
  resources/  vendored IRCoT prompts (Apache-2.0) and ECARS prompts
tests/        unit, integration and offline smoke tests
```

## Installation (macOS and Linux)

Python 3.10 or newer.

```bash
git clone https://github.com/RaghavG0/ircot-ecars.git
cd ircot-ecars
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

pip install -e ".[dev]"            # core: BM25, mock LLM, tests (no torch)
pip install -e ".[local]"          # + Flan-T5, dense retrieval, reranker, extractive-QA judge
pip install -e ".[api]"            # + Anthropic and OpenAI-compatible clients
pip install -e ".[analysis]"       # + notebook and plots
```

`pip install -r requirements.txt` installs everything at once.

The local model runs on CUDA if available, then Apple-Silicon MPS, then CPU.
Force a device with `--set llm.device=cpu|cuda|mps`.

## Quick start

1. **Offline check (about a minute, no downloads, no GPU, no key):**

   ```bash
   pytest -q -m "not slow"     # the one slow test downloads a 500 MB model
   python scripts/smoke_test.py
   ```

   The smoke test runs all systems on a 4-question synthetic fixture with a
   scripted mock LLM. Its numbers only show that the plumbing works.

2. **Real data:**

   ```bash
   python scripts/prepare_data.py     # HotpotQA dev → 100 tune / 500 test questions + pooled corpus
   python scripts/build_index.py      # BM25 index, a few seconds
   ```

3. **Run the systems on a few tune questions:**

   ```bash
   python scripts/run_baseline_rag.py --config configs/default.yaml       --split tune --limit 10
   python scripts/run_ircot.py        --config configs/ircot_baseline.yaml --split tune --limit 10
   python scripts/run_ecars.py        --config configs/ecars.yaml          --split tune --limit 10
   ```

   Each run writes `predictions.jsonl`, `metrics.json` and `per_question.csv`
   under `results/runs/`.

4. **Full protocol** (tune sweep, then one test run per chosen setting): see
   [`docs/experiments.md`](docs/experiments.md). The easiest way to run it is
   [`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb) on a free Colab
   GPU: it saves to Google Drive (resumable), picks the ECARS setting on the tune
   split, runs the test split once, and zips the results.

## Choosing a model

| Option | Config | Hardware | Notes |
|---|---|---|---|
| Flan-T5 (local) | `configs/default.yaml` (Flan-T5-large) | GPU recommended; `--set llm.model=google/flan-t5-xl` needs about 12 GB of GPU memory | The paper's open model family. On CPU, Flan-T5-base took about 2 minutes per IRCoT question on 4 cores. Too small to serve as the ECARS judge. |
| Claude (API) | `configs/anthropic.yaml` | none | `export ANTHROPIC_API_KEY=...` or `ant auth login`. Uses prompt caching for the few-shot prefix and server-side refusal fallbacks. |
| Gemini (API) | `configs/gemini.yaml` | none | `export GEMINI_API_KEY=...`. No extra package needed. Default model `gemini-4-hydrogen`; switch with `--set llm.model=gemini-3.8-flash` if it reports high demand. Overload and rate-limit errors are retried with backoff. |
| Ollama or vLLM (local server) | `configs/ollama.yaml` | GPU or a fast CPU | Any OpenAI-compatible endpoint; change `--set llm.base_url=...` if the server is not at `http://localhost:11434/v1`. |

Keys are read from environment variables only. Copy `.env.example` to `.env`
for your own use; `.env` is git-ignored. Never commit keys.

Any config value can be overridden: `--set ircot.k=4 --set prompts.prompt_set=2`.

## Fidelity to the paper

The loop, query rules (last non-reasoning sentence, wh-words removed), pool
rules (fuzzy de-duplication, 600-word skip, cap of 15), vendored prompts, the
three demonstration sets, prompt fitting, reader and metric follow the official
code. The main deviations are an in-process BM25 instead of Elasticsearch, a
**pooled corpus that makes retrieval much easier than the paper's full
Wikipedia** (so absolute numbers are not comparable), modern models in place of
code-davinci-002, and a rule-based sentence splitter. Details:
[`docs/paper_analysis.md`](docs/paper_analysis.md) §9 and
[`docs/architecture_comparison.md`](docs/architecture_comparison.md).

## Documentation

| Document | Contents |
|---|---|
| [`paper_analysis.md`](docs/paper_analysis.md) | The paper, checked against the PDF and the official code |
| [`architecture_comparison.md`](docs/architecture_comparison.md) | Paper vs. official code vs. this reproduction vs. ECARS |
| [`architecture.md`](docs/architecture.md) | How this code is organised |
| [`implementation_details.md`](docs/implementation_details.md) | Retrieval, LLM layer, prompts, the loop, outputs |
| [`ecars_design.md`](docs/ecars_design.md) | ECARS: motivation, related work, design, pseudocode, hyperparameters |
| [`experiments.md`](docs/experiments.md) | Systems, splits, metrics, commands, reporting rules |
| [`limitations.md`](docs/limitations.md) | Everything that limits the conclusions |
| [`implementation_log.md`](docs/implementation_log.md) | What was built and checked, with the CPU check outputs |
| [`interview_preparation.md`](docs/interview_preparation.md) | 46 questions and answers about the project |

## Results

One run of the protocol in [`docs/experiments.md`](docs/experiments.md) on
HotpotQA: Flan-T5-large on a T4 GPU, official prompt set 1, BM25 over a corpus
pooled from the HotpotQA distractor paragraphs, 100 tune and 500 test questions.
Full report: [`docs/results_report.md`](docs/results_report.md). Raw metrics:
[`results/published/flan-t5-large_t4/`](results/published/flan-t5-large_t4/).

Test split (500 questions):

| System | EM | F1 | Gold-paragraph recall | Retrieval calls | LLM calls | Input tokens |
|---|---|---|---|---|---|---|
| One-shot retrieval (K=15) | 42.6 | 53.7 | 85.7 | 1.00 | 1.00 | 5,532 |
| IRCoT | 49.2 | 59.9 | 88.7 | 1.99 | 2.99 | 16,423 |
| IRCoT, fixed budget of 2 retrievals | 49.2 | 59.9 | 88.7 | 1.99 | 2.00 | 10,970 |
| IRCoT + ECARS (chosen on tune) | 49.2 | 59.9 | 88.7 | 1.99 | 3.63 | 14,926 |

* **IRCoT vs one-shot retrieval:** +6.2 F1 (95% paired-bootstrap CI [3.3, 9.3])
  and +3.0 recall ([0.9, 5.1]), concentrated on bridge questions. This matches
  the paper's direction; the paper's Flan-T5-XXL gain on HotpotQA is +9.4 F1.
* **ECARS:** identical answers to IRCoT on all 500 questions, at more LLM calls
  than a plain fixed budget of two retrievals. Flan-T5-large could not produce
  the decomposition (500/500 fell back to the whole question), so the
  per-requirement part of ECARS was not tested. No benefit is claimed.
* Absolute numbers are **not comparable with the paper**: the pooled corpus is
  much easier than full Wikipedia, the model is smaller, and one prompt set was
  run. ECARS's judge compute is not counted in the token column.

![Answer F1 against retrieval calls](docs/figures/f1_vs_retrieval_calls.png)

## Licence and credits

Apache-2.0. The prompts in `src/ircot_ecars/resources/prompts/` are copied from
[StonyBrookNLP/ircot](https://github.com/StonyBrookNLP/ircot) (Apache-2.0); see
`NOTICE`. Datasets keep their own licences (see `data/README.md`).

If you use IRCoT, cite the original paper:

```bibtex
@inproceedings{trivedi-etal-2023-interleaving,
  title     = {Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive Multi-Step Questions},
  author    = {Trivedi, Harsh and Balasubramanian, Niranjan and Khot, Tushar and Sabharwal, Ashish},
  booktitle = {Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)},
  year      = {2023},
  pages     = {10014--10037},
  url       = {https://aclanthology.org/2023.acl-long.557}
}
```
