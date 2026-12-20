# Architecture

This document describes how the code is organised. For how it compares with the
paper and the official repository, see `architecture_comparison.md`. For the
extension, see `ecars_design.md`.

## 1. Package layout

```
src/ircot_ecars/
├── utils/          config (strict pydantic + YAML "extends"), logging, SQLite cache
├── datasets/       schemas, loaders (HotpotQA, 2Wiki, MuSiQue, IRCoT-processed), corpus pooling, splits
├── retrieval/      BM25, dense (FAISS), hybrid fusion, cross-encoder reranker, factory
├── reasoning/      LLM clients, prompt building, reasoning-step / query / answer generators
├── pipeline/       PipelineState, EvidencePool, shared steps, stopping policies, IRCoT and one-shot RAG
├── ecars/          requirements, support judges, evidence tracker, coverage, controller, ECARS policy
├── evaluation/     answer, retrieval and efficiency metrics; evaluator that writes outputs
├── resources/      vendored IRCoT prompts + prompt-set qids; ECARS prompts
├── experiments.py  wiring: build components, run a system over a split, summarise runs
└── cli.py          shared argparse helpers for scripts/
```

Every module has one job, and the scripts in `scripts/` are thin wrappers around
`experiments.py`.

## 2. Main abstractions

| Abstraction | Where | Role |
|---|---|---|
| `Retriever` (Protocol) | `retrieval/base.py` | `retrieve(query, k) -> list[RetrievedDoc]`. BM25, dense, hybrid and reranking retrievers all satisfy it. |
| `LLMClient` | `reasoning/llm_client.py` | `complete(PromptParts, purpose=...) -> LLMResponse`. Handles caching, timing, token accounting and error wrapping. Providers: `hf_local`, `anthropic`, `gemini`, `openai_compatible`, `mock`. |
| `PromptBuilder` | `reasoning/prompts.py` | Builds IRCoT reasoning and reader prompts from the vendored demonstrations and fits them to the context window the way the official code does. |
| `PipelineState` | `pipeline/state.py` | The explicit state object: question, current step, previous steps, retrieved docs, evidence pool, iteration, queries, final answer, token usage, latency, stop decision, errors and a trace. |
| `EvidencePool` | `pipeline/evidence.py` | IRCoT's paragraph pool: fuzzy de-duplication, the 600-word skip rule and the 15-paragraph cap. |
| `StoppingPolicy` (Protocol) | `pipeline/stopping.py` | Decides CONTINUE / STOP / BUDGET_EXHAUSTED after each retrieval and each reasoning step, and may rewrite the next query. |
| `CoTExitPolicy` | `pipeline/stopping.py` | The original IRCoT rule (answer pattern, empty sentence, step cap), with an optional fixed retrieval budget. |
| `ECARSPolicy` | `ecars/ecars_pipeline.py` | The extension: wraps requirement extraction, evidence tracking, coverage estimation and the stopping controller. |

The key design choice: **IRCoT and ECARS share one loop** (`IRCoTPipeline.run`).
They differ only in the `StoppingPolicy` passed in. So every difference between
the IRCoT and ECARS results comes from the stopping policy, not from a second,
slightly different implementation of the loop.

## 3. Control flow of one question

```mermaid
sequenceDiagram
    participant P as IRCoTPipeline
    participant Pol as StoppingPolicy
    participant R as Retriever
    participant L as LLMClient
    participant S as PipelineState
    P->>Pol: start(state)
    P->>R: retrieve(question without wh-words, K)
    R-->>P: docs → EvidencePool → S.retrieved_docs
    P->>Pol: after_retrieval(state, added)
    loop until a decision is not CONTINUE
        P->>L: reasoning prompt (demos + pool + CoT so far)
        L-->>P: first sentence → S.previous_steps
        P->>Pol: after_reasoning(state, step)
        P->>Pol: choose_query(state, default query)
        P->>R: retrieve(query, K)
        P->>Pol: after_retrieval(state, added)
    end
    P->>L: reader prompt (demos + pool) → S.final_answer
```

The step cap (`ircot.max_reasoning_steps`) is checked at the top of every round,
so the loop always ends, whatever the policy returns.

## 4. Data flow and outputs

```mermaid
flowchart LR
    RAW[(raw dataset file)] --> PREP[scripts/prepare_data.py]
    PREP --> Q[questions_tune.jsonl / questions_test.jsonl]
    PREP --> C[corpus.jsonl + manifest.json]
    C --> IDX[scripts/build_index.py] --> I[(indexes/…)]
    Q --> RUN[scripts/run_*.py, run_sweep.py]
    I --> RUN
    RUN --> PRED[predictions.jsonl: one PipelineState record per question]
    PRED --> EVAL[evaluator] --> M[metrics.json + per_question.csv]
    M --> SUM[scripts/evaluate.py → summary.csv] --> NB[notebooks/analysis.ipynb]
```

Runs are resumable. `run_system` skips questions already in
`predictions.jsonl`, and the LLM cache (SQLite, keyed by model, settings and
prompt) means a rerun of the same prompts costs nothing.

## 5. Configuration

All settings live in YAML files under `configs/` and are validated by pydantic
models with `extra="forbid"`, so a misspelt key is an error instead of being
silently ignored. A file can `extends:` another, and any value can be overridden
on the command line with `--set section.key=value`.

| File | Purpose |
|---|---|
| `default.yaml` | All defaults (HotpotQA, BM25, Flan-T5-large, IRCoT K=6, ECARS settings) |
| `ircot_baseline.yaml` | IRCoT reproduction settings |
| `ecars.yaml` | ECARS settings |
| `anthropic.yaml` | Claude via the Anthropic API, Codex-style prompts, CoT reader |
| `gemini.yaml` | Gemini via the Gemini API, Codex-style prompts, CoT reader |
| `ollama.yaml` | Any OpenAI-compatible local server (Ollama, vLLM) |
| `smoke.yaml` | Scripted mock LLM over the test fixtures; no downloads, no API |

## 6. Error handling

* Retriever exceptions and empty results are logged in the state's `errors` and
  `trace`; the loop continues with what it has.
* LLM failures (`LLMError`, `LLMTimeoutError`) stop the loop with reason
  `llm_error`; the reader still runs over the pool, and a reader failure gives an
  empty answer. The question is recorded, not dropped.
* Malformed LLM output for ECARS (decomposition, judge verdict) falls back to a
  safe default (the question as the only requirement; an `UNPARSEABLE` verdict
  that counts as no support) and the raw text is kept for auditing.
* Invalid configuration raises `ConfigError` before any model is loaded.

## 7. Extension points

* New retriever: implement `retrieve(query, k)` and add it to `build_retriever` in `retrieval/factory.py`.
* New LLM provider: subclass `LLMClient` and implement `_generate`.
* New stopping rule: implement the `StoppingPolicy` protocol; the loop, pool,
  reader, metrics and outputs are reused unchanged.
