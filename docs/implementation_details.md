# Implementation details

This file records *how* the reproduction is built and every place where it
deviates from the paper or the official code. Read it with
[`paper_analysis.md`](paper_analysis.md) (what the paper does) and
[`architecture_comparison.md`](architecture_comparison.md) (side by side).

## 1. Retrieval

| Topic | Choice | Reason / deviation |
|---|---|---|
| BM25 | `retrieval/bm25.py`: Okapi BM25 with k1 = 1.2, b = 0.75 and Lucene IDF `log(1 + (N − df + 0.5)/(df + 0.5))`. The score is the sum of a text-field score and a title-field score | Mirrors Elasticsearch's `match` on `paragraph_text` plus `title` (`document_type = title_paragraph_text`). ES also quantises document lengths and uses a different analyzer, so scores differ slightly |
| Tokenizer | lower-cased `\w+`, no stemming, stopwords kept | Close to ES's standard analyzer |
| Query cleaning | wh-words (`who, what, when, where, why, which, how, does, is`) are removed from **every** BM25 query, the initial question included | Same as the official code, where `remove_wh_words` runs on every BM25 query |
| Dense | `sentence-transformers/all-MiniLM-L6-v2`, L2-normalised, FAISS `IndexFlatIP` (exact cosine) | Not used by the IRCoT reproduction. Available for the baseline RAG and for ablations |
| Hybrid | Reciprocal Rank Fusion (k = 60) or a weighted min-max fusion | Optional |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` over the top 50 | Optional |
| Index persistence | BM25 as CSR arrays (`.npz`) plus JSON metadata; dense as `.npy` plus JSON. Loading checks that the paragraph ids match the corpus | No pickles, so loading an index cannot run code |

## 2. Corpus and data

* `scripts/prepare_data.py` samples **100 tune** and **500 test** questions
  (the paper's sizes) from the HotpotQA dev set with a fixed seed. It excludes
  the 20 annotated demonstration questions. Those come from the training set,
  so none are dropped in practice, but the check is enforced anyway.
* **Corpus** = the dataset-provided context paragraphs (2 gold + 8 distractors
  per question) of the tune and test questions, plus 2,000 extra dev
  questions that are never evaluated. That gives about 25k paragraphs for
  HotpotQA. The paper uses the full 5.2M-paragraph Wikipedia corpus for
  HotpotQA, so retrieval here is **much easier** (see `limitations.md`).
* Paragraph ids are content hashes (`sha1(title + text)`), so the same
  paragraph has the same id whichever split or format it came from.
* Text is NFKC-normalised, control characters are removed and whitespace is
  collapsed. Sentences are joined the same way as in the official processing
  scripts (`"".join(sentences)`).

## 3. LLM layer

| Provider | Class | Notes |
|---|---|---|
| `hf_local` | `HFLocalLLM` | Seq2seq (Flan-T5) or causal model. Greedy decoding, `max_new_tokens = 200`, as in the official LLM server. Output is cut at the first newline (GPT-3 used `stop="\n"`) |
| `anthropic` | `AnthropicLLM` | Official SDK. Current Claude models always think, so `effort` (default `low`) replaces greedy decoding and runs are not bit-for-bit deterministic. The few-shot prefix is sent as a separate content block with `cache_control`. Server-side refusal fallbacks are on (`fallbacks: default`). A refusal raises `LLMError` |
| `gemini` | `GeminiLLM` | Gemini REST `generateContent` with the standard library (no SDK). Key from `GEMINI_API_KEY`, sent as a header. Temperature and thinking level default to the model's own settings (Google recommends temperature 1.0 for Gemini 3+), so runs are not deterministic. Thought parts are dropped from the text; thinking tokens are counted as output tokens. 429 and 5xx responses are retried with exponential backoff |
| `openai_compatible` | `OpenAICompatibleLLM` | For local servers such as Ollama or vLLM. Temperature 0 |
| `mock` | `ScriptedLLM` | Tests and the offline smoke run |

* **Chat-model adaptation (deviation).** The paper used completion models. For
  chat models, the official few-shot text is sent unchanged as the user
  message, with a short system instruction ("continue the answer of the last
  example ..."). Only the first sentence of the reply is kept, exactly as for
  completion models.
* **Caching.** Every generation is cached in SQLite, keyed by provider, model,
  prompt and decoding parameters (`.cache/llm/`). Re-running an experiment
  costs nothing and returns identical outputs. A cache hit still reports the
  latency measured when the generation was first produced, flagged with
  `from_cache`, so timing tables stay meaningful.
* **Errors.** Every provider error is converted to `LLMError` or
  `LLMTimeoutError`. A failed reasoning step stops the loop (`llm_error`) and
  the reader still answers from the pool. A failed reader call gives an empty
  answer. Both are recorded in `errors` and in the usage ledger.
* **Token counting** for fitting prompts into the context window uses the HF
  tokenizer for `hf_local` and about 4 characters per token for API providers.
  Reported token usage always comes from the provider's own counts.

## 4. Prompts

* The official prompt files are vendored unchanged
  (`src/ircot_ecars/resources/prompts/`, Apache-2.0, see `NOTICE`), and so
  are the three official 15-question demonstration sets
  (`prompt_sets.json`, copied from `run.py`).
* Demonstrations keep the official order (the qid order of the prompt set).
* Flan-T5 prompts get the official question prefixes ("Answer the following
  question by reasoning step-by-step." and "Answer the following question.").
  Codex-style prompts get none.
* If a prompt is too long, demonstrations are dropped **from the front** until
  it fits (official `fit_prompt_into_given_limit`, `remove_method="first"`).
  The number dropped is logged per step.

## 5. IRCoT loop

Implemented in `pipeline/ircot.py`, with the stopping rule in
`pipeline/stopping.py`:

1. Retrieval call 0 uses the question.
2. Reason: keep the first sentence of the generation. The sentence splitter is
   rule-based and abbreviation-aware, where the official code uses spaCy. They
   can differ on rare edge cases.
3. Exit if the sentence is empty, if it matches `.* answer is:? (.*)\.?`, or if
   `max_reasoning_steps` sentences exist. The paper sets this to 8; the
   official code default is 10.
4. Query = the last CoT sentence that does not start with
   so/thus/therefore/hence/that is and is not arithmetic, with wh-words removed.
5. Retrieve K = 6 and add to the pool: skip paragraphs over 600 words and
   near-duplicates (rapidfuzz ratio ≥ 90 on title and text), and cap the pool
   at 15.
6. The reader (direct for Flan-T5, CoT for API models) answers from the pool.
   The answer the CoT writes is stored as `cot_answer` but **not** used for
   scoring, as in the paper (§4.1, footnote 8).

**Fixed-budget control:** `ircot.max_retrieval_calls = n` stops after the
n-th retrieval call. n = 1 is OneR with K = `ircot.k`.

## 6. Known small differences from the official code

| Difference | Effect |
|---|---|
| Rule-based sentence splitter instead of spaCy | Rare differences on abbreviations |
| BM25 implementation | Scores differ in detail from Elasticsearch |
| Prompt token budget for API models estimated at 4 characters per token | The demonstrations dropped may differ |

## 7. Outputs

Each run writes `results/runs/<experiment>/<dataset>/<split>/<system>/` with:

* `predictions.jsonl`: one complete state per question. It holds queries,
  retrieval events (retrieved, added and skipped ids), CoT sentences, pool
  ids and titles, stop decision and reason, usage per purpose, latencies,
  errors and a trace. For ECARS it also holds requirements, evidence records
  with judge outputs, and coverage after every call.
* `metrics.json`: aggregate answer, retrieval and efficiency metrics.
* `per_question.csv`: one row per question.
* `config.yaml`: the exact configuration.

Runs resume: questions already in `predictions.jsonl` are skipped.
