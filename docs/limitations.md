# Limitations

This list is meant to be complete and plain. Read it before quoting any number
produced with this code.

## 1. Results

* **One run, one model, one dataset.** The full protocol was run once on
  HotpotQA with Flan-T5-large (0.8B) on a T4 GPU, using prompt set 1 only
  (`results_report.md`). The paper reports mean ± std over three prompt sets
  with Flan-T5-XXL and GPT-3, on four datasets. 2WikiMultihopQA and MuSiQue were
  not run.
* **Easier corpus.** The corpus is pooled from HotpotQA distractor paragraphs.
  One-shot retrieval already reaches 85.7% gold-paragraph recall on it, which
  leaves less room for IRCoT than full Wikipedia does. Do not compare absolute
  numbers with the paper.
* **ECARS showed no benefit.** It matched IRCoT's answers exactly and used more
  LLM calls than a fixed budget of two retrievals. This is a negative result
  for this setup, not a test of the full method (next point).
* **The decomposition never worked with Flan-T5-large** (500/500 parse
  failures; it writes `["id": 1, "question": ...]` without braces), so ECARS
  always had a single requirement: the whole question.
* **Little room for any stopping rule.** With Flan-T5-large, IRCoT stops after
  two retrievals on 491/500 test questions, so the fixed-budget curve is flat
  from budget 2 upward.
* **Judge compute is not counted.** ECARS token and time figures exclude the
  extractive-QA judge (RoBERTa-base).
* **Wall-clock latency in `summary.csv` is not meaningful** for these runs:
  they were resumed and reuse cached LLM responses. Use `avg_llm_latency_s`
  (first-measured LLM time) from `metrics.json` instead.
* The tune split has 100 questions, so the choice among ECARS settings rests on
  differences of a few answers.

## 2. Fidelity of the IRCoT reproduction

* **Corpus.** The paper retrieves from full Wikipedia for HotpotQA (5.2M
  paragraphs). We build a pooled corpus from the distractor contexts of the
  questions we use plus 2,000 extra dev questions (24,835 paragraphs by
  default). Every gold paragraph is in the corpus, and there are far fewer
  distractors, so retrieval is much easier. Absolute recall and F1 are **not**
  comparable with the paper. Only directions and gaps between systems are.
* **Retriever.** In-process Okapi BM25 instead of Elasticsearch. Same idea
  (text-field plus title-field score, Lucene IDF), but tokenisation and
  length normalisation differ, so rankings differ in places.
* **Models.** code-davinci-002 is no longer available. Flan-T5 is supported
  locally (the paper's other model family), and modern chat models via APIs.
  Chat models receive the completion-style prompt inside a chat message with a
  "continue" instruction; this is a deviation the paper did not need.
* **Sentence splitting.** Rule-based instead of spaCy. Most sentences split the
  same way; rare abbreviations may not.
* **Hyperparameter search.** The paper searches K ∈ {2,4,6,8} and M ∈ {1,2,3}
  over three demonstration sets. The scripts support this, but the defaults use
  K = 6, M = 2 and prompt set 1 to keep cost down.
* **Step cap.** The paper says 8 reasoning steps; the official code default is
  10. We use 8 and make it configurable.
* **Datasets.** HotpotQA is wired end to end. 2WikiMultihopQA and MuSiQue have
  loaders and vendored prompts but have not been run. IIRC is not supported.

## 3. ECARS

* **Not novel.** HALT (arXiv 2608.02009) already stops iterative retrieval when
  per-hop claims are verified. ECARS is a training-free, auditable variant of
  that idea on the original IRCoT loop. MAGNET (arXiv 2612.16618) could not be
  read during the literature check and may be closer still.
* **Requirement extraction can be wrong.** The decomposition is done by an LLM
  from five examples. A missing requirement makes ECARS stop too early; an
  extra or unanswerable one makes it run to the budget. When parsing fails, the
  whole question becomes the only requirement.
* **The judge is a model, not ground truth.** The LLM judge can call a
  paragraph supportive when it is not. The quote check (the quoted evidence
  must appear in the passage) catches some but not all of these. The
  extractive-QA judge only detects answerability, not entailment.
* **Small models cannot judge.** In the CPU check, Flan-T5-base produced no
  parseable decomposition (5/5 fell back to the whole question) and no
  parseable verdict (30/30 `UNPARSEABLE`, counted as no support). ECARS then
  stops on `no_progress` after `patience` (2) retrieval calls. Use an
  instruction-tuned model of about 7B parameters or more, or an API model, for
  the decomposer and judge.
* **The Anthropic and OpenAI-compatible clients have not been called live.**
  They are tested against fake SDK clients only. The Gemini client was called
  live (see `implementation_log.md` §4b).
* **Gemini runs are not deterministic** (Google recommends the default
  temperature of 1.0 for Gemini 3+ models, and they always think a little),
  and the free tier's daily request cap is far below what the protocol needs.
* **Extra cost.** Decomposition and judge calls are extra LLM calls. ECARS can
  use fewer *retrieval* calls and still cost more tokens than IRCoT.
* **Thresholds are not tuned.** The defaults (support 0.75, coverage 1.0,
  patience 2) are reasonable starting points, not tuned values.
* **Dependent requirements.** A requirement that depends on another (e.g. "the
  director of the film found in r1") is only checked after r1 has an answer. If
  r1's answer is wrong, r2 is checked against the wrong entity.

## 4. Engineering

* The local Hugging Face client is slow on CPU: about 13 s per OneR question and
  about 2 minutes per IRCoT question with Flan-T5-base on a 4-core machine.
  Flan-T5-large or XL needs a GPU.
* Latency numbers depend on hardware, caching and API load; compare them only
  within one run environment.
* Cost estimates use the prices in the config, which may be out of date.
* The LLM cache is keyed on the prompt and settings. A cached response keeps
  its original token counts and LLM latency, so reruns reproduce the efficiency
  numbers; the question's wall-clock latency still drops. Cache hits are counted
  in `usage.total.local_cache_hits` of each prediction record.
