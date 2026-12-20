# Architecture comparison

Four things are easy to blur together. This document keeps them apart:

1. **Paper** – the IRCoT method as described in the ACL 2023 paper.
2. **Official repo** – how StonyBrookNLP/ircot actually implements it.
3. **Our reproduction** – `ircot_ecars.pipeline.ircot` in this repository.
4. **Our extension** – ECARS, `ircot_ecars.ecars`, which only changes *when the
   loop stops* (and, as an ablation, what is retrieved after the CoT ends).

## 1. Component-by-component

| Component | Paper | Official repo | Our reproduction | ECARS (extension) |
|---|---|---|---|---|
| Initial retrieval | Question as query, K paragraphs | `retrieve_and_reset_paragraphs`, `query_source=question_or_last_generated_sentence` | `run_retrieval` with the question, wh-words removed (as the official code does) | Same |
| Reason step | LM generates next CoT sentence given question, paragraphs, CoT so far | `StepByStepCOTGenParticipant`; keeps first spaCy sentence | `ReasoningStepGenerator`; keeps first sentence (rule-based splitter) | Same |
| Query from reasoning | Last CoT sentence | Last *non-reasoning* sentence, wh-words removed | `QueryGenerator` (same two rules) | Same; optionally skips a query already issued |
| Retriever | BM25 | Elasticsearch BM25 on title + text | `BM25Retriever` (Okapi BM25; sum of a text-field and a title-field score) | Same retriever as baseline |
| Evidence accumulation | Add K new paragraphs, cap 15 | Dedup (fuzzy ≥ 90), skip > 600 words, cap 15 | `EvidencePool` (same rules) | Same pool, plus a per-requirement `EvidenceTracker` |
| Stopping | "answer is" in CoT, or max steps | Exit controller regex / empty sentence / `max_num_sentences` | `CoTExitPolicy` (same three rules) | `ECARSPolicy`: coverage ≥ τ → STOP; no new evidence for *p* rounds → STOP; budget → BUDGET_EXHAUSTED; otherwise CONTINUE |
| Requirements | — | — | — | `RequirementExtractor`: LLM decomposition into sub-questions (audited), heuristic fallback |
| Support signal | — | — | — | `SupportJudge`: LLM judge (JSON verdict, stored) or extractive-QA answerability model |
| Final answer | Separate reader (direct or CoT) over collected paragraphs | `llmqa` participant + `answer_extractor` | `AnswerGenerator` (direct or CoT) | Same reader |
| Few-shot prompts | 15 demos with gold + M distractors | `prompts/<dataset>/*.txt`, 3 qid sets | Vendored prompt files, same qid sets | Same prompts for reasoning/reader; one extra prompt each for decomposition and support judging |
| LLM | code-davinci-002, Flan-T5 | OpenAI Completions, local Flan-T5 server | `LLMClient` protocol: Hugging Face local, Anthropic, Gemini, OpenAI-compatible, scripted mock | Same client |

## 2. Control flow

### Paper / official repo / our reproduction

```mermaid
flowchart TD
    Q[Question] --> R0[BM25: question as query]
    R0 --> P[(Paragraph pool ≤ 15)]
    P --> S[Reason: next CoT sentence]
    S --> X{answer is: ? / empty / max steps}
    X -- no --> QG[Query = last factual sentence, wh-words removed]
    QG --> R[BM25 retrieve K]
    R --> P
    X -- yes --> A[Reader over pool → answer]
```

### ECARS (our extension)

```mermaid
flowchart TD
    Q[Question] --> D[Identify requirements]
    Q --> R0[BM25: question as query]
    R0 --> P[(Paragraph pool)]
    P --> T[Evidence tracker: judge support per requirement]
    T --> C[Coverage estimator]
    C --> SC{Stopping controller}
    SC -- STOP: coverage ≥ τ or no new evidence --> A[Reader → answer]
    SC -- BUDGET_EXHAUSTED --> A
    SC -- CONTINUE --> S[Reason: next CoT sentence]
    S --> X{CoT says answer is: ?}
    X -- no --> QG[Query from sentence] --> R[Retrieve K] --> P
    X -- "yes (default: stop like IRCoT)" --> A
    X -- "yes, ablation: override_cot_exit" --> UQ[Query = text of an unsupported requirement] --> R
```

## 3. What is identical across the three compared systems

The experiments in `docs/experiments.md` compare one-shot RAG, IRCoT and
IRCoT + ECARS. To make the comparison about stopping rather than about anything
else, all three share:

* the same question subset and pooled corpus,
* the same retriever object and index,
* the same LLM client and decoding settings,
* the same reader prompt and answer extraction,
* the same evaluation code.

ECARS adds requirement extraction and support judging. Their LLM calls and
tokens are **counted in ECARS's cost**, never hidden.

## 4. Fidelity summary

| Aspect | Fidelity | Note |
|---|---|---|
| Interleaving algorithm | Faithful | Same reason → exit → query → retrieve order, same query rules, dedup, caps |
| Prompts | Faithful | Official prompt files and demo id sets |
| Stopping rule | Faithful | Same regex and empty-sentence rule; step cap configurable |
| Retriever | Approximate | Okapi BM25 in Python, not Elasticsearch; scores differ in detail |
| Corpus | Reduced | Pooled from sampled questions, not full Wikipedia |
| LLM | Substituted | code-davinci-002 unavailable; Flan-T5 reproducible locally |
| Sentence splitting | Approximate | Rule-based instead of spaCy |
| Result numbers | Not comparable to the paper | Different corpus scale, models and sample sizes |
