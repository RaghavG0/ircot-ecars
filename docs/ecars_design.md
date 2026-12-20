# ECARS: Evidence-Coverage-Aware Retrieval Stopping

ECARS is the one extension this project adds to IRCoT. It changes **when the
IRCoT loop stops**. It does not change how IRCoT reasons, retrieves or answers.

## 1. Motivation

IRCoT stops when the chain of thought writes "answer is:" or after a fixed number
of steps (8 in the paper). Neither rule looks at the evidence:

* **Too late.** The loop can keep reasoning and retrieving after the pool
  already holds every fact the question needs. Each extra round costs one LLM
  call with a long prompt (up to 15 paragraphs plus 15 demonstrations).
* **Too early.** The CoT can write "So the answer is: X" from parametric memory
  while one hop has no supporting paragraph in the pool.

ECARS asks a different question after every retrieval call: *does the
accumulated evidence cover each piece of information the question needs?*

## 2. Is this new? (related work check, December 2026)

The core idea is **not novel**, and this project does not claim it is. The
closest prior work we found:

| Work | Stopping signal | Per-requirement tracking? | Training | Base loop |
|---|---|---|---|---|
| **HALT** (Roh & Han, 2026, [arXiv 2608.02009](https://arxiv.org/html/2608.02009)) | Stops when every expected hop claim is verified MATCH by a small verifier | **Yes**: hop claims from annotations or zero-shot generation | LoRA-trained Qwen2.5-3B verifier | Self-Ask |
| **Stop-RAG** (Park, Cho & Lee, 2025, [arXiv 2510.14337](https://arxiv.org/abs/2510.14337)) | Q-network value of STOP vs CONTINUE | No: state is question + documents | Offline-trained DeBERTa Q-network | Own iterative pipeline, CoRAG |
| **TASR** (Kieback et al., 2026, [arXiv 2606.13814](https://arxiv.org/html/2606.13814v3)) | Answer unchanged across rounds and calibrated logit margin > 0.25 | No | Per-round isotonic calibrator | Fixed ranked list, one paragraph per round |
| **Sufficient Context** (Joren et al., ICLR 2025, [arXiv 2411.06037](https://arxiv.org/abs/2411.06037)) | Autorater judges whether the context suffices (used for abstention, not loop stopping) | No | Prompted LLM autorater | Single-step RAG |
| FLARE, DRAGIN, SeaKR, Adaptive-RAG, Self-RAG | Token confidence, attention-based information need, self-aware uncertainty, query-complexity classifier, reflection tokens | No | Varies (Self-RAG and Adaptive-RAG are trained) | Various |

One more 2026 paper, *MAGNET: Accurate and Efficient Multi-Hop Question Answering
via Evidence-Conditioned State Tracking* (arXiv 2612.16618), looks related from
its title. We could not read it (the fetch service was rate-limited), so it is
not compared here. Check it before claiming anything about ECARS's position.

**What ECARS is, honestly stated:** a training-free, auditable re-implementation
of per-requirement evidence-coverage stopping (the idea HALT studies with a
trained verifier), applied to the **original IRCoT loop**, with:

* a zero-shot LLM judge that must quote the passage (or a local extractive-QA
  judge) instead of a trained verifier,
* an explicit no-progress rule and repeated-query handling,
* a fixed-iteration control experiment so that savings can be attributed to
  evidence-awareness rather than to "doing fewer rounds".

## 3. Architecture

```mermaid
flowchart LR
    Q[Question] --> RE[RequirementExtractor]
    RE --> T[EvidenceTracker]
    P[(IRCoT paragraph pool)] --> T
    T -->|EvidenceRecords| C[CoverageEstimator]
    C -->|CoverageReport| SC[StoppingController]
    SC -->|CONTINUE / STOP / BUDGET_EXHAUSTED| L[IRCoT loop]
    L --> P
```

All of it lives in `src/ircot_ecars/ecars/`. It plugs into the unchanged IRCoT
loop through the `StoppingPolicy` interface (`pipeline/stopping.py`), the same
interface the original stopping rule uses.

### 3.1 Requirement identification (`requirements.py`)

* **`LLMRequirementExtractor`** (default) sends the prompt in
  `resources/ecars_prompts/decompose.txt`: five worked examples, all taken
  from the official IRCoT *training* demonstrations, so no evaluation
  question is ever used. It returns a JSON list of single-fact sub-questions.
  A later sub-question may refer to an earlier answer as `#1`.
* Parsing is strict. The output needs a non-empty list, a question per item,
  and no references forward or to unknown items. Anything else falls back to
  **the whole question as one requirement**, and the error and raw output are
  stored.
* **`QuestionAsRequirement`** is the no-decomposition ablation.
* At most `ecars.max_requirements` (default 4) requirements are kept.

### 3.2 Evidence tracking (`evidence_tracker.py`)

One `EvidenceRecord` is stored per judgment, with these fields:

| Field | Meaning |
|---|---|
| `requirement_id`, `requirement_text` | which requirement, with `#n` already resolved |
| `doc_id`, `title`, `snippet` | the paragraph, and the judge's quote (or the paragraph's first 60 words) |
| `retrieval_call` | which retrieval call brought the paragraph into consideration |
| `relevance_score` | lexical overlap between requirement and paragraph, **used only to choose what to judge** |
| `support_score`, `label`, `answer` | the judge's verdict |
| `supported` | `support_score >= ecars.support_threshold` (default 0.75) |

For each open requirement, the tracker judges the `judge_top_n` (default 3)
most relevant paragraphs from the pool that it has not yet judged for that
requirement's current text. A requirement that depends on `#1` stays
**blocked** until requirement 1 has a supported answer. Once that answer
exists, the dependent requirement is resolved (for example, "When was
#1 born?" becomes "When was Steven Spielberg born?") and the whole pool is
judged for it.

### 3.3 Support judging (`support_judge.py`): similarity is not support

A paragraph about the right entity often does not state the needed fact. For
example, a passage about the film *Jaws* that never names its director is
lexically close to "Who directed Jaws?" but answers nothing. That is why
similarity is used only for ranking, and support is decided separately:

* **`LLMSupportJudge`** uses the prompt in `resources/ecars_prompts/judge.txt`.
  The model must return a verdict (SUPPORTED, PARTIAL or NOT_SUPPORTED), the
  answer, and an **exact quote**. If the quote cannot be found in the passage
  (fuzzy partial match ≥ 85), the verdict is downgraded one level, which guards
  against answers from parametric memory. Verdict scores are 1.0, 0.5 and 0.0.
  The raw output is stored with every record.
* **`ExtractiveQAJudge`** uses a SQuAD 2.0 model (`deepset/roberta-base-squad2`)
  run directly through `AutoModelForQuestionAnswering` (transformers 5 removed
  the question-answering pipeline). The support score is the probability of the
  best span (start × end probability); if the null span scores higher, the
  verdict is NOT_SUPPORTED. It is cheap and local, but it is an answerability
  signal, not entailment, and it is weaker on paraphrased facts.

### 3.4 Coverage estimation (`coverage_estimator.py`)

Each requirement's support is its best record's `support_score`. These are
aggregated as follows (`ecars.coverage.aggregation`):

* `fraction` (default): the share of requirements marked `supported`.
* `soft_mean`: the mean support score, so a PARTIAL verdict counts 0.5.
* `min`: the weakest requirement. Every hop must be covered.

### 3.5 Stopping controller (`stopping_controller.py`)

After every retrieval call, including the initial question retrieval, the
checks run in this order:

1. **STOP (`coverage_reached`)** when coverage ≥ τ (`ecars.coverage.threshold`,
   default 1.0) and at least `min_retrieval_calls` calls were made.
2. **BUDGET_EXHAUSTED** when the retrieval budget is spent. The budget is the
   same as IRCoT's: the initial call plus one per reasoning step, with at most
   `max_reasoning_steps` steps.
3. **STOP (`no_progress`)** after `patience` (default 2) consecutive rounds with
   no meaningful new evidence: no newly supported requirement, no partial
   support and no rise in coverage.
4. **CONTINUE** otherwise.

IRCoT's own exits still apply after each reasoning step (a sentence containing
"answer is:", an empty sentence, the step cap). The final answer's correctness
is never an input to any decision.

**Repeated queries.** If the query built from the CoT has already been run,
ECARS replaces it with the text of an open requirement that has not been
queried yet. If no such requirement exists, retrieval is skipped for that
round, which counts as no progress. The baseline IRCoT does not do this, which
keeps it faithful to the official code.

**Ablation: `override_cot_exit`** (off by default). When the CoT has answered
but coverage is below τ, ECARS keeps retrieving, using unsupported requirement
texts as queries, until coverage or the budget runs out. This targets the
"stopped too early" failure. It is an ablation, not part of the default
method.

## 4. Pseudocode (as implemented)

```text
requirements = extract(question)                      # 1 LLM call (or none for the ablation)
pool = retrieve(question, K)
decision = after_retrieval(pool)                      # judge -> coverage -> controller
while decision == CONTINUE and rounds < max_steps:
    s = reason(question, pool, cot)                   # IRCoT reason step
    if s is empty or "answer is:" in s or steps == max_steps: stop (IRCoT exit)
    q = query_from(cot)                               # IRCoT query rule
    if q was already issued: q = unused open requirement text or skip
    pool += retrieve(q, K)
    decision = after_retrieval(pool)
answer = reader(question, pool)                       # IRCoT reader, unchanged
```

## 5. Cost accounting

ECARS adds LLM calls: one for decomposition, and up to `judge_top_n` judge calls
per open requirement per round. These are recorded under the purposes
`decompose` and `judge` and **are included** in `llm_calls`, `input_tokens`,
`output_tokens`, latency and cost. ECARS only pays off if the reasoning calls it
saves outweigh what it adds. Judge prompts are short (one paragraph), while
IRCoT reasoning prompts carry up to 15 paragraphs and 15 demonstrations, so this
*can* happen, but it must be measured, not assumed. With
`judge: extractive_qa` there are no judge LLM calls at all.

## 6. Hyperparameters (all tunable, none established as optimal)

| Name | Default | Notes |
|---|---|---|
| `coverage.threshold` τ | 1.0 | sweep {0.5, 0.75, 1.0} on the tune split |
| `coverage.aggregation` | fraction | also soft_mean, min |
| `support_threshold` | 0.75 | 0.75 excludes PARTIAL (0.5) from counting as supported |
| `judge_top_n` | 3 | judge calls per open requirement per round |
| `controller.patience` | 2 | rounds without new evidence before STOP |
| `controller.min_retrieval_calls` | 1 | set 2 to force at least one reasoning-guided retrieval |
| `max_requirements` | 4 | MuSiQue has up to 4 hops |

## 7. Experimental protocol

See [`experiments.md`](experiments.md). In short: choose τ and the aggregation
on the **tune** split only, then run each system once on the **test** split.
Compare ECARS with the *fixed-budget IRCoT curve*. If ECARS sits on or below
that curve (same accuracy at the same average number of retrieval calls), its
savings come only from doing fewer rounds, not from evidence-awareness.
