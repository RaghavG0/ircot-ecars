# Paper analysis: IRCoT

**Paper.** Harsh Trivedi, Niranjan Balasubramanian, Tushar Khot, Ashish Sabharwal.
*Interleaving Retrieval with Chain-of-Thought Reasoning for Knowledge-Intensive
Multi-Step Questions.* ACL 2023 (Long Papers), pp. 10014–10037.
DOI [10.18653/v1/2023.acl-long.557](https://aclanthology.org/2023.acl-long.557/),
preprint [arXiv:2212.10509](https://arxiv.org/abs/2212.10509).
Official code: <https://github.com/StonyBrookNLP/ircot> (Apache-2.0).

> **Sources.** The method description was checked against both the paper PDF
> and the official code (file references are given). Numbers in Section 6 were
> copied from the paper text and Tables 3 and 4 (Appendix C and E) and
> re-checked against the PDF on 2026-12-20. None of these numbers are results of
> this repository.

---

## 1. Research problem and motivation

Multi-step ("multi-hop") open-domain questions need several facts that are
usually spread over different documents, for example:

> *In what country was Lost Gravity manufactured?*
> needs (1) *Lost Gravity was manufactured by Mack Rides*, then
> (2) *Mack Rides is a company from Germany*.

Large language models can solve such questions with chain-of-thought (CoT)
prompting when the facts are in their parameters, but they hallucinate when the
facts are missing, rare or out of date. Retrieval-augmented generation (RAG)
supplies text from an external corpus, but the standard pattern retrieves
**once**, using the question as the query.

## 2. Why one-step retrieval is not enough

* **The query does not mention later hops.** In the example above, the question
  says nothing about *Mack Rides* or *Germany*. The document needed for hop 2 can
  only be found once hop 1 has been answered.
* **Increasing *k* is a weak fix.** Retrieving more paragraphs with the same
  query adds distractors faster than it adds the missing hop, and the reader's
  context window is limited.
* **Reasoning without evidence hallucinates.** CoT without retrieval invents
  bridge entities; the paper's manual analysis reports more factual errors in
  CoTs for NoR and OneR than for IRCoT (Section 5, factual-error analysis).

The paper's key observation: *what to retrieve depends on what has already been
derived*, and *what can be derived depends on what has been retrieved*. So the
two should be interleaved.

## 3. Main idea of IRCoT

Use each newly generated CoT sentence as the next retrieval query, and feed the
growing set of retrieved paragraphs back into the next CoT step.

```
paragraphs = retrieve(question, K)                    # step 0: question as query
cot = []
loop:
    s = LLM(fewshot_demos, paragraphs, question, cot) -> first sentence only   # "reason"
    cot.append(s)
    if "answer is:" in s or len(cot) >= max_steps:  break                      # exit
    paragraphs += retrieve(s, K)   (dedupe, cap at 15 total)                    # "retrieve"
answer = Reader(fewshot_demos, paragraphs, question)                           # separate QA step
```

### 3.1 Exact interleaving process (as implemented in the official code)

The official IRCoT run is a small state machine defined in
`base_configs/ircot_qa_*.jsonnet`:

| State | Participant (`commaqa/inference/ircot.py`) | What it does |
|---|---|---|
| `step_by_step_bm25_retriever` | `RetrieveAndResetParagraphsParticipant` | BM25 query = question (first call) or last non-reasoning CoT sentence; adds up to `K` new paragraphs |
| `step_by_step_cot_reasoning_gen` | `StepByStepCOTGenParticipant` | Generates the continuation of the CoT and keeps only its first sentence |
| `step_by_step_exit_controller` | `StepByStepExitControllerParticipant` | Exits if the last sentence matches `.* answer is:? (.*)\.?`, the last sentence is empty, or the number of sentences reached `max_num_sentences` |
| `generate_main_question` → `answer_main_question` | `CopyQuestionParticipant`, `LLMQAParticipant` | Runs the reader over the collected paragraphs |
| `extract_answer` | `AnswerExtractor` | For a CoT reader, extracts the text after "answer is" |

### 3.2 How each reasoning step is generated

* Prompt = few-shot demonstrations + test example. Each demonstration is a
  set of paragraphs ("`Wikipedia Title: <title>\n<text>`"), then
  `Q: <question>` and `A: <full CoT ending in "So the answer is: X.">`.
  Demonstrations contain the gold paragraphs plus *M* sampled distractor
  paragraphs (*M* ∈ {1, 2, 3}, a tuned hyperparameter).
* Test example = all paragraphs collected so far, then `Q: <question>` and
  `A: <CoT sentences generated so far>` (the model continues the answer).
* Flan-T5 prompts prefix the question with
  `"Answer the following question by reasoning step-by-step.\n"`.
* Decoding is greedy (GPT-3 `temperature=0`, stop at `"\n"`, `max_tokens=300`;
  Flan-T5 `do_sample=False`, up to 200 new tokens). Only the **first sentence**
  of the generation is kept (spaCy sentence splitter).
* Paragraphs are truncated to 350 words in the prompt
  (`max_para_num_words=350`). If the prompt is too long for the model,
  demonstrations are dropped from the front at generation time
  (`fit_prompt_into_given_limit`, `remove_method="first"`), and only if that is
  not enough are leading lines of the test example cut. The prompt-reading step
  has its own `removal_method="last_first"` option, but the released configs
  disable it (`model_length_limit: 1000000`, "don't drop in reading phase").

### 3.3 How the reasoning step becomes a retrieval query

`RetrieveAndResetParagraphsParticipant.query` (`query_source =
"question_or_last_generated_sentence"`):

1. Drop CoT sentences that are "reasoning, not facts": those starting with
   *thus, so, that is, therefore, hence* or matching an arithmetic pattern
   `a + b = c` (`is_reasoning_sentence`).
2. Query = the last remaining sentence, or the question if none remain.
3. Remove wh-words and auxiliaries (`who, what, when, where, why, which, how,
   does, is`).
4. BM25 query against Elasticsearch, matching both `paragraph_text` and
   `title` (`document_type = "title_paragraph_text"`).

### 3.4 How retrieved evidence is incorporated

* New paragraphs are appended to the running set (`cumulate_titles = true`).
* A paragraph is skipped if it is a near-duplicate of one already collected
  (rapidfuzz ratio ≥ 90 on both title and text), if it is longer than 600 words,
  or if the set already holds `global_max_num_paras = 15` paragraphs.
* The whole collected set is shown to the next reasoning step, in collection
  order.

### 3.5 How the final answer is generated

IRCoT as a *retriever* returns the collected paragraphs. **IRCoT QA** then runs a
separate reader prompt over those paragraphs:

* **Direct** reader: `A: <answer>`. Used for Flan-T5.
* **CoT** reader: `A: <reasoning> So the answer is: X.` then regex extraction.
  Used for GPT-3 (code-davinci-002).

The answer embedded in the IRCoT CoT itself is *not* used as the final answer in
the `ircot_qa_*` configs; the reader's output is.

## 4. Datasets

| Dataset | Corpus (as described in the paper and repo README) | Corpus size (repo README) |
|---|---|---|
| HotpotQA | Wikipedia abstracts released with HotpotQA | 5,233,329 |
| 2WikiMultihopQA | Pool of all supporting + non-supporting paragraphs over train/dev/test | 430,225 |
| MuSiQue (answerable) | Same pooling as 2WikiMultihopQA | 139,416 |
| IIRC | Paragraphs of Wikipedia pages linked from the main passage; main passage always given ("pinned") | 1,882,415 |

* **Licences (paper, Ethical Considerations):** HotpotQA CC BY-SA 4.0,
  2WikiMultihopQA Apache-2.0, MuSiQue and IIRC CC BY 4.0, Flan-T5 Apache-2.0.
* **Evaluation questions:** 100 dev questions for hyperparameter tuning and 500
  other dev questions as the test set, per dataset (released as
  `processed_data/<dataset>/{dev,test}_subsampled.jsonl`).
* **Demonstrations:** CoTs hand-written for 20 training questions per dataset.
  Three demonstration sets of 15 questions each (`run.py`,
  `dataset_to_prompt_set_to_qids`); results are mean ± std over the three sets.

## 5. Baselines and metrics

| System | Retrieval | Reader |
|---|---|---|
| **NoR QA** | none | few-shot QA from parametric knowledge |
| **OneR / OneR QA** | BM25, question as the query, `K ∈ {5,7,9,11,13,15}` | same reader as IRCoT |
| **IRCoT / IRCoT QA** | interleaved, `K ∈ {2,4,6,8}` per step, ≤ 15 paragraphs | direct (Flan-T5) or CoT (GPT-3) |

* **Hyperparameter selection:** `K` and `M` are chosen on the 100 tuning
  questions, by recall for retrieval and by answer F1 for QA (`run.py`,
  `instantiation_schemes`).
* **Retrieval metric:** recall of gold supporting paragraphs (by title) in the
  retrieved set, with at most 15 paragraphs ("fixed-budget optimal recall"). The
  retrieved set is treated as unranked, so the paper does not report MRR/nDCG.
* **QA metrics:** answer F1 (main) and EM, SQuAD-style normalisation
  (`metrics/squad_answer_em_f1.py`).
* **Models:** GPT-3 code-davinci-002 (175B, 8K context) and Flan-T5
  base/large/XL/XXL (0.2B–11B, context capped at 6K tokens).

## 6. Main experimental findings (from the paper)

All numbers below are the paper's, not ours.

**Retrieval (Section 5, Fig. 3).** Recall of gold paragraphs with at most 15
paragraphs. IRCoT improves over OneR, in points:

| LM | HotpotQA | 2WikiMQA | MuSiQue | IIRC |
|---|---|---|---|---|
| Flan-T5-XXL | +7.9 | +14.3 | +3.5 | +10.2 |
| GPT-3 | +11.3 | +22.6 | +12.5 | +21.2 |

**QA (Section 5, Fig. 4).** IRCoT QA improves answer F1 over OneR QA by
9.4 / 15.3 / 5.0 / 2.5 points (Flan-T5-XXL; HotpotQA / 2Wiki / MuSiQue / IIRC) and
by 7.1 / 13.2 / 7.1 (GPT-3; HotpotQA / 2Wiki / MuSiQue). For GPT-3 on IIRC there is
no QA gain despite a 21-point recall gain; the authors attribute this to GPT-3
already knowing much of the relevant content.

**Answer F1 by reader type (Table 4, Appendix E; mean ± std over 3 demo sets).**

| System | Reader | Flan-T5-XXL HotpotQA | 2Wiki | MuSiQue | IIRC | GPT-3 HotpotQA | 2Wiki | MuSiQue | IIRC |
|---|---|---|---|---|---|---|---|---|---|
| NoR ("ZeroR") QA | Direct | 25.3±0.3 | 32.7±0.3 | 13.7±0.3 | 28.9±0.3 | 41.0±1.1 | 38.5±1.1 | 19.0±1.2 | 40.9±0.7 |
| NoR QA | CoT | 22.9±0.1 | 31.7±1.5 | 10.3±0.5 | 24.4±0.1 | 47.5±0.4 | 41.2±1.0 | 25.2±1.2 | 52.1±0.1 |
| OneR QA | Direct | 49.7±0.5 | 51.2±0.3 | 25.8±0.6 | 40.0±1.3 | 50.7±0.1 | 46.4±2.9 | 20.4±0.3 | 40.1±0.9 |
| OneR QA | CoT | 43.1±0.7 | 47.8±0.9 | 17.6±0.2 | 34.5±1.5 | 53.6±0.7 | 54.8±2.1 | 29.4±0.8 | 49.8±2.3 |
| IRCoT QA | Direct | 59.1±0.9 | 66.5±1.4 | 30.8±0.2 | 42.5±2.1 | 60.6±1.0 | 63.5±2.7 | 36.0±0.5 | 47.9±2.3 |
| IRCoT QA | CoT | 52.0±0.6 | 55.1±1.0 | 24.9±1.0 | 36.5±1.3 | 60.7±1.1 | 68.0±1.5 | 36.5±1.2 | 49.9±1.1 |

**Comparison with other systems (Tables 1 and 3, EM | F1, GPT-3).** IRCoT QA:
HotpotQA 49.3 | 60.7, 2WikiMQA 57.7 | 68.0, MuSiQue 26.5 | 36.5. In the extended
Table 3, DSP (51.4 | 62.9 on HotpotQA) and DecomP 2023 (F1 70.8 on 2Wiki) are
higher; the authors stress that none of these comparisons are head-to-head.

**Factual errors (Fig. 7).** Manual annotation of 40 GPT-3 CoTs per dataset:
NoR > OneR > IRCoT in the number of CoTs with at least one factual error; IRCoT
reduces factual errors over OneR by 50% on HotpotQA and 40% on 2WikiMQA.

**Model size (Figs. 8, 9).** IRCoT retrieval beats OneR at every Flan-T5 size
from base (0.2B) upward. IRCoT QA beats OneR QA at every size except the
smallest; IRCoT QA with Flan-T5-XL (3B) beats OneR QA and NoR QA with GPT-3
(175B) on all three datasets shown.

**Out-of-distribution (Figs. 5, 6).** With demonstrations from one dataset and
evaluation on another, IRCoT retrieval and IRCoT QA still beat OneR and NoR
(figures only).

## 7. Limitations of the original work

As stated by the authors and as we read the method:

1. **Needs a CoT-capable model.** Reliable few-shot CoT is mostly seen in large
   models; IRCoT's benefit for small models depends on Flan-style instruction
   tuning.
2. **Long inputs.** All collected paragraphs plus 15 demonstrations go into
   every prompt (up to 6–8K tokens).
3. **Cost.** One LLM call per CoT sentence plus one reader call per question.
   The authors name "dynamically deciding when to retrieve" as future work.
4. **Reproducibility.** code-davinci-002 is deprecated; only the Flan-T5 results
   remain directly reproducible.
5. **Stopping is purely syntactic.** IRCoT stops when the model writes
   "answer is:" or after a step cap. It does not check whether the collected
   paragraphs actually support the hops of the question. This is the gap ECARS
   studies (see [`ecars_design.md`](ecars_design.md)).
6. **Unranked retrieval output** makes the retrieval metric budget-based
   recall only.

## 8. Implementation details worth knowing (from the official code)

| Detail | Value | Where |
|---|---|---|
| Paragraphs per retrieval call `K` | tuned in {2,4,6,8}; `6` in the released `ircot_qa_*` configs | `run.py`, `base_configs/` |
| Max collected paragraphs | 15 | `global_max_num_paras` |
| Max CoT sentences | paper: 8 (footnote 4); code default: 10 (`max_num_sentences`, not overridden in configs) | paper §3.1, `StepByStepExitControllerParticipant` |
| Exit regex | `.* answer is:? (.*)\.?` | configs |
| Query cleaning | drop reasoning sentences, remove wh-words | `remove_reasoning_sentences`, `remove_wh_words` |
| Dedup | exact or rapidfuzz ratio ≥ 90 on title and text | `is_para_closely_matching` |
| Long paragraphs | skip if > 600 words; truncate to 350 words in prompts | `ircot.py` |
| Decoding | greedy; GPT-3 stop `"\n"` | `gpt3generator.py`, `llm_server/serve.py` |
| Demo selection | 3 fixed sets of 15 annotated question ids | `run.py` |
| BM25 | Elasticsearch 7.10, `match` on `paragraph_text` + `title` | `retriever_server/` |
| Reader for Flan-T5 | direct | `ircot_qa_flan_t5_*` configs |
| Reader for GPT-3 | CoT + regex extraction | `ircot_qa_codex_*` configs |

**A discrepancy between paper and code:** the paper sets the maximum number of
reasoning steps to 8 (Section 3.1, footnote 4). The released configs do not set
`max_num_sentences`, so the code's default of 10 applies. Our configs expose this
as `ircot.max_reasoning_steps` and default to the paper's value (8).

**A second small difference:** the paper says the retrieve step uses "the last
generated CoT sentence" as the query. The code additionally skips sentences that
look like pure reasoning ("So ...", "Thus ...", arithmetic) and removes wh-words.
We follow the code and make both rules switchable.

**Answer extraction for CoT readers (Section 3.2):** if the CoT does not contain
"answer is:", the full generation is returned as the answer.

## 9. Differences between the paper and our implementation

| Aspect | Paper / official code | This repository | Why |
|---|---|---|---|
| Retriever | Elasticsearch BM25 over full corpora (up to 5.2M paragraphs) | In-process BM25 (Okapi, our implementation) over a pooled corpus built from a question subset | No Elasticsearch server; the full HotpotQA corpus is too large for a laptop/Colab run |
| Corpus | Full Wikipedia (HotpotQA) / pooled (2Wiki, MuSiQue) | Pooled from the distractor contexts of the sampled questions (plus extra pooled questions) | Keeps indexing to minutes; makes retrieval easier than in the paper. Documented as a fidelity limitation |
| LLM | code-davinci-002 / Flan-T5 | Pluggable: local Hugging Face model (Flan-T5 by default) or API (Anthropic, OpenAI-compatible) | code-davinci-002 is gone; chat models replace completion models |
| Chat models | n/a | The completion prompt is sent inside a chat message with a "continue the answer" instruction | Chat APIs have no raw completion endpoint; documented deviation |
| Sentence splitting | spaCy `en_core_web_sm` | Rule-based splitter (abbreviation-aware); spaCy optional | Avoids a model download; behaviour differs on rare edge cases |
| Prompts | Released prompt files | Same files, vendored with attribution (Apache-2.0) | Fidelity |
| Hyperparameter search | full grid over K, M on 100 dev questions, 3 prompt sets | Same grid supported by scripts; default runs use one prompt set and small subsets | Cost |
| Extras | — | Dense/hybrid retrieval and reranking are available for the *baseline RAG* comparisons only; the IRCoT reproduction uses BM25 by default | Fidelity of the reproduction |
| Extension | — | ECARS stopping policy (our extension; see `ecars_design.md`) | Project goal |
