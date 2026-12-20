# Interview preparation

Questions an interviewer is likely to ask about this project, with answers that
match what the repository actually contains. Quote only the numbers in
`results_report.md`, always with the corpus caveat. The short answer to "what
were your results?" is in section 8.

## 1. The paper

**1. What problem does IRCoT solve?**
Multi-step questions need facts you cannot know to look for until you have
found earlier facts. One retrieval call with the question misses those later
hops. IRCoT interleaves chain-of-thought reasoning with retrieval, so each new
reasoning sentence becomes the next search query.

**2. Why is one-step retrieval not enough for multi-hop QA?**
The question often names only the first entity. In "Where was the director of
film X born?", the director's name is not in the question, so a query built
from the question cannot reliably retrieve the director's biography.

**3. Walk me through the IRCoT loop.**
Retrieve K paragraphs with the question. Then repeat: generate the next CoT
sentence from the question, the paragraphs and the CoT so far; keep only its
first sentence; if it contains "answer is", stop; otherwise use it as a BM25
query, add K new paragraphs to the pool (cap 15). A separate reader then
answers from the pooled paragraphs.

**4. Why keep only the first generated sentence?**
So retrieval can react to each new fact. If the model wrote the whole chain at
once, later sentences would be generated without the evidence the earlier
sentences should have retrieved.

**5. Which models and datasets did the paper use?**
GPT-3 (code-davinci-002) and Flan-T5 (base to XXL) on HotpotQA, 2WikiMultihopQA,
MuSiQue and IIRC, with BM25 via Elasticsearch.

**6. What were the paper's main findings?**
IRCoT improved retrieval recall over one-step retrieval by up to 22.6 points
(GPT-3 on 2WikiMultihopQA) and QA F1 by up to 15.3 points (Flan-T5-XXL on
2WikiMultihopQA). Factual errors in the CoT fell by 50% on HotpotQA and 40% on
2Wiki. With IRCoT, Flan-T5-XL beat GPT-3 with one-step retrieval. These are the
paper's numbers, transcribed in `paper_analysis.md`, not ours.

**7. What are the paper's limitations?**
Cost (one LLM call per step, long prompts), a fixed exit rule that does not look
at evidence, dependence on a model that can produce good CoT, BM25 only, and
results on a pooled or Wikipedia corpus with gold paragraphs available.

## 2. The reproduction

**8. How faithful is your reproduction?**
The loop, query rules, pool rules, prompts, demonstration sets, prompt fitting,
reader and metric follow the official code; `architecture_comparison.md`
compares the three line by line. The deviations are listed in
`paper_analysis.md` §9: in-process BM25 instead of Elasticsearch, a pooled
corpus, modern models, and a rule-based sentence splitter.

**9. Did you find anything where the paper and the code disagree?**
Yes. The paper says the step cap is 8; the code default is 10. The paper says
the query is the last CoT sentence; the code uses the last non-reasoning
sentence ("So …", "Thus …", arithmetic are skipped) and strips wh-words from
every query, including the first. I followed the code and documented both.

**10. Why implement BM25 yourself instead of using Elasticsearch?**
To avoid a server dependency, so the project runs in a notebook or on a laptop.
It scores title and text fields separately and adds them, like the official
query, with Lucene's IDF. It is close to Elasticsearch, not identical.

**11. How did you build the corpus, and what does that change?**
From the distractor contexts of the sampled questions plus 2,000 more dev
questions. Every gold paragraph is present and there are fewer distractors than
in full Wikipedia, so retrieval is easier and absolute numbers are not comparable
with the paper. Directions and gaps between systems are comparable.

**12. How do you avoid leakage between tuning and testing?**
Tune (100) and test (500) are disjoint, seeded splits that exclude every
demonstration question; a unit test checks this. Settings are chosen on tune,
and test is run once. The gold answer is never used inside the loop.

**13. How do you deal with code-davinci-002 being gone?**
The LLM layer is pluggable. Flan-T5 runs locally, which is the paper's second
model family. Chat models get the same completion prompt inside a chat message
with a "continue" instruction, which is a documented deviation.

**14. How do you fit 15 demonstrations into the context window?**
Like the official code: drop demonstrations from the front until the prompt
fits, and if it still does not fit, drop leading lines of the test example.
Paragraphs are cut to 350 words.

**15. How do you de-duplicate retrieved paragraphs?**
Fuzzy matching on title and text (rapidfuzz ratio ≥ 90), skipping paragraphs over
600 words, with the pool capped at 15, as in the official code.

## 3. The extension (ECARS)

**16. What is ECARS in one sentence?**
A stopping policy for IRCoT that stops retrieving when the evidence pool
supports every piece of information the question needs, instead of when the
CoT writes "answer is".

**17. Why change the stopping rule?**
The CoT exit can be too late (more rounds after the evidence is already there)
or too early (the model answers from memory while a hop has no evidence). Both
waste money or produce unsupported answers.

**18. Is ECARS novel?**
No. HALT (2026) stops when per-hop claims are verified by a trained verifier.
Stop-RAG, TASR and Sufficient Context are related. ECARS is a training-free,
auditable version of the idea on the original IRCoT loop, evaluated against a
fixed-budget control. One related paper (MAGNET) could not be read and should
be checked.

**19. How are requirements identified?**
An LLM decomposes the question into at most four sub-questions from five
examples, with explicit dependencies ("the director of #1"). The output is
parsed strictly; on failure, the question itself is the single requirement. The
raw output is kept for auditing.

**20. How do you decide that a paragraph supports a requirement?**
A judge, not similarity. The LLM judge returns a JSON verdict (supported,
partial, not supported), the answer and a quote. If the quote is not in the
paragraph, the verdict is downgraded. An extractive-QA judge (SQuAD 2.0 model
with "no answer") is the cheaper alternative.

**21. Why not use retrieval scores as support?**
A paragraph can be about the right entity and still not contain the needed
fact. BM25 or cosine similarity measures topical overlap, not entailment.
Lexical relevance is used only to choose which paragraphs to judge first.

**22. How is coverage computed?**
Per requirement, the best support score so far. Coverage aggregates these:
fraction of requirements supported (default), mean support score, or the
minimum.

**23. What decisions can the controller make?**
In order: STOP if coverage reaches the threshold; BUDGET_EXHAUSTED if the
retrieval budget is used up; STOP if no new supporting evidence appeared for
`patience` rounds; otherwise CONTINUE. A minimum number of retrieval calls can
be enforced.

**24. What happens with dependent requirements?**
A requirement that refers to another one is checked only once the first has an
answer, and its text is filled in with that answer. Answers that unblock new
requirements trigger another judging pass in the same round.

**25. What does ECARS do about repeated queries?**
If the next query was already issued, it substitutes the text of an open
requirement that has not been used as a query, or skips retrieval for that
round. Small models repeat the same CoT sentence (we saw this with
Flan-T5-base), which wastes retrieval calls under plain IRCoT.

**26. What is `override_cot_exit`?**
An ablation. By default ECARS still stops when the CoT says "answer is", so it
can only stop earlier than IRCoT. With the override, if coverage is low when the
CoT answers, ECARS keeps retrieving with the open requirements as queries.

**27. Does ECARS ever look at the gold answer?**
No. Stopping uses only the question, requirements, retrieved paragraphs and
judge verdicts. The gold answer is used only by the evaluator after the run.

**28. Isn't ECARS more expensive because of the judge calls?**
It can be. Judge and decomposition calls are counted in its LLM calls and
tokens. It is a win only if the saved reasoning rounds cost more than the
judging, or if accuracy improves at the same budget. The experiments measure
both.

## 4. Evaluation

**29. How will you show ECARS helps?**
Compare it with IRCoT stopped after 1, 2, …, 8 retrieval calls. That curve shows
what you get for each retrieval budget without any smart stopping. ECARS helps
only if its (calls, recall) or (calls, F1) point lies above that curve.

**30. Which metrics do you report?**
EM and F1 for answers; set recall of gold titles over the pool (the paper's
metric), plus Recall@k, Precision@k, MRR and nDCG@k; and efficiency: retrieval
calls, LLM calls by purpose, tokens, latency, cost and stop reasons.

**31. Why report stop reasons?**
They show whether a policy stops because the evidence is complete, because it
stalls, or because it runs out of budget. Two systems with the same F1 can stop
for very different reasons.

**32. How do you handle variance?**
The paper averages three demonstration sets. The scripts support all three; I
would report mean ± std over them, and keep the test split untouched until the
settings are fixed.

## 5. Engineering

**33. How is the code organised?**
Retrieval, reasoning, pipeline, ecars, evaluation, datasets and utils packages.
IRCoT and ECARS share one loop and differ only in the stopping policy object.

**34. Why share one loop between IRCoT and ECARS?**
So any difference in results comes from the stopping rule, not from a second
implementation with subtle differences.

**35. What is in the pipeline state?**
Question, current step, previous steps, retrieved documents, evidence pool,
iteration, queries, final answer, token usage per purpose, latencies, the stop
decision and reason, errors and a trace. Each question's state is written as one
JSON line.

**36. How do you test LLM-dependent code without paying for an API?**
A scripted mock LLM returns canned outputs per purpose, and tests run on a small
synthetic corpus of fictional entities. The full suite, including an end-to-end
smoke run of all systems, runs on CPU with no downloads.

**37. What edge cases do the tests cover?**
Empty retrieval, malformed LLM output, LLM timeouts, duplicate documents,
missing evidence, no new evidence, repeated queries, the max-iteration cap and
invalid configuration, plus the retrieval and metric functions.

**38. How do you make runs reproducible and cheap to repeat?**
Greedy decoding, seeded splits, a config snapshot per run, resumable prediction
files and a SQLite cache keyed on model, settings and prompt.

**39. How do you control API cost?**
Prompt caching of the demonstration prefix on the Anthropic API, the local
response cache, `--limit` for partial runs, and cost estimates in the
metrics.

**40. How do you keep secrets out of the repository?**
Keys are read from environment variables named in the config; `.env` is
git-ignored and `.env.example` has empty values. Data, indexes and run outputs
are git-ignored as well.

## 6. Design trade-offs

**41. Why an LLM judge rather than an NLI model?**
NLI models are trained on single sentences and short hypotheses; requirements
here are questions, and the judge must also extract the answer so that dependent
requirements can be filled in. An LLM judge does both. The cost is more tokens,
which is why the extractive-QA judge exists as a cheaper option.

**42. Why not train a stopping classifier like Stop-RAG?**
Training needs labelled trajectories and makes the method dataset-specific. The
goal here is a training-free rule whose every decision can be audited.

**43. What would you do next?**
Re-run ECARS with a decomposer and judge that follow the JSON format (an
instruction-tuned 7B+ model or an API model); run all three prompt sets for
mean ± std; try a cheaper judge; run 2WikiMultihopQA and MuSiQue; read MAGNET and compare; and measure how
often requirement extraction is wrong on a labelled sample.

## 7. Hard questions

**44. What if the requirement extraction is wrong?**
A missing requirement makes ECARS stop too early; an unanswerable one makes it
run to the budget. The no-progress rule limits the second case. The decomposer's
raw outputs are saved so the error rate can be measured.

**45. Couldn't the judge hallucinate support?**
Yes. The quote check catches quotes not in the passage, but not a quote that is
present and does not answer the requirement. Judge outputs are stored for
auditing for this reason.

**46. Why should anyone trust a reproduction on an easier corpus?**
They should trust the relative comparison, not absolute numbers. All systems
use the same corpus, retriever and model, so the corpus affects them equally.
The limitation is stated wherever results appear.

## 8. "What were your results?"

One run on HotpotQA with Flan-T5-large on a T4 GPU, 500 test questions, settings
chosen on 100 tune questions (`results_report.md`):

* **IRCoT reproduced in direction.** IRCoT beat one-shot retrieval by 6.2 F1
  points (95% paired-bootstrap CI 3.3 to 9.3) and 3 points of gold-paragraph
  recall. The gain was on bridge questions (52.4 to 59.8 F1); comparison
  questions barely moved. The paper reports a 9.4-point F1 gain with
  Flan-T5-XXL. My absolute numbers are not comparable with the paper's because
  my corpus is pooled from HotpotQA's distractor paragraphs, which is much
  easier than full Wikipedia.
* **ECARS did not help.** The tune-selected setting gave exactly IRCoT's answers
  on all 500 questions. Settings that stopped earlier lost F1 on tune (up to 6.6
  points). It also cost more LLM calls than a fixed budget of two retrievals,
  which matched IRCoT exactly with a third fewer calls.
* **Why, and what I learned.** With Flan-T5-large, IRCoT almost always stops
  after two retrievals, so there was little to save. And the 0.8B model never
  produced a parseable decomposition, so ECARS ran with one requirement, the
  whole question. The fixed-budget baseline was the most useful control: it
  showed that a trivial rule matched the full loop here. A fair test of ECARS
  needs a model that can decompose and judge, and a harder corpus.

**47. If ECARS did not help, why is it in the project?**
Because the question was worth testing and the test was set up so a negative
result would be visible: selection on tune only, a fixed-budget control curve,
paired confidence intervals, and judge outputs stored for audit. Reporting that
it did not help, and why, is the honest outcome.

**48. Why is a fixed budget of two as good as IRCoT here?**
IRCoT's second reasoning step with this model only writes "So the answer is
...". The separate reader answers from the same pool either way, so skipping
that step changes no answer and saves one LLM call per question.
