from __future__ import annotations

import json

import pytest

from ircot_ecars.datasets.schemas import QAExample
from ircot_ecars.ecars.coverage_estimator import CoverageEstimator, CoverageReport
from ircot_ecars.ecars.ecars_pipeline import ECARSPolicy, ecars_policy_factory
from ircot_ecars.ecars.evidence_tracker import EvidenceTracker
from ircot_ecars.ecars.requirements import (
    LLMRequirementExtractor,
    QuestionAsRequirement,
    Requirement,
    parse_requirements,
)
from ircot_ecars.ecars.stopping_controller import StoppingController
from ircot_ecars.ecars.support_judge import (
    LLMSupportJudge,
    SupportVerdict,
    parse_verdict,
    quote_in_passage,
    relevance,
)
from ircot_ecars.pipeline.ircot import IRCoTPipeline
from ircot_ecars.pipeline.state import PipelineState
from ircot_ecars.pipeline.stopping import Decision
from ircot_ecars.reasoning.llm_client import LLMTimeoutError, ScriptedLLM
from ircot_ecars.reasoning.mock_script import make_scripted_responder
from ircot_ecars.reasoning.prompts import PromptBuilder
from ircot_ecars.reasoning.reasoning_step import AnswerGenerator, ReasoningStepGenerator
from ircot_ecars.retrieval.bm25 import BM25Retriever
from ircot_ecars.utils.config import ECARSConfig, IRCoTConfig

from .conftest import make_para


# ----------------------------------------------------------------- requirements
def test_parse_requirements_with_references():
    raw = 'Sure: [{"id": 1, "question": "Who directed Jaws?"}, {"id": 2, "question": "When was #1 born?"}]'
    reqs = parse_requirements(raw, 4)
    assert [r.rid for r in reqs] == ["1", "2"] and reqs[1].depends_on == ("1",)
    assert reqs[1].resolve({}) is None
    assert reqs[1].resolve({"1": "Steven Spielberg"}) == "When was Steven Spielberg born?"


@pytest.mark.parametrize("raw", ["no json here", "[]", '[{"id": 1, "question": "When was #2 born?"}]',
                                 '[{"id": 1}]', '[{"id": 1, "question": "  "}]', "[not json]"])
def test_parse_requirements_rejects_malformed(raw):
    with pytest.raises((ValueError, json.JSONDecodeError)):
        parse_requirements(raw, 4)


def test_parse_requirements_caps_count():
    raw = json.dumps([{"id": i, "question": f"q{i}?"} for i in range(1, 8)])
    assert len(parse_requirements(raw, 3)) == 3


def test_llm_extractor_falls_back_on_bad_output_and_errors():
    ext = LLMRequirementExtractor(ScriptedLLM(["I think there are two parts.", LLMTimeoutError("slow")]))
    bad = ext.extract("Who?")
    assert bad.source == "fallback" and bad.error.startswith("parse_error") and bad.requirements[0].text == "Who?"
    assert bad.raw_output == "I think there are two parts."
    timeout = ext.extract("Who?")
    assert timeout.source == "fallback" and timeout.error.startswith("llm_error")
    assert QuestionAsRequirement().extract("Q?").requirements == [Requirement("1", "Q?")]


# ----------------------------------------------------------------- support judge
def test_parse_verdict():
    assert parse_verdict('{"verdict": "supported", "answer": "x", "evidence": "y"}')["label"] == "SUPPORTED"
    with pytest.raises(ValueError):
        parse_verdict('{"verdict": "maybe"}')
    with pytest.raises(ValueError):
        parse_verdict("nothing")


def test_llm_judge_downgrades_unverifiable_quote():
    para = make_para("Jaws", "Jaws is a 1975 film directed by Steven Spielberg.")
    out = '{"verdict": "SUPPORTED", "answer": "Spielberg", "evidence": "Spielberg was born in Ohio"}'
    verdict = LLMSupportJudge(ScriptedLLM([out])).judge("Who directed Jaws?", para)
    assert verdict.label == "PARTIAL" and verdict.score == 0.5
    good = '{"verdict": "SUPPORTED", "answer": "Steven Spielberg", "evidence": "directed by Steven Spielberg"}'
    assert LLMSupportJudge(ScriptedLLM([good])).judge("Who directed Jaws?", para).score == 1.0


def test_llm_judge_handles_malformed_and_timeout():
    para = make_para("Jaws", "Jaws is a film.")
    judge = LLMSupportJudge(ScriptedLLM(["yes!", LLMTimeoutError("slow")]))
    assert judge.judge("q", para).label == "UNPARSEABLE"
    err = judge.judge("q", para)
    assert err.label == "ERROR" and err.score == 0.0 and err.error.startswith("llm_error")


def test_similarity_is_not_support():
    """A topically similar passage that does not state the fact must not count as support."""
    para = make_para("Jaws (film)", "Jaws is a famous film about a shark. Jaws was a box office success.")
    assert relevance("Who directed Jaws?", para) > 0.3  # lexically similar ...
    judge_out = '{"verdict": "NOT_SUPPORTED", "answer": "", "evidence": ""}'
    tracker = EvidenceTracker([Requirement("1", "Who directed Jaws?")], LLMSupportJudge(ScriptedLLM([judge_out])))
    tracker.update([para], 0)
    assert CoverageEstimator().compute(tracker).score == 0.0  # ... but not supporting
    record = tracker.to_dict()["records"][0]
    assert record["judge_raw_output"] == judge_out  # the judge's output is kept for auditing
    assert record["judge"] and record["label"] == "NOT_SUPPORTED"


def test_quote_in_passage():
    assert quote_in_passage("directed by Steven Spielberg", "Jaws was directed by Steven Spielberg.")
    assert not quote_in_passage("", "anything")
    assert not quote_in_passage("born in Ohio", "Jaws is a film.")


# ----------------------------------------------------------------- evidence tracker + coverage
class _KeywordJudge:
    """Supports a requirement when a keyword mapped to it occurs in the passage."""

    name = "keyword"

    def __init__(self, keys):
        self.keys = keys
        self.calls = []

    def judge(self, requirement, paragraph):
        self.calls.append((requirement, paragraph.pid))
        for req, (keyword, answer) in self.keys.items():
            if req == requirement and keyword in paragraph.text:
                return SupportVerdict(1.0, "SUPPORTED", answer, keyword, self.name)
        return SupportVerdict(0.0, "NOT_SUPPORTED", "", "", self.name)


REQS = [Requirement("1", "Who directed Jaws?"), Requirement("2", "When was #1 born?", ("1",))]
KEYS = {"Who directed Jaws?": ("Spielberg", "Steven Spielberg"),
        "When was Steven Spielberg born?": ("1946", "1946")}
P_JAWS = make_para("Jaws", "Jaws was directed by Steven Spielberg.")
P_SPIELBERG = make_para("Steven Spielberg", "Steven Spielberg was born in 1946 in Cincinnati.")
P_NOISE = make_para("Shark", "Sharks are fish.")


def test_tracker_records_and_unblocks_dependents():
    judge = _KeywordJudge(KEYS)
    tracker = EvidenceTracker(REQS, judge, judge_top_n=3)
    update = tracker.update([P_JAWS, P_NOISE], retrieval_call=0)
    assert update.newly_supported == ["1"] and tracker.open_requirements() == [("2", "When was Steven Spielberg born?")]
    record = tracker.statuses["1"].records[0]
    assert record.doc_id == P_JAWS.pid and record.supported and record.retrieval_call == 0
    assert record.snippet == "Spielberg" and record.relevance_score > 0
    update2 = tracker.update([P_JAWS, P_NOISE, P_SPIELBERG], retrieval_call=1)
    assert "2" in update2.newly_supported and tracker.open_requirements() == []
    # Paragraphs are never judged twice for the same requirement text.
    assert len(judge.calls) == len(set(judge.calls))


def test_tracker_judge_top_n_limits_calls():
    judge = _KeywordJudge(KEYS)
    tracker = EvidenceTracker([REQS[0]], judge, judge_top_n=1)
    update = tracker.update([P_NOISE, P_SPIELBERG, P_JAWS], 0)
    assert update.judge_calls == 1 and judge.calls[0][1] == P_JAWS.pid  # most relevant first


def test_tracker_missing_evidence_and_empty_pool():
    tracker = EvidenceTracker(REQS, _KeywordJudge(KEYS))
    update = tracker.update([], 0)
    assert update.judge_calls == 0 and not update.found_meaningful_evidence
    with pytest.raises(ValueError):
        EvidenceTracker([], _KeywordJudge(KEYS))


def test_coverage_aggregations():
    tracker = EvidenceTracker(REQS, _KeywordJudge(KEYS))
    tracker.update([P_JAWS], 0)
    assert CoverageEstimator("fraction").compute(tracker).score == 0.5
    assert CoverageEstimator("soft_mean").compute(tracker).score == 0.5
    assert CoverageEstimator("min").compute(tracker).score == 0.0
    with pytest.raises(ValueError):
        CoverageEstimator("max")  # type: ignore[arg-type]


# ----------------------------------------------------------------- stopping controller
def _cov(score):
    return CoverageReport(score, "fraction", 2, int(score * 2), {})


def test_controller_stop_continue_budget():
    c = StoppingController(threshold=1.0, max_retrieval_calls=3, patience=5)
    assert c.decide(_cov(0.5), 1, True).decision is Decision.CONTINUE
    assert c.decide(_cov(1.0), 2, True).reason == "coverage_reached"
    c2 = StoppingController(threshold=1.0, max_retrieval_calls=2, patience=5)
    assert c2.decide(_cov(0.5), 2, True).decision is Decision.BUDGET_EXHAUSTED


def test_controller_min_calls_and_no_progress():
    c = StoppingController(threshold=0.5, max_retrieval_calls=9, min_retrieval_calls=2, patience=2)
    assert c.decide(_cov(1.0), 1, True).decision is Decision.CONTINUE  # below min calls
    c = StoppingController(threshold=1.0, max_retrieval_calls=9, patience=2)
    assert c.decide(_cov(0.5), 1, True).decision is Decision.CONTINUE
    assert c.decide(_cov(0.5), 2, False).decision is Decision.CONTINUE  # one stalled round
    d = c.decide(_cov(0.5), 3, False)
    assert d.decision is Decision.STOP and d.reason == "no_progress" and d.details["stalled_rounds"] == 2


@pytest.mark.parametrize("kwargs", [{"threshold": 1.5}, {"max_retrieval_calls": 0}, {"patience": 0}])
def test_controller_rejects_invalid_config(kwargs):
    with pytest.raises(ValueError):
        StoppingController(**kwargs)


# ----------------------------------------------------------------- ECARS end to end (scripted LLM)
def _run(fixture_corpus, question, mock_script, ecars_cfg=None, ircot_cfg=None, script_override=None):
    responder = script_override or make_scripted_responder(mock_script)
    llm = ScriptedLLM(responder, context_window=100_000)
    builder = PromptBuilder("hotpotqa", "flan_t5", 2, 1, "direct")
    cfg = IRCoTConfig(**(ircot_cfg or {"k": 2}))
    ecfg = ECARSConfig(**(ecars_cfg or {}))
    factory = ecars_policy_factory(LLMRequirementExtractor(llm), LLMSupportJudge(llm), ecfg, cfg.max_reasoning_steps)
    pipe = IRCoTPipeline(BM25Retriever.build(fixture_corpus), ReasoningStepGenerator(llm, builder),
                         AnswerGenerator(llm, builder), cfg, policy_factory=factory, system_name="ecars")
    return pipe.run(question)


def test_ecars_stops_when_coverage_reached(fixture_corpus, fixture_questions, mock_script):
    q = fixture_questions[0]
    state = _run(fixture_corpus, q, mock_script)
    assert state.stop_reason == "coverage_reached" and state.final_answer == q.answers[0]
    ecars = state.extra["ecars"]
    assert ecars["final_coverage"]["score"] == 1.0
    assert ecars["requirements"]["source"] == "llm"
    assert all(r["supported"] for r in ecars["evidence"]["requirements"])
    assert {"decompose", "judge", "reason", "read"} <= set(state.usage.by_purpose)


def test_ecars_threshold_zero_stops_after_first_retrieval(fixture_corpus, fixture_questions, mock_script):
    state = _run(fixture_corpus, fixture_questions[0], mock_script,
                 ecars_cfg={"coverage": {"threshold": 0.0}})
    assert state.retrieval_calls == 1 and state.reasoning_steps == []


def test_ecars_budget_exhausted(fixture_corpus, mock_script):
    q = QAExample("u1", "A question nobody scripted?", ["x"])
    responder = make_scripted_responder(mock_script)

    def always_reason(prompt, purpose):
        return "Some unrelated fact about dunes." if purpose == "reason" else responder(prompt, purpose)

    state = _run(fixture_corpus, q, mock_script, ircot_cfg={"k": 1, "max_reasoning_steps": 3},
                 ecars_cfg={"controller": {"patience": 10}, "skip_repeated_queries": False},
                 script_override=always_reason)
    assert state.stop_decision == "BUDGET_EXHAUSTED" and len(state.reasoning_steps) == 3


def test_ecars_no_new_evidence_stops(fixture_corpus, mock_script):
    q = QAExample("u2", "An unscripted question about deserts?", ["x"])
    responder = make_scripted_responder(mock_script)

    def reason(prompt, purpose):
        return "Deserts are dry places." if purpose == "reason" else responder(prompt, purpose)

    state = _run(fixture_corpus, q, mock_script, ecars_cfg={"controller": {"patience": 2}}, script_override=reason)
    assert state.stop_reason == "no_progress" and state.retrieval_calls <= 3


def test_ecars_repeated_query_is_skipped(fixture_corpus, mock_script):
    q = QAExample("u3", "An unscripted question about deserts?", ["x"])
    responder = make_scripted_responder(mock_script)

    def reason(prompt, purpose):
        return "Deserts are dry places." if purpose == "reason" else responder(prompt, purpose)

    state = _run(fixture_corpus, q, mock_script, ecars_cfg={"controller": {"patience": 5}},
                 ircot_cfg={"k": 1, "max_reasoning_steps": 4}, script_override=reason)
    normalised = [" ".join(x.lower().split()) for x in state.queries]
    assert len(normalised) == len(set(normalised))
    assert any(t["event"] in ("repeated_query", "query_skipped") for t in state.trace)


def test_ecars_override_cot_exit_ablation(fixture_corpus, fixture_questions, mock_script):
    q = fixture_questions[1]  # comparison question
    responder = make_scripted_responder(mock_script)

    def early_answer(prompt, purpose):
        return "So the answer is: no." if purpose == "reason" else responder(prompt, purpose)

    base = _run(fixture_corpus, q, mock_script, ircot_cfg={"k": 1}, script_override=early_answer)
    over = _run(fixture_corpus, q, mock_script, ircot_cfg={"k": 1}, script_override=early_answer,
                ecars_cfg={"override_cot_exit": True})
    assert base.stop_reason == "cot_answered" and base.extra["ecars"]["final_coverage"]["score"] == 0.5
    assert over.stop_reason == "coverage_reached" and over.retrieval_calls > base.retrieval_calls
    assert any(t["event"] == "cot_exit_overridden" for t in over.trace)
    assert over.queries[-1] == "In which country is the Tarrow River?"  # requirement text used as the query


def test_ecars_policy_requires_start():
    policy = ECARSPolicy(QuestionAsRequirement(), _KeywordJudge(KEYS), ECARSConfig(), 8)
    with pytest.raises(AssertionError):
        policy.after_retrieval(PipelineState("q", "q", "ecars"), [])


@pytest.mark.slow
def test_extractive_qa_judge_with_real_model():
    """Runs only when torch, transformers and the SQuAD 2.0 model are available locally."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from ircot_ecars.ecars.support_judge import ExtractiveQAJudge

    try:
        judge = ExtractiveQAJudge()
    except OSError:
        pytest.skip("deepset/roberta-base-squad2 could not be loaded (not cached and no network)")
    good = judge.judge("Who directed Jaws?", make_para("Jaws (film)", "Jaws is a 1975 film directed by Steven Spielberg."))
    near = judge.judge("Who directed Jaws?", make_para("Jaws (film)", "Jaws is a famous film about a shark."))
    assert good.label == "SUPPORTED" and "Spielberg" in good.answer
    assert near.label == "NOT_SUPPORTED" and near.score == 0.0
