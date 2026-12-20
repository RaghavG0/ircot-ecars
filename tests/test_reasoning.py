from __future__ import annotations

import pytest

from ircot_ecars.reasoning.llm_client import (
    LLMError,
    LLMTimeoutError,
    PromptParts,
    ScriptedLLM,
    UsageLedger,
    UsageRecord,
    estimate_cost,
)
from ircot_ecars.reasoning.prompts import (
    COT_PREFIX_FLAN,
    PromptBuilder,
    fit_prompt,
    format_test_example,
    load_demonstrations,
    parse_prompt_file,
    prompt_set_qids,
)
from ircot_ecars.reasoning.reasoning_step import (
    AnswerGenerator,
    QueryGenerator,
    ReasoningStepGenerator,
    extract_answer,
    first_sentence,
    is_reasoning_sentence,
    remove_wh_words,
)
from ircot_ecars.utils.caching import SQLiteCache
from ircot_ecars.utils.config import PricingConfig

from .conftest import make_para


# ----------------------------------------------------------------- text rules (official behaviour)
@pytest.mark.parametrize("sentence,expected", [
    ("So the answer is: Paris.", True), ("Thus, they are the same.", True), ("Therefore it is.", True),
    ("Hence yes.", True), ("1990 - 1950 = 40 years.", True), ("Paris is in France.", False),
    ("Sonia was born in 1950.", False),
])
def test_is_reasoning_sentence(sentence, expected):
    assert is_reasoning_sentence(sentence) is expected


def test_remove_wh_words():
    assert remove_wh_words("Who is the director of Jaws") == "the director of Jaws"


@pytest.mark.parametrize("text,answer", [
    ("So the answer is: Walls and Bridges.", "Walls and Bridges"),
    ("So the answer is Paris", "Paris"),
    ("Thus the answer is: 1,200.", "1,200"),
    ("Paris is in France.", None),
])
def test_extract_answer(text, answer):
    assert extract_answer(text) == answer


def test_first_sentence_cuts_at_newline_and_sentence():
    assert first_sentence("  Paris is in France. It is big.\nQ: next") == "Paris is in France."
    assert first_sentence("") == ""
    assert first_sentence("\n\n") == ""


# ----------------------------------------------------------------- prompts
def test_official_prompt_sets_and_demonstrations_load():
    qids = prompt_set_qids("hotpotqa", 1)
    assert len(qids) == 15
    demos = load_demonstrations("hotpotqa", "cot", "flan_t5", 2, 1)
    assert [d.qid for d in demos] == list(qids)  # official order: the prompt set's qid order
    assert all("Q: " in d.text and "\nA: " in d.text for d in demos)
    assert all("So the answer is" in d.text for d in demos)


def test_parse_prompt_file_splits_on_metadata():
    content = '# METADATA: {"qid": "a"}\nWikipedia Title: X\nx\n\nQ: q1\nA: a1\n\n\n# METADATA: {"qid": "b"}\nQ: q2\nA: a2'
    demos = parse_prompt_file(content)
    assert [d.qid for d in demos] == ["a", "b"]
    assert demos[1].text == "Q: q2\nA: a2"


def test_format_test_example_matches_official_layout():
    paras = [make_para("Paris", "Paris is big."), make_para("France", "France is a country.")]
    text = format_test_example("Where?", paras, "Paris is big.", COT_PREFIX_FLAN, 350)
    assert text == ("Wikipedia Title: Paris\nParis is big.\n\nWikipedia Title: France\nFrance is a country.\n\n"
                    f"Q: {COT_PREFIX_FLAN}Where?\nA: Paris is big.")
    assert format_test_example("Where?", [], "", "", 350) == "Q: Where?\nA:"


def test_paragraphs_truncated_to_max_words():
    para = make_para("T", " ".join(["w"] * 500))
    text = format_test_example("q", [para], "", "", 350)
    assert text.split("\n")[1].count("w") == 350


def test_fit_prompt_drops_demonstrations_from_the_front():
    demos = ["one " * 10, "two " * 10, "three " * 10]
    kept, test, dropped = fit_prompt(demos, "test " * 5, lambda t: len(t.split()), context_window=30,
                                     generation_budget=5)
    assert dropped == 2 and kept == [demos[2]]
    _, test_cut, _ = fit_prompt([], "\n".join(["x y z"] * 20), lambda t: len(t.split()), 20, 5)
    assert len(test_cut.split()) + 5 < 20


def test_prompt_builder_reasoning_and_reader():
    builder = PromptBuilder("hotpotqa", "flan_t5", 2, 1, "direct", chat=False)
    paras = [make_para("Paris", "Paris is big.")]
    p = builder.reasoning_prompt("Where?", paras, ["Paris is big."], lambda t: len(t.split()), 100_000, 200)
    assert p.suffix.endswith("A: Paris is big.") and p.instruction is None
    assert p.prefix.count("Q: ") == 15 and builder.last_dropped == 0
    r = builder.reader_prompt("Where?", paras, lambda t: len(t.split()), 100_000, 200)
    assert "Answer the following question.\nWhere?" in r.suffix
    chat = PromptBuilder("hotpotqa", "codex", 1, 2, "cot", chat=True)
    assert chat.reasoning_prompt("q", [], [], lambda t: 1, 10_000, 10).instruction


# ----------------------------------------------------------------- LLM client
def test_scripted_llm_usage_and_errors():
    llm = ScriptedLLM(["Paris is big. More.", LLMTimeoutError("slow")])
    out = llm.complete(PromptParts("", "Q: x\nA:"), purpose="reason")
    assert out.text.startswith("Paris") and out.output_tokens == 4 and out.purpose == "reason"
    with pytest.raises(LLMTimeoutError):
        llm.complete(PromptParts("", "y"), purpose="reason")
    with pytest.raises(LLMError):
        llm.complete(PromptParts("", "z"), purpose="reason")  # script exhausted


def test_llm_cache_avoids_second_call(tmp_path):
    cache = SQLiteCache(tmp_path, "llm")
    llm = ScriptedLLM(["first"], cache=cache)
    a = llm.complete(PromptParts("p", "s"), purpose="read")
    b = llm.complete(PromptParts("p", "s"), purpose="read")  # would raise if the script were consulted
    assert a.text == b.text == "first" and b.from_cache and not a.from_cache
    assert len(cache) == 1


def test_generic_exceptions_are_wrapped():
    llm = ScriptedLLM(lambda prompt, purpose: (_ for _ in ()).throw(ConnectionError("down")))
    with pytest.raises(LLMError, match="ConnectionError"):
        llm.complete(PromptParts("", "x"), purpose="reason")


def test_usage_ledger_and_cost():
    ledger = UsageLedger()
    llm = ScriptedLLM(["a b", "c"])
    ledger.add(llm.complete(PromptParts("", "one two three"), purpose="reason"))
    ledger.add(llm.complete(PromptParts("", "four"), purpose="read"))
    total = ledger.total()
    assert total.calls == 2 and total.input_tokens == 4 and total.output_tokens == 3
    assert estimate_cost(total, PricingConfig()) is None
    cost = estimate_cost(UsageRecord(input_tokens=1_000_000, output_tokens=1_000_000),
                         PricingConfig(input_per_mtok=1.0, output_per_mtok=2.0))
    assert cost == pytest.approx(3.0)


# ----------------------------------------------------------------- components with a mocked LLM
def _builder():
    return PromptBuilder("hotpotqa", "flan_t5", 2, 1, "direct")


def test_reasoning_step_generator_keeps_first_sentence_and_detects_answer():
    llm = ScriptedLLM(["Edward Cahn died in 1963. Extra sentence.", "So the answer is: 1963."],
                      context_window=100_000)
    gen = ReasoningStepGenerator(llm, _builder())
    step = gen.generate("When did he die?", [], [])
    assert step.sentence == "Edward Cahn died in 1963." and step.answer is None
    step2 = gen.generate("When did he die?", [], [step.sentence])
    assert step2.answer == "1963"
    # The CoT so far is fed back after "A:".
    assert llm.prompts[1][1].suffix.endswith("A: Edward Cahn died in 1963.")


def test_reasoning_step_handles_malformed_output():
    gen = ReasoningStepGenerator(ScriptedLLM(["   \n\n", "<<<>>>"], context_window=100_000), _builder())
    assert gen.generate("q", [], []).is_empty
    weird = gen.generate("q", [], [])
    assert weird.sentence == "<<<>>>" and weird.answer is None


def test_query_generator_uses_last_factual_sentence():
    qg = QueryGenerator()
    assert qg.make_query("Who directed Jaws?", []) == "directed Jaws?"
    cot = ["Jaws was directed by Steven Spielberg.", "So the answer is: Steven Spielberg."]
    assert qg.make_query("q", cot) == "Jaws was directed by Steven Spielberg."
    assert QueryGenerator(False, False).make_query("q", cot) == cot[-1]


@pytest.mark.parametrize("reader,output,expected", [
    ("direct", "Walls and Bridges\nQ: next", "Walls and Bridges"),
    ("direct", '"Paris"', "Paris"),
    ("cot", "It is in France. So the answer is: Paris.", "Paris"),
    ("cot", "I am not sure", "I am not sure"),  # paper: full generation if no "answer is"
])
def test_answer_generator(reader, output, expected):
    builder = PromptBuilder("hotpotqa", "flan_t5", 2, 1, reader)
    out = AnswerGenerator(ScriptedLLM([output], context_window=100_000), builder).answer("q", [])
    assert out.answer == expected
