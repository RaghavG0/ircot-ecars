"""The three LLM-facing IRCoT components, kept separate on purpose.

* :class:`ReasoningStepGenerator` – the "reason" step: one new CoT sentence.
* :class:`QueryGenerator` – turns the CoT so far into the next retrieval query.
* :class:`AnswerGenerator` – the QA reader that writes the final answer.

Text rules re-implemented from ``commaqa/inference/ircot.py`` (official code):
``is_reasoning_sentence``, ``remove_wh_words`` and the exit/answer regex.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from ircot_ecars.datasets.schemas import Paragraph
from ircot_ecars.reasoning.llm_client import LLMClient, LLMResponse
from ircot_ecars.reasoning.prompts import PromptBuilder

DEFAULT_ANSWER_REGEX = r".* answer is:? (.*)\.?"

_REASONING_STARTERS = ("thus ", "thus,", "so ", "so,", "that is,", "therefore", "hence")
_ARITHMETIC = re.compile(r"(.*)(\d[\d,]*\.?\d+|\d+) ([+-]) (\d[\d,]*\.?\d+|\d+) = (\d[\d,]*\.?\d+|\d+)(.*)")
_WH_WORDS = frozenset({"who", "what", "when", "where", "why", "which", "how", "does", "is"})

# Tokens after which a period does not end a sentence.
_ABBREVIATIONS = frozenset(
    ["mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "mt", "ft", "vs", "etc", "inc", "ltd", "co", "corp", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec", "gen", "col", "lt", "sgt", "capt", "rev", "gov", "sen", "rep", "u.s", "u.k", "e.g", "i.e", "a.m", "p.m", "approx", "est", "fig", "vol", "ed"]
)
_SENTENCE_END = re.compile(r"[.!?][\"')\]]*\s+")


def split_sentences(text: str) -> list[str]:
    """Rule-based sentence splitter (the official code uses spaCy ``en_core_web_sm``).

    A boundary is sentence-final punctuation followed by whitespace, unless the
    preceding token is a known abbreviation or a single-letter initial (``J.``).
    """
    text = text.strip()
    if not text:
        return []
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_END.finditer(text):
        end = match.start() + 1
        before = text[start:end].rstrip(".!?")
        last_token = before.split()[-1].lower() if before.split() else ""
        if match.group(0)[0] == "." and (last_token.rstrip(".") in _ABBREVIATIONS or
                                         (len(last_token) == 1 and last_token.isalpha())):
            continue
        rest = text[match.end():]
        if last_token == "no" and rest[:1].isdigit():  # "No. 5"
            continue
        if rest and not (rest[0].isupper() or rest[0].isdigit() or rest[0] in "\"'("):
            continue
        sentences.append(text[start:match.end()].strip())
        start = match.end()
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def first_sentence(generation: str) -> str:
    """The first sentence of a generation, after cutting at the first newline (GPT-3 used stop='\\n')."""
    generation = generation.strip()
    if not generation:
        return ""
    generation = generation.split("\n", 1)[0].strip()
    sentences = split_sentences(generation)
    return sentences[0] if sentences else ""


def is_reasoning_sentence(sentence: str) -> bool:
    """True for sentences that combine facts rather than state one ("So ...", "Thus ...", arithmetic)."""
    lowered = sentence.lower()
    if any(lowered.startswith(starter) for starter in _REASONING_STARTERS):
        return True
    return bool(_ARITHMETIC.match(sentence))


def remove_wh_words(text: str) -> str:
    return " ".join(w for w in text.split(" ") if w.strip().lower() not in _WH_WORDS)


def extract_answer(text: str, regex: str = DEFAULT_ANSWER_REGEX) -> str | None:
    """Text after "answer is:" with a trailing full stop removed, or None if absent."""
    match = re.match(regex, text)
    if not match:
        return None
    answer = match.group(1).strip()
    if answer.endswith("."):
        answer = answer[:-1]
    return answer.strip()


@dataclass
class ReasoningStep:
    sentence: str
    raw_output: str
    answer: str | None
    response: LLMResponse
    prompt_demos_dropped: int = 0

    @property
    def is_empty(self) -> bool:
        return not self.sentence.strip()


class ReasoningStepGenerator:
    """Generates the next CoT sentence given the question, paragraphs and CoT so far."""

    def __init__(self, llm: LLMClient, prompts: PromptBuilder, answer_regex: str = DEFAULT_ANSWER_REGEX) -> None:
        self.llm = llm
        self.prompts = prompts
        self.answer_regex = answer_regex

    def generate(self, question: str, paragraphs: Sequence[Paragraph], cot_so_far: Sequence[str]) -> ReasoningStep:
        prompt = self.prompts.reasoning_prompt(question, paragraphs, cot_so_far, self.llm.count_tokens,
                                               self.llm.context_window, self.llm.max_new_tokens)
        response = self.llm.complete(prompt, purpose="reason")
        sentence = first_sentence(response.text)
        return ReasoningStep(sentence=sentence, raw_output=response.text,
                             answer=extract_answer(sentence, self.answer_regex) if sentence else None,
                             response=response, prompt_demos_dropped=self.prompts.last_dropped)


class QueryGenerator:
    """Builds the next BM25 query from the CoT (official ``question_or_last_generated_sentence``)."""

    def __init__(self, filter_reasoning_sentences: bool = True, strip_wh_words: bool = True) -> None:
        self.filter_reasoning_sentences = filter_reasoning_sentences
        self.strip_wh_words = strip_wh_words

    def make_query(self, question: str, cot_so_far: Sequence[str]) -> str:
        sentences = [s for s in cot_so_far if s.strip()]
        if self.filter_reasoning_sentences:
            sentences = [s for s in sentences if not is_reasoning_sentence(s)]
        query = sentences[-1].strip() if sentences else question
        return remove_wh_words(query) if self.strip_wh_words else query


@dataclass
class ReaderOutput:
    answer: str
    raw_output: str
    response: LLMResponse
    extracted_from_cot: bool


class AnswerGenerator:
    """QA reader over the collected paragraphs (direct or CoT prompting)."""

    def __init__(self, llm: LLMClient, prompts: PromptBuilder, answer_regex: str = DEFAULT_ANSWER_REGEX) -> None:
        self.llm = llm
        self.prompts = prompts
        self.answer_regex = answer_regex

    def answer(self, question: str, paragraphs: Sequence[Paragraph]) -> ReaderOutput:
        budget = self.llm.max_new_tokens
        prompt = self.prompts.reader_prompt(question, paragraphs, self.llm.count_tokens, self.llm.context_window,
                                            budget)
        response = self.llm.complete(prompt, purpose="read")
        raw = response.text.strip()
        if self.prompts.reader_kind == "cot":
            # Paper §3.2: if the CoT has no "answer is:", the full generation is the answer.
            flat = " ".join(raw.split("\n"))
            extracted = extract_answer(flat, self.answer_regex)
            return ReaderOutput(extracted if extracted is not None else flat, raw, response, extracted is not None)
        answer = raw.split("\n", 1)[0].strip()
        # Same post-processing as the official evaluate.py answer_extractor.
        if len(answer) >= 2 and answer.startswith('"') and answer.endswith('"'):
            answer = answer[1:-1]
        extracted = extract_answer(answer, self.answer_regex)
        if extracted is not None:
            return ReaderOutput(extracted, raw, response, True)
        return ReaderOutput(answer, raw, response, False)
