"""Prompt construction, following the official IRCoT prompt format exactly.

Demonstrations come from the vendored official prompt files
(``resources/prompts/<dataset>/gold_with_<M>_distractors_context_<cot|direct>_qa_<flan_t5|codex>.txt``)
and the three official 15-question demonstration sets. A test example is::

    Wikipedia Title: <title>
    <paragraph, first 350 words>

    ... (one block per collected paragraph)

    Q: <question prefix><question>
    A: <CoT sentences generated so far>

Demonstrations and the test example are joined by blank lines (``\\n\\n\\n``).
When the prompt exceeds the model's context budget, demonstrations are dropped
from the front, as ``fit_prompt_into_given_limit(remove_method="first")`` does
in the official code; if the test example alone is too long, its leading lines
are dropped.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import Literal

from ircot_ecars.datasets.schemas import Paragraph
from ircot_ecars.reasoning.llm_client import PromptParts

DEMO_SEPARATOR = "\n\n\n"
METADATA_PREFIX = "# METADATA: "

COT_PREFIX_FLAN = "Answer the following question by reasoning step-by-step.\n"
DIRECT_PREFIX_FLAN = "Answer the following question.\n"

# Instructions used only by chat providers (Anthropic, OpenAI-compatible). Completion
# models (Flan-T5) see the raw few-shot text, exactly as in the paper.
REASON_INSTRUCTION = (
    "You are completing a few-shot prompt. Each example lists Wikipedia paragraphs, a question (Q:) and an "
    "answer (A:) that reasons step by step, one fact per sentence, and ends with 'So the answer is: <answer>.'. "
    "Continue the answer of the LAST example from exactly where it stops, using the same style. Output only the "
    "continuation text, with no preamble and without repeating sentences that are already written."
)
READ_DIRECT_INSTRUCTION = (
    "You are completing a few-shot prompt. Each example lists Wikipedia paragraphs, a question (Q:) and its "
    "answer (A:). Answer the LAST question in the same style: output only the short answer phrase, nothing else."
)
READ_COT_INSTRUCTION = (
    "You are completing a few-shot prompt. Each example lists Wikipedia paragraphs, a question (Q:) and an "
    "answer (A:) that reasons step by step and ends with 'So the answer is: <answer>.'. Write the answer to the "
    "LAST question in the same style. Output only that answer text."
)


@dataclass(frozen=True)
class Demonstration:
    qid: str
    text: str


def _resource_text(*parts: str) -> str:
    return resources.files("ircot_ecars").joinpath("resources", *parts).read_text(encoding="utf-8")


@cache
def prompt_set_qids(dataset: str, prompt_set: int) -> tuple[str, ...]:
    sets = json.loads(_resource_text("prompts", "prompt_sets.json"))
    try:
        return tuple(sets[dataset][str(prompt_set)])
    except KeyError as exc:
        raise ValueError(f"No prompt set {prompt_set} for dataset {dataset}") from exc


def parse_prompt_file(content: str) -> list[Demonstration]:
    """Split an official prompt file into demonstrations using its ``# METADATA`` lines."""
    demos: list[Demonstration] = []
    current_qid: str | None = None
    lines: list[str] = []
    for line in content.strip().split("\n"):
        if line.strip().startswith(METADATA_PREFIX):
            if current_qid is not None and "".join(lines).strip():
                demos.append(Demonstration(current_qid, "\n".join(lines).strip()))
            current_qid = json.loads(line.strip()[len(METADATA_PREFIX):])["qid"]
            lines = []
        else:
            lines.append(line)
    if current_qid is not None and "".join(lines).strip():
        demos.append(Demonstration(current_qid, "\n".join(lines).strip()))
    return demos


@cache
def load_demonstrations(dataset: str, kind: Literal["cot", "direct"], model_family: Literal["flan_t5", "codex"],
                        distractor_count: int, prompt_set: int) -> tuple[Demonstration, ...]:
    """Demonstrations of the requested prompt set, in the official order (the set's qid order)."""
    filename = f"gold_with_{distractor_count}_distractors_context_{kind}_qa_{model_family}.txt"
    demos = {d.qid: d for d in parse_prompt_file(_resource_text("prompts", dataset, filename))}
    qids = prompt_set_qids(dataset, prompt_set)
    missing = [q for q in qids if q not in demos]
    if missing:
        raise ValueError(f"{filename} lacks demonstrations for {missing}")
    return tuple(demos[q] for q in qids)


def all_demonstration_qids(dataset: str) -> set[str]:
    """Every question id used as a demonstration in any prompt set (to exclude from evaluation)."""
    return {q for s in (1, 2, 3) for q in prompt_set_qids(dataset, s)}


def paragraph_to_text(paragraph: Paragraph, max_words: int) -> str:
    """Official ``para_to_text``: truncate to ``max_words`` words, prepend the title line."""
    text = " ".join(paragraph.text.split(" ")[:max_words]).strip()
    if text.startswith("Wikipedia Title: "):
        return text
    return f"Wikipedia Title: {paragraph.title}\n{text}"


def format_test_example(question: str, paragraphs: Sequence[Paragraph], answer_so_far: str, question_prefix: str,
                        max_para_words: int) -> str:
    question_line = f"Q: {question_prefix}{question}"
    answer_line = f"A: {answer_so_far}".rstrip() if not answer_so_far else f"A: {answer_so_far}"
    if not paragraphs:
        return f"{question_line}\n{answer_line}"
    context = "\n\n".join(paragraph_to_text(p, max_para_words) for p in paragraphs)
    return f"{context}\n\n{question_line}\n{answer_line}"


def fit_prompt(demos: Sequence[str], test_example: str, count_tokens: Callable[[str], int], context_window: int,
               generation_budget: int) -> tuple[list[str], str, int]:
    """Drop demonstrations from the front until the prompt fits. Returns (demos, test_example, n_dropped)."""
    kept = list(demos)
    sizes = [count_tokens(d) for d in kept]
    test_size = count_tokens(test_example)
    dropped = 0
    while kept and sum(sizes) + test_size + generation_budget >= context_window:
        kept.pop(0)
        sizes.pop(0)
        dropped += 1
    if test_size + generation_budget >= context_window:
        lines = test_example.split("\n")
        while len(lines) > 2 and count_tokens("\n".join(lines)) + generation_budget >= context_window:
            lines.pop(0)
        test_example = "\n".join(lines)
    return kept, test_example, dropped


class PromptBuilder:
    """Builds IRCoT reasoning and reader prompts for one dataset and prompt configuration."""

    def __init__(self, dataset: str, model_family: Literal["flan_t5", "codex"] = "flan_t5",
                 distractor_count: int = 2, prompt_set: int = 1, reader: Literal["direct", "cot"] = "direct",
                 max_para_words: int = 350, chat: bool = False) -> None:
        self.dataset = dataset
        self.model_family = model_family
        self.reader_kind = reader
        self.max_para_words = max_para_words
        self.chat = chat
        self.cot_demos = [d.text for d in load_demonstrations(dataset, "cot", model_family, distractor_count,
                                                              prompt_set)]
        self.reader_demos = [d.text for d in load_demonstrations(dataset, reader, model_family, distractor_count,
                                                                 prompt_set)]
        self.last_dropped = 0

    def _prefix(self, kind: Literal["cot", "direct"]) -> str:
        if self.model_family != "flan_t5":
            return ""
        return COT_PREFIX_FLAN if kind == "cot" else DIRECT_PREFIX_FLAN

    def _build(self, demos: Sequence[str], test_example: str, instruction: str,
               count_tokens: Callable[[str], int], context_window: int, generation_budget: int) -> PromptParts:
        kept, test_example, dropped = fit_prompt(demos, test_example, count_tokens, context_window, generation_budget)
        self.last_dropped = dropped
        return PromptParts(prefix=DEMO_SEPARATOR.join(kept), suffix=test_example,
                           instruction=instruction if self.chat else None)

    def reasoning_prompt(self, question: str, paragraphs: Sequence[Paragraph], cot_so_far: Sequence[str],
                         count_tokens: Callable[[str], int], context_window: int,
                         generation_budget: int) -> PromptParts:
        """Prompt for the next CoT sentence (the IRCoT "reason" step)."""
        test = format_test_example(question, paragraphs, " ".join(cot_so_far), self._prefix("cot"),
                                   self.max_para_words)
        return self._build(self.cot_demos, test, REASON_INSTRUCTION, count_tokens, context_window, generation_budget)

    def reader_prompt(self, question: str, paragraphs: Sequence[Paragraph], count_tokens: Callable[[str], int],
                      context_window: int, generation_budget: int) -> PromptParts:
        """Prompt for the final answer from the collected paragraphs (the QA reader)."""
        test = format_test_example(question, paragraphs, "", self._prefix(self.reader_kind), self.max_para_words)
        instruction = READ_COT_INSTRUCTION if self.reader_kind == "cot" else READ_DIRECT_INSTRUCTION
        return self._build(self.reader_demos, test, instruction, count_tokens, context_window, generation_budget)
