"""Information requirements: the single-fact sub-questions a question depends on.

``LLMRequirementExtractor`` asks the LLM for a JSON list of sub-questions
(prompt in ``resources/ecars_prompts/decompose.txt``); later sub-questions may
refer to earlier answers as ``#1``, ``#2``. Its raw output is kept for audit.
If the output cannot be parsed, the extractor falls back to treating the whole
question as one requirement and records why.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from importlib import resources
from typing import Any, Protocol

from ircot_ecars.reasoning.llm_client import LLMClient, LLMError, LLMQuotaError, LLMResponse, PromptParts

_REF = re.compile(r"#(\d+)")


@dataclass(frozen=True)
class Requirement:
    rid: str
    text: str
    depends_on: tuple[str, ...] = ()

    def resolve(self, answers: dict[str, str]) -> str | None:
        """Text with ``#n`` replaced by earlier answers; None while a dependency is unanswered."""
        missing = [d for d in self.depends_on if not answers.get(d)]
        if missing:
            return None
        return _REF.sub(lambda m: answers.get(m.group(1), m.group(0)), self.text)


@dataclass
class RequirementSet:
    requirements: list[Requirement]
    source: str  # "llm", "question" or "fallback"
    raw_output: str = ""
    error: str | None = None
    response: LLMResponse | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"source": self.source, "raw_output": self.raw_output, "error": self.error,
                "requirements": [{"rid": r.rid, "text": r.text, "depends_on": list(r.depends_on)}
                                 for r in self.requirements]}


class RequirementExtractor(Protocol):
    def extract(self, question: str) -> RequirementSet: ...


class QuestionAsRequirement:
    """Baseline extractor: the question itself is the only requirement."""

    def extract(self, question: str) -> RequirementSet:
        return RequirementSet([Requirement("1", question)], source="question")


def parse_requirements(raw: str, max_requirements: int) -> list[Requirement]:
    """Parse the decomposition JSON. Raises ValueError when it is unusable."""
    start, end = raw.find("["), raw.rfind("]")
    if start == -1 or end <= start:
        raise ValueError("no JSON list in output")
    items = json.loads(raw[start:end + 1])
    if not isinstance(items, list) or not items:
        raise ValueError("decomposition is not a non-empty list")
    requirements: list[Requirement] = []
    known: set[str] = set()
    for position, item in enumerate(items[:max_requirements], start=1):
        if isinstance(item, str):
            text, rid = item, str(position)
        elif isinstance(item, dict) and isinstance(item.get("question"), str):
            text, rid = item["question"], str(item.get("id", position))
        else:
            raise ValueError(f"item {position} has no question text")
        text = text.strip()
        if not text:
            raise ValueError(f"item {position} is empty")
        deps = tuple(dict.fromkeys(m for m in _REF.findall(text)))
        unknown = [d for d in deps if d not in known]
        if unknown:
            raise ValueError(f"item {rid} refers to unknown or later sub-questions {unknown}")
        requirements.append(Requirement(rid, text, deps))
        known.add(rid)
    return requirements


class LLMRequirementExtractor:
    def __init__(self, llm: LLMClient, max_requirements: int = 4, max_new_tokens: int = 300) -> None:
        self.llm = llm
        self.max_requirements = max_requirements
        self.max_new_tokens = max_new_tokens
        self.template = resources.files("ircot_ecars").joinpath(
            "resources", "ecars_prompts", "decompose.txt").read_text(encoding="utf-8")

    def extract(self, question: str) -> RequirementSet:
        prompt = PromptParts(prefix="", suffix=self.template.replace("{question}", question),
                             instruction="Follow the instructions and output only the JSON list.")
        try:
            response = self.llm.complete(prompt, purpose="decompose", max_new_tokens=self.max_new_tokens)
        except LLMQuotaError:
            raise  # a used-up quota must end the run, not be recorded as an empty answer
        except LLMError as exc:
            return RequirementSet([Requirement("1", question)], source="fallback", error=f"llm_error: {exc}")
        try:
            requirements = parse_requirements(response.text, self.max_requirements)
            return RequirementSet(requirements, source="llm", raw_output=response.text, response=response)
        except (ValueError, json.JSONDecodeError) as exc:
            return RequirementSet([Requirement("1", question)], source="fallback", raw_output=response.text,
                                  error=f"parse_error: {exc}", response=response)
