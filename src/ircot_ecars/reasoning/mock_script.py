"""A scripted stand-in for an LLM, used by the offline smoke test and integration tests.

It answers the four kinds of prompts the system sends (reason, read, decompose,
judge) from a per-question script. It does not reason: CoT sentences are
replayed in order, the reader answers only if the scripted answer string occurs
in the paragraphs it was shown, and the judge says SUPPORTED only if the scripted
sub-answer occurs in the passage. Results obtained with it measure plumbing,
never model quality.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from ircot_ecars.reasoning.llm_client import PromptParts

_REF = re.compile(r"#(\d+)")


def _last_question(suffix: str) -> str:
    lines = [line for line in suffix.split("\n") if line.startswith("Q: ")]
    if not lines:
        return ""
    q = lines[-1][3:]
    for prefix in ("Answer the following question by reasoning step-by-step.", "Answer the following question."):
        q = q.replace(prefix, "")
    # Flan-T5 prompts put the question on the line after the prefix.
    if not q.strip():
        idx = suffix.split("\n").index(lines[-1])
        q = suffix.split("\n")[idx + 1]
    return q.strip()


def _resolved_subquestions(entry: dict[str, Any]) -> dict[str, str]:
    answers: dict[str, str] = {}
    resolved: dict[str, str] = {}
    for i, (text, answer) in enumerate(entry["subquestions"], start=1):
        resolved[_REF.sub(lambda m: answers.get(m.group(1), m.group(0)), text)] = answer
        answers[str(i)] = answer
    return resolved


def make_scripted_responder(script: dict[str, dict[str, Any]]) -> Callable[[PromptParts, str], str]:
    def respond(prompt: PromptParts, purpose: str) -> str:
        suffix = prompt.suffix
        if purpose == "decompose":
            question = suffix.rsplit("Question:", 1)[-1].split("\n")[0].strip()
            entry = script.get(question)
            if entry is None:
                return "I cannot decompose this."
            return json.dumps([{"id": i, "question": q} for i, (q, _a) in enumerate(entry["subquestions"], 1)])
        if purpose == "judge":
            requirement = suffix.rsplit("Sub-question:", 1)[-1].split("\n")[0].strip()
            passage = suffix.split("Passage:", 1)[-1].split("Sub-question:", 1)[0]
            for entry in script.values():
                answer = _resolved_subquestions(entry).get(requirement)
                if answer and answer.lower() in passage.lower():
                    sentence = next((s for s in re.split(r"(?<=\.)\s+", passage) if answer.lower() in s.lower()),
                                    answer)
                    return json.dumps({"verdict": "SUPPORTED", "answer": answer,
                                       "evidence": sentence.strip().split("\n")[-1]})
            return json.dumps({"verdict": "NOT_SUPPORTED", "answer": "", "evidence": ""})
        question = _last_question(suffix)
        entry = script.get(question)
        if entry is None:
            return ""
        if purpose == "reason":
            so_far = suffix.rsplit("\nA:", 1)[-1]
            for sentence in entry["cot"]:
                if sentence not in so_far:
                    return sentence + " " + entry["cot"][-1]  # extra text is cut to the first sentence
            return ""
        if purpose == "read":
            context = suffix.rsplit("\nQ:", 1)[0]
            return entry["answer"] if entry["answer"].lower() in context.lower() else "unknown"
        return ""

    return respond
