"""Support judges: does a paragraph *state* the answer to a requirement?

This is deliberately not a similarity score. Lexical or embedding similarity
only selects which paragraphs are worth judging (``relevance``); the support
decision comes from one of:

* :class:`LLMSupportJudge` – an LLM reads the passage and returns a JSON verdict
  (SUPPORTED / PARTIAL / NOT_SUPPORTED), the answer and an exact quote. The quote
  must occur in the passage, otherwise the verdict is downgraded (guards against
  the judge answering from its own knowledge). Raw output is kept for audit.
* :class:`ExtractiveQAJudge` – a SQuAD 2.0 extractive QA model; the support score
  is the model's probability that the best span answers the question rather than
  "no answer". Local and cheap, but weaker on paraphrased facts.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from importlib import resources
from typing import Any, Protocol

from rapidfuzz import fuzz

from ircot_ecars.datasets.schemas import Paragraph
from ircot_ecars.reasoning.llm_client import LLMClient, LLMError, LLMQuotaError, LLMResponse, PromptParts
from ircot_ecars.retrieval.base import tokenize

VERDICT_SCORES = {"SUPPORTED": 1.0, "PARTIAL": 0.5, "NOT_SUPPORTED": 0.0}


@dataclass
class SupportVerdict:
    score: float  # 0..1 support strength
    label: str
    answer: str
    evidence: str
    judge: str
    raw_output: str = ""
    error: str | None = None
    response: LLMResponse | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"score": self.score, "label": self.label, "answer": self.answer, "evidence": self.evidence,
                "judge": self.judge, "raw_output": self.raw_output, "error": self.error}


class SupportJudge(Protocol):
    name: str

    def judge(self, requirement: str, paragraph: Paragraph) -> SupportVerdict: ...


def relevance(requirement: str, paragraph: Paragraph) -> float:
    """Share of the requirement's content words found in the paragraph (title + text). Ranking only."""
    req = Counter(tokenize(requirement, remove_stopwords=True))
    if not req:
        return 0.0
    para = set(tokenize(f"{paragraph.title} {paragraph.text}", remove_stopwords=True))
    return sum(c for t, c in req.items() if t in para) / sum(req.values())


def quote_in_passage(quote: str, passage: str, threshold: float = 85.0) -> bool:
    quote, passage = quote.strip().lower(), passage.lower()
    if not quote:
        return False
    return quote in passage or fuzz.partial_ratio(quote, passage) >= threshold


def parse_verdict(raw: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        raise ValueError("no JSON object in judge output")
    data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("judge output is not an object")
    label = str(data.get("verdict", "")).strip().upper().replace(" ", "_")
    if label not in VERDICT_SCORES:
        raise ValueError(f"unknown verdict {label!r}")
    return {"label": label, "answer": str(data.get("answer", "") or ""), "evidence": str(data.get("evidence", "") or "")}


class LLMSupportJudge:
    name = "llm"

    def __init__(self, llm: LLMClient, max_para_words: int = 350, max_new_tokens: int = 200) -> None:
        self.llm = llm
        self.max_para_words = max_para_words
        self.max_new_tokens = max_new_tokens
        self.template = resources.files("ircot_ecars").joinpath(
            "resources", "ecars_prompts", "judge.txt").read_text(encoding="utf-8")

    def judge(self, requirement: str, paragraph: Paragraph) -> SupportVerdict:
        text = " ".join(paragraph.text.split(" ")[: self.max_para_words])
        prompt_text = (self.template.replace("{title}", paragraph.title).replace("{text}", text)
                       .replace("{requirement}", requirement))
        prompt = PromptParts(prefix="", suffix=prompt_text, instruction="Output only the JSON object.")
        try:
            response = self.llm.complete(prompt, purpose="judge", max_new_tokens=self.max_new_tokens)
        except LLMQuotaError:
            raise  # a used-up quota must end the run, not be recorded as an empty answer
        except LLMError as exc:
            return SupportVerdict(0.0, "ERROR", "", "", self.name, error=f"llm_error: {exc}")
        try:
            parsed = parse_verdict(response.text)
        except (ValueError, json.JSONDecodeError) as exc:
            return SupportVerdict(0.0, "UNPARSEABLE", "", "", self.name, raw_output=response.text,
                                  error=f"parse_error: {exc}", response=response)
        label = parsed["label"]
        if label != "NOT_SUPPORTED" and not quote_in_passage(parsed["evidence"], f"{paragraph.title} {text}"):
            # A verdict without a verifiable quote is not trusted as full support.
            label = "PARTIAL" if label == "SUPPORTED" else "NOT_SUPPORTED"
        return SupportVerdict(VERDICT_SCORES[label], label, parsed["answer"], parsed["evidence"], self.name,
                              raw_output=response.text, response=response)


class ExtractiveQAJudge:
    """SQuAD 2.0 model (default ``deepset/roberta-base-squad2``) as an answerability signal.

    Implemented directly on ``AutoModelForQuestionAnswering`` because transformers 5
    removed the ``question-answering`` pipeline. The score is the probability of the
    best answer span (start prob x end prob, as the old pipeline computed it); the
    question counts as unanswerable when the null span (the first token) scores higher.
    """

    name = "extractive_qa"

    def __init__(self, model_name: str = "deepset/roberta-base-squad2", device: str | None = None,
                 max_para_words: int = 350, max_answer_tokens: int = 30, max_length: int = 384) -> None:
        try:
            import torch
            from transformers import AutoModelForQuestionAnswering, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ImportError("judge extractive_qa needs `pip install transformers torch`.") from exc
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        model: Any = AutoModelForQuestionAnswering.from_pretrained(model_name)
        self.model = model.to(self.device).eval()
        self.model_name = model_name
        self.max_para_words = max_para_words
        self.max_answer_tokens = max_answer_tokens
        self.max_length = max_length

    def best_span(self, question: str, context: str) -> tuple[str, float, float]:
        """Return (answer, span probability, null probability) for one question/context pair."""
        torch = self._torch
        enc = self.tokenizer(question, context, truncation="only_second", max_length=self.max_length,
                             return_offsets_mapping=True, return_tensors="pt")
        offsets = enc.pop("offset_mapping")[0].tolist()
        context_mask = [sid == 1 for sid in enc.sequence_ids(0)]
        with torch.inference_mode():
            out = self.model(**{k: v.to(self.device) for k, v in enc.items()})
        start = torch.softmax(out.start_logits[0], dim=-1).cpu()
        end = torch.softmax(out.end_logits[0], dim=-1).cpu()
        null_prob = float(start[0] * end[0])
        idx = [i for i, in_ctx in enumerate(context_mask) if in_ctx]
        best, best_ij = 0.0, None
        for i in idx:
            for j in idx:
                if i <= j < i + self.max_answer_tokens:
                    prob = float(start[i] * end[j])
                    if prob > best:
                        best, best_ij = prob, (i, j)
        if best_ij is None:
            return "", 0.0, null_prob
        i, j = best_ij
        return context[offsets[i][0]: offsets[j][1]].strip(), best, null_prob

    def judge(self, requirement: str, paragraph: Paragraph) -> SupportVerdict:
        context = f"{paragraph.title}. " + " ".join(paragraph.text.split(" ")[: self.max_para_words])
        try:
            answer, span_prob, null_prob = self.best_span(requirement, context)
        except Exception as exc:  # model/tokenizer failures should not end the run
            return SupportVerdict(0.0, "ERROR", "", "", self.name, error=f"{type(exc).__name__}: {exc}")
        raw = json.dumps({"answer": answer, "span_prob": round(span_prob, 4), "null_prob": round(null_prob, 4)})
        if not answer or null_prob >= span_prob:
            return SupportVerdict(0.0, "NOT_SUPPORTED", "", "", self.name, raw_output=raw)
        label = "SUPPORTED" if span_prob >= 0.5 else ("PARTIAL" if span_prob > 0.1 else "NOT_SUPPORTED")
        return SupportVerdict(span_prob, label, answer, answer, self.name, raw_output=raw)
