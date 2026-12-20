"""Per-requirement evidence records.

For each open requirement, the tracker picks the most relevant paragraphs of
the pool that it has not judged yet for that requirement (relevance = lexical
overlap, used *only* to save judge calls), asks the support judge about each,
and stores one :class:`EvidenceRecord` per judgment. A requirement whose text
depends on an earlier answer (``#1``) stays blocked until that answer exists.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ircot_ecars.datasets.schemas import Paragraph
from ircot_ecars.ecars.requirements import Requirement
from ircot_ecars.ecars.support_judge import SupportJudge, SupportVerdict, relevance

SNIPPET_WORDS = 60


@dataclass
class EvidenceRecord:
    requirement_id: str
    requirement_text: str  # resolved text that was judged
    doc_id: str
    title: str
    snippet: str
    retrieval_call: int
    relevance_score: float
    support_score: float
    label: str
    answer: str
    supported: bool
    judge_error: str | None = None
    # Kept for auditing: which judge produced the verdict and its unedited output.
    judge: str = ""
    judge_raw_output: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class RequirementStatus:
    requirement: Requirement
    records: list[EvidenceRecord] = field(default_factory=list)
    judged: set[tuple[str, str]] = field(default_factory=set)  # (resolved text, pid)

    @property
    def best(self) -> EvidenceRecord | None:
        return max(self.records, key=lambda r: (r.support_score, r.relevance_score), default=None)

    @property
    def support_score(self) -> float:
        best = self.best
        return best.support_score if best else 0.0

    @property
    def supported(self) -> bool:
        return any(r.supported for r in self.records)

    @property
    def answer(self) -> str:
        supporting = [r for r in self.records if r.supported and r.answer]
        if not supporting:
            return ""
        return max(supporting, key=lambda r: r.support_score).answer

    def to_dict(self) -> dict[str, Any]:
        return {"rid": self.requirement.rid, "text": self.requirement.text, "supported": self.supported,
                "support_score": self.support_score, "answer": self.answer,
                "supporting_doc_ids": [r.doc_id for r in self.records if r.supported]}


@dataclass
class TrackerUpdate:
    new_records: list[EvidenceRecord]
    newly_supported: list[str]
    judge_calls: int
    verdicts: list[SupportVerdict]

    @property
    def found_meaningful_evidence(self) -> bool:
        return bool(self.newly_supported) or any(r.support_score > 0 for r in self.new_records)


class EvidenceTracker:
    def __init__(self, requirements: Sequence[Requirement], judge: SupportJudge, support_threshold: float = 0.75,
                 judge_top_n: int = 3) -> None:
        if not requirements:
            raise ValueError("EvidenceTracker needs at least one requirement")
        self.statuses = {r.rid: RequirementStatus(r) for r in requirements}
        self.order = [r.rid for r in requirements]
        self.judge = judge
        self.support_threshold = support_threshold
        self.judge_top_n = judge_top_n

    def answers(self) -> dict[str, str]:
        return {rid: s.answer for rid, s in self.statuses.items() if s.supported}

    def resolved_text(self, rid: str) -> str | None:
        return self.statuses[rid].requirement.resolve(self.answers())

    def open_requirements(self) -> list[tuple[str, str]]:
        """(rid, resolved text) for unsupported requirements whose dependencies are answered."""
        out = []
        for rid in self.order:
            status = self.statuses[rid]
            if status.supported:
                continue
            text = self.resolved_text(rid)
            if text is not None:
                out.append((rid, text))
        return out

    def update(self, pool: Sequence[Paragraph], retrieval_call: int) -> TrackerUpdate:
        """Judge unjudged pool paragraphs for every open requirement; repeat while new answers unblock others."""
        new_records: list[EvidenceRecord] = []
        newly_supported: list[str] = []
        verdicts: list[SupportVerdict] = []
        calls = 0
        progressed = True
        while progressed:
            progressed = False
            for rid, text in self.open_requirements():
                status = self.statuses[rid]
                candidates = [p for p in pool if (text, p.pid) not in status.judged]
                ranked = sorted(candidates, key=lambda p: -relevance(text, p))[: self.judge_top_n]
                for para in ranked:
                    status.judged.add((text, para.pid))
                    verdict = self.judge.judge(text, para)
                    calls += 1
                    verdicts.append(verdict)
                    record = EvidenceRecord(
                        requirement_id=rid, requirement_text=text, doc_id=para.pid, title=para.title,
                        snippet=verdict.evidence or " ".join(para.text.split()[:SNIPPET_WORDS]),
                        retrieval_call=retrieval_call, relevance_score=round(relevance(text, para), 4),
                        support_score=verdict.score, label=verdict.label, answer=verdict.answer,
                        supported=verdict.score >= self.support_threshold, judge_error=verdict.error,
                        judge=verdict.judge, judge_raw_output=verdict.raw_output)
                    status.records.append(record)
                    new_records.append(record)
                    if record.supported:
                        newly_supported.append(rid)
                        progressed = True  # a new answer may unblock a dependent requirement
                        break
        return TrackerUpdate(new_records, newly_supported, calls, verdicts)

    def to_dict(self) -> dict[str, Any]:
        return {"requirements": [self.statuses[r].to_dict() for r in self.order],
                "records": [rec.to_dict() for r in self.order for rec in self.statuses[r].records]}
