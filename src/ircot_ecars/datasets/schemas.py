"""Plain data types shared by every component.

``Paragraph`` is the retrieval unit (a Wikipedia paragraph, or a chunk of one).
``QAExample`` is one question with its gold answers and gold supporting titles.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Paragraph:
    pid: str
    title: str
    text: str
    # For chunks: the paragraph this chunk came from (equal to pid otherwise).
    source_pid: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Paragraph:
        return cls(
            pid=str(data["pid"]),
            title=str(data["title"]),
            text=str(data["text"]),
            source_pid=data.get("source_pid"),
        )


@dataclass
class QAExample:
    qid: str
    question: str
    answers: list[str]
    # Titles of gold supporting paragraphs (HotpotQA-style supporting facts).
    supporting_titles: list[str] = field(default_factory=list)
    # The dataset's own context paragraphs (gold + distractors); used to build
    # the pooled corpus, never shown to the systems directly.
    contexts: list[Paragraph] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, include_contexts: bool = False) -> dict[str, Any]:
        data: dict[str, Any] = {
            "qid": self.qid,
            "question": self.question,
            "answers": list(self.answers),
            "supporting_titles": list(self.supporting_titles),
            "metadata": dict(self.metadata),
        }
        if include_contexts:
            data["contexts"] = [p.to_dict() for p in self.contexts]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QAExample:
        answers = data.get("answers")
        if not answers:
            raise ValueError(f"Question {data.get('qid')!r} has no gold answers")
        return cls(
            qid=str(data["qid"]),
            question=str(data["question"]),
            answers=[str(a) for a in answers],
            supporting_titles=[str(t) for t in data.get("supporting_titles", [])],
            contexts=[Paragraph.from_dict(p) for p in data.get("contexts", [])],
            metadata=dict(data.get("metadata", {})),
        )
