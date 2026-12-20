"""Readers for multi-hop QA datasets and for this project's processed files.

Supported raw formats
---------------------
* ``hotpotqa`` – official JSON (``hotpot_dev_distractor_v1.json``) or the
  Hugging Face parquet export (``hotpotqa/hotpot_qa``, config ``distractor``).
* ``2wikimultihopqa`` – official JSON (``dev.json``), same layout as HotpotQA.
* ``musique`` – official JSONL (``musique_ans_v1.0_dev.jsonl``); only answerable
  questions are kept, as in the paper.
* ``ircot`` – the IRCoT authors' processed JSONL
  (``processed_data/<dataset>/{dev,test}_subsampled.jsonl``).

Every reader yields :class:`QAExample` objects whose ``contexts`` hold the
dataset's own paragraphs; those are pooled into the retrieval corpus.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ircot_ecars.datasets.preprocessing import clean_text, paragraph_id
from ircot_ecars.datasets.schemas import Paragraph, QAExample
from ircot_ecars.utils.logging import read_jsonl

HOTPOTQA_DEV_DISTRACTOR_URL = (
    "https://huggingface.co/datasets/hotpotqa/hotpot_qa/resolve/main/distractor/validation-00000-of-00001.parquet"
)


class DatasetFormatError(ValueError):
    """Raised when a raw file does not have the expected structure."""


def _make_paragraph(title: str, text: str) -> Paragraph:
    title, text = clean_text(title), clean_text(text)
    return Paragraph(pid=paragraph_id(title, text), title=title, text=text)


def _hotpot_like(record: dict[str, Any], dataset: str) -> QAExample:
    """HotpotQA / 2WikiMultihopQA record in either the official or the HF layout."""
    try:
        context = record["context"]
        if isinstance(context, dict):  # Hugging Face struct-of-lists layout
            pairs = list(zip(context["title"], context["sentences"], strict=True))
            sf_titles = list(record["supporting_facts"]["title"])
        else:  # official list of [title, sentences]
            pairs = [(item[0], item[1]) for item in context]
            sf_titles = [item[0] for item in record["supporting_facts"]]
        qid = str(record.get("_id", record.get("id")))
        answer = str(record["answer"])
        question = str(record["question"])
    except (KeyError, TypeError, IndexError, ValueError) as exc:
        raise DatasetFormatError(f"Unexpected {dataset} record layout: {exc}") from exc

    contexts = [_make_paragraph(title, "".join(sentences)) for title, sentences in pairs]
    supporting = list(dict.fromkeys(clean_text(t) for t in sf_titles))
    meta: dict[str, Any] = {k: record[k] for k in ("type", "level") if k in record}
    return QAExample(qid=qid, question=clean_text(question), answers=[answer],
                     supporting_titles=supporting, contexts=contexts, metadata=meta)


def _musique(record: dict[str, Any]) -> QAExample | None:
    if not record.get("answerable", True):
        return None
    try:
        paragraphs = record["paragraphs"]
        contexts = [_make_paragraph(p["title"], p["paragraph_text"]) for p in paragraphs]
        supporting = [clean_text(p["title"]) for p in paragraphs if p.get("is_supporting")]
        answers = [str(record["answer"]), *[str(a) for a in record.get("answer_aliases", [])]]
        return QAExample(qid=str(record["id"]), question=clean_text(record["question"]),
                         answers=list(dict.fromkeys(answers)), supporting_titles=list(dict.fromkeys(supporting)),
                         contexts=contexts)
    except (KeyError, TypeError) as exc:
        raise DatasetFormatError(f"Unexpected MuSiQue record layout: {exc}") from exc


def _ircot_processed(record: dict[str, Any]) -> QAExample:
    try:
        answers: list[str] = []
        for obj in record["answers_objects"]:
            answers.extend(str(s) for s in obj.get("spans", []))
            if obj.get("number"):
                answers.append(str(obj["number"]))
        contexts = [_make_paragraph(c["title"], c["paragraph_text"]) for c in record["contexts"]]
        supporting = [clean_text(c["title"]) for c in record["contexts"] if c.get("is_supporting")]
        return QAExample(qid=str(record["question_id"]), question=clean_text(record["question_text"]),
                         answers=list(dict.fromkeys(answers)), supporting_titles=list(dict.fromkeys(supporting)),
                         contexts=contexts)
    except (KeyError, TypeError) as exc:
        raise DatasetFormatError(f"Unexpected IRCoT processed record layout: {exc}") from exc


def _read_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(path).to_pylist()
    if path.suffix == ".jsonl":
        return read_jsonl(path)
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise DatasetFormatError(f"{path}: expected a JSON list of questions")
    return data


def load_raw_dataset(path: str | Path, fmt: str) -> list[QAExample]:
    """Read a raw dataset file. ``fmt`` is one of hotpotqa, 2wikimultihopqa, musique, ircot."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    records = _read_records(path)
    examples: list[QAExample] = []
    for record in records:
        if fmt in ("hotpotqa", "2wikimultihopqa"):
            examples.append(_hotpot_like(record, fmt))
        elif fmt == "musique":
            example = _musique(record)
            if example is not None:
                examples.append(example)
        elif fmt == "ircot":
            examples.append(_ircot_processed(record))
        else:
            raise ValueError(f"Unknown dataset format: {fmt}")
    examples = [e for e in examples if e.answers and e.answers[0].strip()]
    return examples


# ---------------------------------------------------------------- processed files
def questions_path(dataset_dir: str | Path, split: str) -> Path:
    return Path(dataset_dir) / f"questions_{split}.jsonl"


def corpus_path(dataset_dir: str | Path) -> Path:
    return Path(dataset_dir) / "corpus.jsonl"


def load_questions(dataset_dir: str | Path, split: str, limit: int | None = None) -> list[QAExample]:
    path = questions_path(dataset_dir, split)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run scripts/prepare_data.py first.")
    examples = [QAExample.from_dict(r) for r in read_jsonl(path)]
    return examples[:limit] if limit is not None else examples


def load_corpus(dataset_dir: str | Path) -> list[Paragraph]:
    path = corpus_path(dataset_dir)
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found. Run scripts/prepare_data.py first.")
    return [Paragraph.from_dict(r) for r in read_jsonl(path)]


def iter_corpus(dataset_dir: str | Path) -> Iterator[Paragraph]:
    yield from load_corpus(dataset_dir)
