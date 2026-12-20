from __future__ import annotations

import json
from pathlib import Path

import pytest

from ircot_ecars.datasets.loader import DatasetFormatError, load_raw_dataset
from ircot_ecars.datasets.preprocessing import build_pooled_corpus, clean_text, split_questions
from ircot_ecars.datasets.schemas import QAExample
from ircot_ecars.reasoning.prompts import all_demonstration_qids
from ircot_ecars.utils.caching import SQLiteCache, stable_hash
from ircot_ecars.utils.config import ConfigError, load_config

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------- config
@pytest.mark.parametrize("name", ["default", "ircot_baseline", "ecars", "anthropic", "ollama", "smoke"])
def test_shipped_configs_are_valid(name):
    cfg = load_config(ROOT / "configs" / f"{name}.yaml")
    assert cfg.ircot.max_paragraphs == 15


def test_extends_and_overrides():
    cfg = load_config(ROOT / "configs" / "ecars.yaml", ["ircot.k=4", "ecars.coverage.threshold=0.5"])
    assert cfg.experiment.name == "ecars" and cfg.ircot.k == 4 and cfg.ecars.coverage.threshold == 0.5
    assert cfg.llm.model == "google/flan-t5-large"  # inherited from default.yaml


@pytest.mark.parametrize("override", ["ircot.k=0", "ecars.coverage.threshold=1.5", "llm.provider=gpt9",
                                      "ircot.unknown_key=1", "chunking.overlap=500", "retrieval.bm25.b=2"])
def test_invalid_values_raise(override):
    with pytest.raises(ConfigError):
        load_config(ROOT / "configs" / "default.yaml", [override])


def test_missing_and_malformed_files(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "nope.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("ircot: [1, 2")
    with pytest.raises(ConfigError):
        load_config(bad)
    loop_a, loop_b = tmp_path / "a.yaml", tmp_path / "b.yaml"
    loop_a.write_text("extends: b.yaml\n")
    loop_b.write_text("extends: a.yaml\n")
    with pytest.raises(ConfigError, match="Circular"):
        load_config(loop_a)
    with pytest.raises(ConfigError):
        load_config(None, ["no_equals_sign"])


# ----------------------------------------------------------------- data
HOTPOT_OFFICIAL = [{
    "_id": "x1", "question": "Q1?", "answer": "A1", "type": "bridge", "level": "hard",
    "supporting_facts": [["T1", 0], ["T2", 0]],
    "context": [["T1", ["Sentence one.", " Sentence two."]], ["T2", ["Other."]], ["T3", ["Distractor."]]],
}]
HOTPOT_HF = [{
    "id": "x2", "question": "Q2?", "answer": "A2", "type": "comparison", "level": "easy",
    "supporting_facts": {"title": ["T1"], "sent_id": [0]},
    "context": {"title": ["T1", "T4"], "sentences": [["Sentence one.", " Sentence two."], ["Four."]]},
}]
MUSIQUE = [
    {"id": "m1", "question": "MQ?", "answer": "MA", "answer_aliases": ["ma"], "answerable": True,
     "paragraphs": [{"idx": 0, "title": "P", "paragraph_text": "Text.", "is_supporting": True},
                    {"idx": 1, "title": "D", "paragraph_text": "Dist.", "is_supporting": False}]},
    {"id": "m2", "question": "?", "answer": "", "answerable": False, "paragraphs": []},
]


def test_loaders_official_hf_and_musique(tmp_path):
    p = tmp_path / "h.json"
    p.write_text(json.dumps(HOTPOT_OFFICIAL))
    (ex,) = load_raw_dataset(p, "hotpotqa")
    assert ex.qid == "x1" and ex.supporting_titles == ["T1", "T2"] and len(ex.contexts) == 3
    assert ex.contexts[0].text == "Sentence one. Sentence two."
    p2 = tmp_path / "h2.jsonl"
    p2.write_text(json.dumps(HOTPOT_HF[0]) + "\n")
    (ex2,) = load_raw_dataset(p2, "2wikimultihopqa")
    assert ex2.contexts[0].pid == ex.contexts[0].pid  # same content -> same id across formats
    p3 = tmp_path / "m.jsonl"
    p3.write_text("\n".join(json.dumps(r) for r in MUSIQUE))
    (ex3,) = load_raw_dataset(p3, "musique")  # unanswerable question dropped
    assert ex3.answers == ["MA", "ma"] and ex3.supporting_titles == ["P"]


def test_loader_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw_dataset(tmp_path / "missing.json", "hotpotqa")
    p = tmp_path / "bad.json"
    p.write_text(json.dumps([{"question": "q"}]))
    with pytest.raises(DatasetFormatError):
        load_raw_dataset(p, "hotpotqa")


def test_split_is_disjoint_deterministic_and_excludes_demos():
    examples = [QAExample(f"q{i}", "?", ["a"]) for i in range(50)]
    tune, test = split_questions(examples, 10, 20, seed=1, exclude_qids={"q0", "q1"})
    assert not {e.qid for e in tune} & {e.qid for e in test}
    assert {"q0", "q1"}.isdisjoint({e.qid for e in tune + test})
    again, _ = split_questions(examples, 10, 20, seed=1, exclude_qids={"q0", "q1"})
    assert [e.qid for e in again] == [e.qid for e in tune]
    with pytest.raises(ValueError):
        split_questions(examples, 40, 20, seed=1)


def test_demonstration_qids_cover_all_prompt_sets():
    assert len(all_demonstration_qids("hotpotqa")) == 20  # 20 annotated questions, 3 sets of 15


def test_pooled_corpus_dedups(fixture_questions):
    corpus = build_pooled_corpus([fixture_questions, fixture_questions])
    assert len(corpus) == len({p.pid for p in corpus})


def test_clean_text():
    assert clean_text("  a\u00a0b\x00c\n\nd ") == "a bc d"


def test_cache_roundtrip(tmp_path):
    cache = SQLiteCache(tmp_path)
    key = stable_hash({"b": 1, "a": [1, 2]})
    assert key == stable_hash({"a": [1, 2], "b": 1})
    assert cache.get(key) is None
    cache.set(key, {"x": 1})
    assert SQLiteCache(tmp_path).get(key) == {"x": 1}
