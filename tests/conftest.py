from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ircot_ecars.datasets.loader import load_corpus, load_questions  # noqa: E402
from ircot_ecars.datasets.preprocessing import paragraph_id  # noqa: E402
from ircot_ecars.datasets.schemas import Paragraph  # noqa: E402

FIXTURES = ROOT / "tests" / "fixtures"


def make_para(title: str, text: str) -> Paragraph:
    return Paragraph(paragraph_id(title, text), title, text)


@pytest.fixture
def toy_corpus() -> list[Paragraph]:
    return [
        make_para("Paris", "Paris is the capital and largest city of France."),
        make_para("Berlin", "Berlin is the capital of Germany and its largest city."),
        make_para("France", "France is a country in Western Europe. Its capital is Paris."),
        make_para("Eiffel Tower", "The Eiffel Tower is a wrought-iron lattice tower in Paris, France."),
        make_para("Rhine", "The Rhine is a river that flows through Switzerland, Germany and the Netherlands."),
        make_para("Python (language)", "Python is a programming language created by Guido van Rossum."),
    ]


@pytest.fixture
def fixture_dir() -> Path:
    return FIXTURES / "processed" / "hotpotqa"


@pytest.fixture
def fixture_corpus(fixture_dir):
    return load_corpus(fixture_dir)


@pytest.fixture
def fixture_questions(fixture_dir):
    return load_questions(fixture_dir, "tune") + load_questions(fixture_dir, "test")


@pytest.fixture
def mock_script() -> dict:
    return json.loads((FIXTURES / "mock_script.json").read_text())
