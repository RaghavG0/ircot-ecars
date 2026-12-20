"""Regenerate the synthetic smoke-test fixtures (fictional entities, no real data).

    python tests/fixtures/make_fixtures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from ircot_ecars.datasets.preprocessing import paragraph_id  # noqa: E402
from ircot_ecars.datasets.schemas import Paragraph, QAExample  # noqa: E402
from ircot_ecars.utils.logging import write_jsonl  # noqa: E402

PARAS = {
    "Glimmerwick Press": "Glimmerwick Press is a small publishing house founded by Orla Venn in 1902 in the town of Dunmore.",
    "Orla Venn": "Orla Venn was a printer and essayist. Orla Venn was born on 14 March 1871 in Kessel.",
    "Dunmore": "Dunmore is a market town on the northern coast, known for its paper mills and a weekly fish market.",
    "Kessel Abbey": "Kessel Abbey is a ruined abbey near Kessel. It was abandoned in the sixteenth century.",
    "Venn Lighthouse": "Venn Lighthouse stands on a rocky island and has guided ships since 1888.",
    "Tarrow River": "The Tarrow River is a river in Norvale. It flows into Lake Imber.",
    "Sellin River": "The Sellin River is a river in Ostria that rises in the Haldor Mountains.",
    "Tarrow Bridge": "Tarrow Bridge is a stone bridge built in 1790 over a narrow gorge.",
    "Ostria": "Ostria is a landlocked country with a population of four million.",
    "Lantern Tide": "Lantern Tide is a three-act opera composed by Mirela Haskin and first staged in 1958.",
    "Mirela Haskin": "Mirela Haskin was a composer and a cellist who played the cello in the Esk Quartet.",
    "Haskin Hall": "Haskin Hall is a concert venue that opened in 1974 and seats eight hundred people.",
    "Tomas Krell": "Tomas Krell is a historian and professor at the University of Esk.",
    "University of Esk": "The University of Esk is a public research university located in the city of Vardholm.",
    "Esk Quartet": "The Esk Quartet is a string quartet founded in 1949 that tours every summer.",
}

QUESTIONS = [
    ("tune", "fx1", "When was the founder of Glimmerwick Press born?", ["14 March 1871"],
     ["Glimmerwick Press", "Orla Venn"], ["Dunmore", "Kessel Abbey", "Venn Lighthouse"]),
    ("tune", "fx2", "Are the Tarrow River and the Sellin River in the same country?", ["no"],
     ["Tarrow River", "Sellin River"], ["Tarrow Bridge", "Ostria"]),
    ("tune", "fx3", "Which instrument did the composer of the opera Lantern Tide play?", ["cello"],
     ["Lantern Tide", "Mirela Haskin"], ["Haskin Hall", "Esk Quartet"]),
    ("test", "fx4", "What city hosts the university that employs Tomas Krell?", ["Vardholm"],
     ["Tomas Krell", "University of Esk"], ["Esk Quartet"]),
]

# What the scripted LLM "says" for each question: CoT sentences, sub-questions and their answers.
SCRIPT = {
    "When was the founder of Glimmerwick Press born?": {
        "cot": ["Glimmerwick Press was founded by Orla Venn.", "Orla Venn was born on 14 March 1871.",
                "So the answer is: 14 March 1871."],
        "subquestions": [["Who founded Glimmerwick Press?", "Orla Venn"], ["When was #1 born?", "14 March 1871"]],
        "answer": "14 March 1871",
    },
    "Are the Tarrow River and the Sellin River in the same country?": {
        "cot": ["The Tarrow River is in Norvale.", "The Sellin River is in Ostria.",
                "Thus, they are not in the same country.", "So the answer is: no."],
        "subquestions": [["In which country is the Tarrow River?", "Norvale"],
                         ["In which country is the Sellin River?", "Ostria"]],
        "answer": "no",
    },
    "Which instrument did the composer of the opera Lantern Tide play?": {
        "cot": ["Lantern Tide was composed by Mirela Haskin.", "Mirela Haskin played the cello.",
                "So the answer is: cello."],
        "subquestions": [["Who composed the opera Lantern Tide?", "Mirela Haskin"],
                         ["Which instrument did #1 play?", "cello"]],
        "answer": "cello",
    },
    "What city hosts the university that employs Tomas Krell?": {
        "cot": ["Tomas Krell is a professor at the University of Esk.",
                "The University of Esk is located in Vardholm.", "So the answer is: Vardholm."],
        "subquestions": [["Which university employs Tomas Krell?", "University of Esk"],
                         ["In which city is #1 located?", "Vardholm"]],
        "answer": "Vardholm",
    },
}


def main() -> None:
    out = ROOT / "tests" / "fixtures" / "processed" / "hotpotqa"
    paragraphs = {t: Paragraph(paragraph_id(t, x), t, x) for t, x in PARAS.items()}
    splits: dict[str, list[QAExample]] = {"tune": [], "test": []}
    for split, qid, question, answers, gold, distractors in QUESTIONS:
        contexts = [paragraphs[t] for t in gold + distractors]
        splits[split].append(QAExample(qid, question, answers, gold, contexts))
    for split, examples in splits.items():
        write_jsonl(out / f"questions_{split}.jsonl", (e.to_dict() for e in examples))
    write_jsonl(out / "corpus.jsonl", (paragraphs[t].to_dict() for t in sorted(paragraphs)))
    (ROOT / "tests" / "fixtures" / "mock_script.json").write_text(json.dumps(SCRIPT, indent=2))
    print(f"wrote fixtures to {out}")


if __name__ == "__main__":
    main()
