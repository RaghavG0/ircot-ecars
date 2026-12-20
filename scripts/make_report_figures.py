#!/usr/bin/env python
"""Draw the figures used in docs/results_report.md from a results folder.

Reads <root>/<dataset>/{tune,test}/<run>/metrics.json (and per_question.csv for the
question-type breakdown) and writes PNGs. Plots only what is on disk.

    python scripts/make_report_figures.py --root results/published/flan-t5-large_t4 --out docs/figures
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ircot_ecars.datasets.loader import load_questions  # noqa: E402

COLORS = {"oner": "#257de0", "ircot": "#f47230", "ecars": "#00b894", "ircot_fixed": "#666666"}
LABELS = {
    "oner": "One-shot RAG (K=15)",
    "ircot": "IRCoT",
    "ecars": "IRCoT + ECARS",
    "ircot_fixed": "IRCoT, fixed retrieval budget",
}
PURPOSE_COLORS = {"reason": "#257de0", "read": "#f47230", "decompose": "#00b894", "judge": "#f2a600"}
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "axes.edgecolor": "#999999",
        "axes.labelcolor": "#191919",
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "lines.linewidth": 2,
        "font.size": 10,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def family(name: str) -> str:
    if name.startswith("ircot_fixed"):
        return "ircot_fixed"
    return "ecars" if name.startswith("ecars") else name


def load_split(root: Path, split: str) -> dict[str, dict]:
    runs = {}
    for path in sorted((root / split).glob("*/metrics.json")):
        runs[path.parent.name] = json.loads(path.read_text())
    return runs


def short(name: str) -> str:
    return (
        name.removeprefix("ecars_")
        .removesuffix("_extractive_qa")
        .replace("soft_mean", "soft-mean ")
        .replace("fraction", "fraction ")
    )


def quality_vs_calls(runs: dict[str, dict], split: str, ax: plt.Axes) -> None:
    fixed = sorted(
        (int(n.removeprefix("ircot_fixed")), m) for n, m in runs.items() if family(n) == "ircot_fixed"
    )
    if fixed:
        ax.plot(
            [m["efficiency"]["avg_retrieval_calls"] for _, m in fixed],
            [100 * m["answer"]["f1"] for _, m in fixed],
            "-o",
            color=COLORS["ircot_fixed"],
            markersize=5,
            label=LABELS["ircot_fixed"],
            zorder=2,
        )
        b, m = fixed[0]
        ax.annotate(
            f"budget {b}",
            (m["efficiency"]["avg_retrieval_calls"], 100 * m["answer"]["f1"]),
            textcoords="offset points",
            xytext=(6, -4),
            fontsize=8,
            color="#666666",
        )
    for fam, marker in (("oner", "s"), ("ircot", "D"), ("ecars", "o")):
        pts = [(n, m) for n, m in runs.items() if family(n) == fam]
        if not pts:
            continue
        ax.scatter(
            [m["efficiency"]["avg_retrieval_calls"] for _, m in pts],
            [100 * m["answer"]["f1"] for _, m in pts],
            s=70,
            marker=marker,
            color=COLORS[fam],
            edgecolor="white",
            linewidth=1.5,
            zorder=3,
            label=LABELS[fam],
        )
    ax.set(xlabel="Average retrieval calls per question", ylabel="Answer F1 (%)", title=split)
    if len(fixed) > 1:
        top = fixed[-1][1]
        ax.annotate(
            "budgets 2-8, IRCoT and the chosen\nECARS setting all sit here",
            (top["efficiency"]["avg_retrieval_calls"], 100 * top["answer"]["f1"]),
            textcoords="offset points",
            xytext=(-12, -34),
            ha="right",
            fontsize=7.5,
            color="#666666",
            arrowprops={"arrowstyle": "-", "color": "#999999", "lw": 0.8},
        )


def figure_quality(root: Path, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, split in zip(axes, ("tune", "test"), strict=True):
        runs = load_split(root, split)
        quality_vs_calls(runs, f"{split.capitalize()} split ({next(iter(runs.values()))['n']} questions)", ax)
        if split == "tune":
            ecars = [(n, m) for n, m in runs.items() if family(n) == "ecars"]
            seen: dict[tuple[float, float], list[str]] = {}
            for n, m in ecars:
                seen.setdefault((m["efficiency"]["avg_retrieval_calls"], 100 * m["answer"]["f1"]), []).append(
                    short(n)
                )
            for (x, y), names in seen.items():
                if "soft-mean 1" in names:
                    continue  # coincides with IRCoT; covered by the shared note
                ax.annotate(
                    ", ".join(sorted(names)),
                    (x, y),
                    textcoords="offset points",
                    xytext=(-6, 8),
                    fontsize=7,
                    ha="right",
                    color="#191919",
                )
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Answer F1 against retrieval calls (Flan-T5-large, HotpotQA, pooled corpus)", fontsize=11)
    fig.savefig(out / "f1_vs_retrieval_calls.png")
    plt.close(fig)


def figure_cost(root: Path, out: Path) -> None:
    runs = load_split(root, "test")
    order = [n for n in ("oner", "ircot_fixed1", "ircot_fixed2", "ircot") if n in runs]
    order += sorted(n for n in runs if family(n) == "ecars")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.6))
    labels = [short(n) if family(n) == "ecars" else n for n in order]
    left = [0.0] * len(order)
    for purpose, color in PURPOSE_COLORS.items():
        vals = [runs[n]["efficiency"]["avg_llm_calls_by_purpose"].get(purpose, 0.0) for n in order]
        if any(vals):
            ax1.barh(labels, vals, left=left, color=color, edgecolor="white", linewidth=2, label=purpose)
            left = [a + b for a, b in zip(left, vals, strict=True)]
    ax1.invert_yaxis()
    ax1.set_xlabel("Average LLM calls per question (test)")
    ax1.grid(axis="y", visible=False)
    ax1.legend(frameon=False, fontsize=8, ncols=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    tokens = [runs[n]["efficiency"]["avg_input_tokens"] / 1000 for n in order]
    ax2.barh(labels, tokens, color="#999999", edgecolor="white", linewidth=2)
    for y, v in enumerate(tokens):
        ax2.text(v + 0.2, y, f"{v:.1f}k", va="center", fontsize=8, color="#191919")
    ax2.invert_yaxis()
    ax2.set_xlabel("Average LLM input tokens per question (test)")
    ax2.grid(axis="y", visible=False)
    fig.savefig(out / "llm_cost.png")
    plt.close(fig)


def figure_types(root: Path, out: Path, dataset_dir: Path) -> None:
    examples = {e.qid: e for e in load_questions(dataset_dir, "test", None)}
    rows = {}
    for run in ("oner", "ircot"):
        with (root / "test" / run / "per_question.csv").open() as handle:
            rows[run] = {r["qid"]: r for r in csv.DictReader(handle)}
    types = sorted({str(e.metadata.get("type", "?")) for e in examples.values()})
    fig, ax = plt.subplots(figsize=(6, 3.4))
    width = 0.38
    for k, run in enumerate(("oner", "ircot")):
        vals = []
        for t in types:
            qids = [q for q, e in examples.items() if e.metadata.get("type") == t and q in rows[run]]
            vals.append(100 * sum(float(rows[run][q]["f1"]) for q in qids) / len(qids))
        xs = [i + (k - 0.5) * width for i in range(len(types))]
        ax.bar(xs, vals, width=width - 0.04, color=COLORS[run], label=LABELS[run])
        for x, v in zip(xs, vals, strict=True):
            ax.text(x, v + 0.8, f"{v:.1f}", ha="center", fontsize=8, color="#191919")
    counts = [sum(1 for e in examples.values() if e.metadata.get("type") == t) for t in types]
    ax.set_xticks(range(len(types)), [f"{t} (n={c})" for t, c in zip(types, counts, strict=True)])
    ax.set_ylabel("Answer F1 (%)")
    ax.set_title("Test F1 by HotpotQA question type", pad=26)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8, ncols=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.savefig(out / "f1_by_question_type.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="Folder holding <dataset>/{tune,test}/<run>/"
    )
    parser.add_argument("--dataset", default="hotpotqa")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path("data/processed/hotpotqa"),
        help="Processed questions, for the question-type breakdown.",
    )
    parser.add_argument("--out", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    root = args.root / args.dataset
    if not (root / "test").is_dir() or not (root / "tune").is_dir():
        raise SystemExit(f"No tune/test results under {root}")
    args.out.mkdir(parents=True, exist_ok=True)
    figure_quality(root, args.out)
    figure_cost(root, args.out)
    if (args.dataset_dir / "questions_test.jsonl").is_file():
        figure_types(root, args.out, args.dataset_dir)
    print(f"Figures written to {args.out}")


if __name__ == "__main__":
    main()
