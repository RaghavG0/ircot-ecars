"""Build the compared systems from one config and run them over a question split.

Systems
-------
* ``oner``   – one-shot RAG (question as the only query) + reader.
* ``ircot``  – IRCoT with the paper's stopping rule.
* ``ircot_fixed`` – IRCoT with a fixed retrieval budget (``ircot.max_retrieval_calls``).
* ``ecars``  – IRCoT + ECARS.

All systems share the retriever, LLM client, prompts and reader, so differences
come from the retrieval/stopping strategy only. Runs append to
``predictions.jsonl`` and skip questions already present, so an interrupted run
(e.g. on Colab) resumes where it stopped.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ircot_ecars.datasets.loader import load_corpus, load_questions
from ircot_ecars.datasets.preprocessing import chunk_paragraphs
from ircot_ecars.datasets.schemas import Paragraph, QAExample
from ircot_ecars.ecars.ecars_pipeline import ecars_policy_factory
from ircot_ecars.ecars.requirements import (
    LLMRequirementExtractor,
    QuestionAsRequirement,
    RequirementExtractor,
)
from ircot_ecars.ecars.support_judge import ExtractiveQAJudge, LLMSupportJudge, SupportJudge
from ircot_ecars.evaluation.evaluator import evaluate_records, write_outputs
from ircot_ecars.pipeline.baseline_rag import BaselineRAGPipeline
from ircot_ecars.pipeline.ircot import IRCoTPipeline
from ircot_ecars.reasoning.llm_client import LLMClient, LLMQuotaError, build_llm
from ircot_ecars.reasoning.prompts import PromptBuilder
from ircot_ecars.reasoning.reasoning_step import AnswerGenerator, ReasoningStepGenerator
from ircot_ecars.retrieval.base import Retriever
from ircot_ecars.retrieval.factory import build_retriever
from ircot_ecars.utils.config import Config
from ircot_ecars.utils.logging import append_jsonl, get_logger, read_jsonl

logger = get_logger(__name__)

SYSTEMS = ("oner", "ircot", "ircot_fixed", "ecars")


@dataclass
class Components:
    config: Config
    corpus: list[Paragraph]
    retriever: Retriever
    llm: LLMClient
    prompts: PromptBuilder

    @property
    def paragraph_texts(self) -> dict[str, str]:
        return {p.pid: p.text for p in self.corpus}


def index_dir_for(config: Config) -> Path:
    r = config.retrieval
    tag = r.method if r.method == "bm25" else f"{r.method}-{r.dense.model_name.replace('/', '_')}"
    if config.chunking.enabled:
        tag += f"-chunk{config.chunking.chunk_size}o{config.chunking.overlap}"
    return Path(r.index_dir) / config.data.dataset / tag


def load_retrieval_corpus(config: Config) -> list[Paragraph]:
    corpus = load_corpus(config.data.dataset_dir)
    if config.chunking.enabled:
        corpus = chunk_paragraphs(corpus, config.chunking.chunk_size, config.chunking.overlap)
    return corpus


def build_components(config: Config, llm: LLMClient | None = None, retriever: Retriever | None = None,
                     corpus: list[Paragraph] | None = None) -> Components:
    corpus = corpus if corpus is not None else load_retrieval_corpus(config)
    retriever = retriever or build_retriever(config.retrieval, corpus, index_dir_for(config))
    llm = llm or build_llm(config.llm)
    prompts = PromptBuilder(config.data.dataset, config.prompts.model_family, config.prompts.distractor_count,
                            config.prompts.prompt_set, config.prompts.reader, config.prompts.max_para_words,
                            chat=config.llm.provider in ("anthropic", "gemini", "openai_compatible"))
    return Components(config, corpus, retriever, llm, prompts)


def make_judge(config: Config, llm: LLMClient) -> SupportJudge:
    if config.ecars.judge == "llm":
        return LLMSupportJudge(llm, config.prompts.max_para_words)
    return ExtractiveQAJudge(config.ecars.judge_model, max_para_words=config.prompts.max_para_words)


def make_extractor(config: Config, llm: LLMClient) -> RequirementExtractor:
    if config.ecars.requirement_extractor == "llm":
        return LLMRequirementExtractor(llm, config.ecars.max_requirements)
    return QuestionAsRequirement()


def build_pipeline(system: str, components: Components, judge: SupportJudge | None = None,
                   extractor: RequirementExtractor | None = None,
                   config: Config | None = None) -> BaselineRAGPipeline | IRCoTPipeline:
    """Wire one system. ``config`` (default: the components' config) supplies the per-run
    settings such as the retrieval budget or the ECARS threshold; the components (retriever,
    LLM, prompts) can be shared across runs that differ only in those settings."""
    cfg = config or components.config
    reader = AnswerGenerator(components.llm, components.prompts, cfg.ircot.answer_regex)
    if system == "oner":
        return BaselineRAGPipeline(components.retriever, reader, cfg.baseline_rag.k, cfg.ircot)
    reasoner = ReasoningStepGenerator(components.llm, components.prompts, cfg.ircot.answer_regex)
    if system == "ircot":
        ircot_cfg = cfg.ircot.model_copy(update={"max_retrieval_calls": None})
        return IRCoTPipeline(components.retriever, reasoner, reader, ircot_cfg, system_name="ircot")
    if system == "ircot_fixed":
        if cfg.ircot.max_retrieval_calls is None:
            raise ValueError("ircot_fixed needs ircot.max_retrieval_calls to be set")
        return IRCoTPipeline(components.retriever, reasoner, reader, cfg.ircot,
                             system_name=f"ircot_fixed{cfg.ircot.max_retrieval_calls}")
    if system == "ecars":
        factory = ecars_policy_factory(extractor or make_extractor(cfg, components.llm),
                                       judge or make_judge(cfg, components.llm), cfg.ecars,
                                       cfg.ircot.max_reasoning_steps)
        ircot_cfg = cfg.ircot.model_copy(update={"max_retrieval_calls": None})
        return IRCoTPipeline(components.retriever, reasoner, reader, ircot_cfg, policy_factory=factory,
                             system_name="ecars")
    raise ValueError(f"Unknown system {system!r}; choose from {SYSTEMS}")


def run_name(config: Config, system: str, split: str) -> str:
    name = system
    if system == "ircot_fixed":
        name += str(config.ircot.max_retrieval_calls)
    if system == "ecars":
        e = config.ecars
        name += f"_{e.coverage.aggregation}{e.coverage.threshold:g}_{e.judge}"
        if e.override_cot_exit:
            name += "_override"
    return f"{config.experiment.name}/{config.data.dataset}/{split}/{name}"


def run_system(config: Config, system: str, split: str = "tune", limit: int | None = None,
               components: Components | None = None, examples: Sequence[QAExample] | None = None,
               output_root: str | Path | None = None, judge: SupportJudge | None = None,
               extractor: RequirementExtractor | None = None) -> dict[str, Any]:
    """Run one system over a split, write predictions + metrics, return the aggregate metrics."""
    components = components or build_components(config)
    examples = list(examples) if examples is not None else load_questions(config.data.dataset_dir, split, limit)
    pipeline = build_pipeline(system, components, judge, extractor, config=config)
    out_dir = Path(output_root or config.experiment.output_dir) / run_name(config, system, split)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(yaml.safe_dump(config.model_dump(), sort_keys=False))
    pred_path = out_dir / "predictions.jsonl"
    done = {r["qid"] for r in read_jsonl(pred_path)} if pred_path.is_file() else set()
    todo = [e for e in examples if e.qid not in done]
    logger.info("%s: %d questions (%d already done)", run_name(config, system, split), len(examples), len(done))
    start = time.perf_counter()
    for i, example in enumerate(todo, 1):
        try:
            state = pipeline.run(example)
        except LLMQuotaError:
            logger.error("Stopped: LLM quota used up after %d of %d questions. Finished questions are saved in "
                         "%s; rerun the same command later to resume.", i - 1, len(todo), pred_path)
            raise
        append_jsonl(pred_path, state.to_record())
        if i % 10 == 0 or i == len(todo):
            logger.info("  %d/%d done (%.1fs)", i, len(todo), time.perf_counter() - start)
    wanted = {e.qid for e in examples}
    records = [r for r in read_jsonl(pred_path) if r["qid"] in wanted]
    aggregate, rows = evaluate_records(records, examples, components.paragraph_texts, config.llm.pricing)
    aggregate["run"] = run_name(config, system, split)
    aggregate["split"] = split
    aggregate["llm"] = {"provider": config.llm.provider, "model": config.llm.model}
    write_outputs(out_dir, aggregate, rows)
    logger.info("%s: EM %.3f F1 %.3f recall %.3f calls %.2f", aggregate["run"], aggregate["answer"]["em"],
                aggregate["answer"]["f1"], aggregate["retrieval"]["set_recall"],
                aggregate["efficiency"]["avg_retrieval_calls"])
    return aggregate


def summarise_runs(root: str | Path) -> list[dict[str, Any]]:
    """Flatten every metrics.json under ``root`` into rows for a comparison table."""
    rows = []
    for path in sorted(Path(root).rglob("metrics.json")):
        m = json.loads(path.read_text())
        if not m.get("n"):
            continue
        eff = m.get("efficiency", {})
        rows.append({
            "run": m.get("run", str(path.parent)), "split": m.get("split"), "system": m.get("system"), "n": m["n"],
            "em": m["answer"]["em"], "f1": m["answer"]["f1"], "set_recall": m["retrieval"]["set_recall"],
            "answer_in_pool": m["retrieval"].get("answer_in_pool"),
            "avg_retrieval_calls": eff.get("avg_retrieval_calls"), "avg_llm_calls": eff.get("avg_llm_calls"),
            "avg_input_tokens": eff.get("avg_input_tokens"), "avg_output_tokens": eff.get("avg_output_tokens"),
            "avg_latency_s": eff.get("avg_latency_s"), "avg_retrieved_docs": eff.get("avg_retrieved_docs"),
            "avg_cost_usd": eff.get("avg_cost_usd"),
        })
    return rows
