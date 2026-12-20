"""Typed experiment configuration.

Configs are YAML files. A config may name a parent with ``extends: <file>``;
the parent is loaded first and the child is deep-merged on top. Every field is
validated by pydantic, so a typo or an out-of-range value fails loudly with
:class:`ConfigError` instead of silently using a default.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class ConfigError(ValueError):
    """Raised when a configuration file is missing, malformed or invalid."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class ExperimentConfig(_Strict):
    name: str = "default"
    seed: int = 13370
    output_dir: str = "results/runs"


class DataConfig(_Strict):
    dataset: Literal["hotpotqa", "2wikimultihopqa", "musique"] = "hotpotqa"
    processed_dir: str = "data/processed"
    tune_questions: int = Field(default=100, ge=0)
    test_questions: int = Field(default=500, ge=0)
    # Extra questions whose context paragraphs are pooled into the corpus (as
    # distractors only; they are never evaluated).
    extra_corpus_questions: int = Field(default=2000, ge=0)

    @property
    def dataset_dir(self) -> Path:
        return Path(self.processed_dir) / self.dataset


class ChunkingConfig(_Strict):
    enabled: bool = False  # the paper indexes whole paragraphs
    chunk_size: int = Field(default=200, gt=0, description="words per chunk")
    overlap: int = Field(default=50, ge=0, description="words shared by consecutive chunks")

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> ChunkingConfig:
        if self.overlap >= self.chunk_size:
            raise ValueError("chunking.overlap must be smaller than chunking.chunk_size")
        return self


class BM25Config(_Strict):
    k1: float = Field(default=1.2, gt=0)
    b: float = Field(default=0.75, ge=0, le=1)
    remove_stopwords: bool = False


class DenseConfig(_Strict):
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = Field(default=64, gt=0)
    device: str | None = None


class HybridConfig(_Strict):
    fusion: Literal["rrf", "weighted"] = "rrf"
    rrf_k: int = Field(default=60, gt=0)
    bm25_weight: float = Field(default=0.5, ge=0, le=1)
    candidates_per_retriever: int = Field(default=50, gt=0)


class RerankerConfig(_Strict):
    enabled: bool = False
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    candidates: int = Field(default=50, gt=0, description="first-stage hits passed to the reranker")
    batch_size: int = Field(default=32, gt=0)


class RetrievalConfig(_Strict):
    method: Literal["bm25", "dense", "hybrid"] = "bm25"
    index_dir: str = "indexes"
    bm25: BM25Config = BM25Config()
    dense: DenseConfig = DenseConfig()
    hybrid: HybridConfig = HybridConfig()
    reranker: RerankerConfig = RerankerConfig()


class PricingConfig(_Strict):
    """USD per million tokens. Leave unset when unknown: cost is then not reported."""

    input_per_mtok: float | None = Field(default=None, ge=0)
    output_per_mtok: float | None = Field(default=None, ge=0)
    cache_read_per_mtok: float | None = Field(default=None, ge=0)
    cache_write_per_mtok: float | None = Field(default=None, ge=0)


class LLMConfig(_Strict):
    provider: Literal["hf_local", "anthropic", "gemini", "openai_compatible", "mock"] = "hf_local"
    model: str = "google/flan-t5-large"
    max_new_tokens: int = Field(default=200, gt=0)
    # Sampling temperature for providers that accept one (hf_local, gemini, openai_compatible).
    # 0 means greedy decoding, as in the paper. null means "use the provider's default"
    # (Google recommends keeping Gemini 3+ models at their default of 1.0).
    temperature: float | None = Field(default=0.0, ge=0)
    timeout_s: float = Field(default=120.0, gt=0)
    max_retries: int = Field(default=2, ge=0)
    # Anthropic only: effort level (thinking cannot be disabled on current models).
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = "low"
    # Anthropic only: server-side refusal fallbacks ("default" lets the API choose).
    fallbacks: Literal["default"] | None = "default"
    # Gemini only: thinking level (thinking cannot be fully turned off on Gemini 3+); null = model default.
    thinking_level: Literal["minimal", "low", "medium", "high"] | None = None
    base_url: str | None = None
    api_key_env: str | None = None
    device: str | None = None
    # Token budget for the whole prompt; demonstrations are dropped to fit.
    context_window: int = Field(default=6000, gt=256)
    cache_dir: str | None = ".cache/llm"
    pricing: PricingConfig = PricingConfig()


class PromptConfig(_Strict):
    model_family: Literal["flan_t5", "codex"] = "flan_t5"
    distractor_count: int = Field(default=2, ge=1, le=3)
    prompt_set: int = Field(default=1, ge=1, le=3)
    reader: Literal["direct", "cot"] = "direct"
    # Words kept per paragraph when shown to the LLM (official: 350).
    max_para_words: int = Field(default=350, gt=0)


class IRCoTConfig(_Strict):
    k: int = Field(default=6, gt=0, description="paragraphs retrieved per step (paper grid: 2, 4, 6, 8)")
    max_reasoning_steps: int = Field(default=8, gt=0, description="paper: 8; official code default: 10")
    max_paragraphs: int = Field(default=15, gt=0)
    skip_paragraph_words: int = Field(default=600, gt=0, description="skip retrieved paragraphs longer than this")
    dedup_threshold: float = Field(default=90.0, gt=1, le=100)
    filter_reasoning_sentences: bool = True
    remove_wh_words: bool = True
    answer_regex: str = r".* answer is:? (.*)\.?"
    # Fixed-budget control: stop after this many retrieval calls (None = no extra limit).
    max_retrieval_calls: int | None = Field(default=None, gt=0)


class BaselineRAGConfig(_Strict):
    k: int = Field(default=15, gt=0, description="paper grid: 5, 7, 9, 11, 13, 15")


class CoverageConfig(_Strict):
    aggregation: Literal["fraction", "soft_mean", "min"] = "fraction"
    threshold: float = Field(default=1.0, ge=0, le=1)


class ControllerConfig(_Strict):
    # Stop with NO_PROGRESS after this many consecutive rounds without new evidence.
    patience: int = Field(default=2, ge=1)
    min_retrieval_calls: int = Field(default=1, ge=1)


class ECARSConfig(_Strict):
    requirement_extractor: Literal["llm", "question"] = "llm"
    max_requirements: int = Field(default=4, ge=1)
    judge: Literal["llm", "extractive_qa"] = "llm"
    judge_model: str = "deepset/roberta-base-squad2"
    # Only the most relevant new paragraphs are judged for each open requirement.
    judge_top_n: int = Field(default=3, ge=1)
    support_threshold: float = Field(default=0.75, ge=0, le=1)
    coverage: CoverageConfig = CoverageConfig()
    controller: ControllerConfig = ControllerConfig()
    skip_repeated_queries: bool = True
    # Ablation: when the CoT has already written its answer but coverage is low,
    # keep retrieving with the text of unsupported requirements.
    override_cot_exit: bool = False


class Config(_Strict):
    experiment: ExperimentConfig = ExperimentConfig()
    data: DataConfig = DataConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    llm: LLMConfig = LLMConfig()
    prompts: PromptConfig = PromptConfig()
    ircot: IRCoTConfig = IRCoTConfig()
    baseline_rag: BaselineRAGConfig = BaselineRAGConfig()
    ecars: ECARSConfig = ECARSConfig()


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base``."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_raw(path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ConfigError(f"Circular 'extends' chain: {' -> '.join(str(p) for p in (*seen, path))}")
    if not path.is_file():
        raise ConfigError(f"Config file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Could not parse YAML in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"Top level of {path} must be a mapping, got {type(raw).__name__}")
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    parent_raw = _load_raw((path.parent / parent), (*seen, path))
    return deep_merge(parent_raw, raw)


def set_by_dotted_path(raw: dict[str, Any], dotted: str, value: Any) -> None:
    """Set ``raw['a']['b'] = value`` for ``dotted = 'a.b'`` (used by CLI overrides)."""
    keys = dotted.split(".")
    node = raw
    for key in keys[:-1]:
        node = node.setdefault(key, {})
        if not isinstance(node, dict):
            raise ConfigError(f"Cannot set {dotted}: {key} is not a mapping")
    node[keys[-1]] = value


def parse_overrides(overrides: list[str] | None) -> dict[str, Any]:
    """Parse ``key.sub=value`` strings; values are parsed as YAML scalars."""
    raw: dict[str, Any] = {}
    for item in overrides or []:
        if "=" not in item:
            raise ConfigError(f"Override must look like key.sub=value, got {item!r}")
        key, value = item.split("=", 1)
        set_by_dotted_path(raw, key.strip(), yaml.safe_load(value))
    return raw


def load_config(path: str | Path | None = None, overrides: list[str] | None = None) -> Config:
    """Load, merge and validate a config. ``path=None`` gives the defaults."""
    raw: dict[str, Any] = _load_raw(Path(path)) if path is not None else {}
    raw = deep_merge(raw, parse_overrides(overrides))
    try:
        return Config.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration{f' in {path}' if path else ''}:\n{exc}") from exc
