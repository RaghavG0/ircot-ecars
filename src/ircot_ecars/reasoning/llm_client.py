"""LLM abstraction layer.

Every provider implements :meth:`LLMClient._generate`. The base class adds a
persistent response cache, error wrapping and usage accounting, so the
pipelines never touch provider SDKs directly.

Prompts are passed as :class:`PromptParts`: a stable ``prefix`` (the few-shot
demonstrations), a per-call ``suffix`` (the test example) and an optional
``instruction``. Completion models (Flan-T5) see ``prefix + suffix``. Chat
models get the instruction as the system prompt and the prefix and suffix as
two user-content blocks, so the demonstrations can be prompt-cached.

Providers
---------
* ``hf_local`` – a Hugging Face seq2seq or causal LM run locally, greedy decoding.
* ``anthropic`` – Claude via the official ``anthropic`` SDK.
* ``gemini`` – Google Gemini via the REST ``generateContent`` endpoint (no extra dependency).
* ``openai_compatible`` – any server speaking the OpenAI chat API (Ollama, vLLM, ...).
* ``mock`` – :class:`ScriptedLLM`, for tests and the offline smoke run.
"""

from __future__ import annotations

import json
import os
import socket
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, cast

from ircot_ecars.utils.caching import SQLiteCache, stable_hash
from ircot_ecars.utils.config import LLMConfig, PricingConfig
from ircot_ecars.utils.logging import get_logger

logger = get_logger(__name__)


class LLMError(RuntimeError):
    """Any failure to obtain a usable generation (API error, refusal, bad output)."""


class LLMQuotaError(LLMError):
    """The provider's usage quota is used up; retrying within the run will not help."""


class LLMTimeoutError(LLMError):
    """The provider did not answer within the configured timeout."""


@dataclass(frozen=True)
class PromptParts:
    prefix: str
    suffix: str
    instruction: str | None = None

    @property
    def text(self) -> str:
        """The full completion-style prompt."""
        if not self.prefix:
            return self.suffix
        return f"{self.prefix}\n\n\n{self.suffix}"


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    # Latency measured when the generation was produced (also reported for cache hits,
    # so re-running from cache reproduces the timing numbers).
    latency_s: float = 0.0
    from_cache: bool = False
    stop_reason: str | None = None
    purpose: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class UsageRecord:
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    latency_s: float = 0.0
    errors: int = 0
    # Calls answered from the local SQLite cache (their tokens and latency are the original ones).
    local_cache_hits: int = 0

    def add(self, response: LLMResponse) -> None:
        self.calls += 1
        self.local_cache_hits += int(response.from_cache)
        self.input_tokens += response.input_tokens
        self.output_tokens += response.output_tokens
        self.cache_read_tokens += response.cache_read_tokens
        self.cache_write_tokens += response.cache_write_tokens
        self.latency_s += response.latency_s


@dataclass
class UsageLedger:
    """Usage per purpose (``reason``, ``read``, ``decompose``, ``judge`` ...)."""

    by_purpose: dict[str, UsageRecord] = field(default_factory=dict)

    def add(self, response: LLMResponse) -> None:
        self.by_purpose.setdefault(response.purpose or "other", UsageRecord()).add(response)

    def add_error(self, purpose: str) -> None:
        self.by_purpose.setdefault(purpose or "other", UsageRecord()).errors += 1

    def total(self) -> UsageRecord:
        total = UsageRecord()
        for rec in self.by_purpose.values():
            for name in ("calls", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens",
                         "errors", "local_cache_hits"):
                setattr(total, name, getattr(total, name) + getattr(rec, name))
            total.latency_s += rec.latency_s
        return total

    def to_dict(self) -> dict[str, Any]:
        return {"total": asdict(self.total()), "by_purpose": {k: asdict(v) for k, v in self.by_purpose.items()}}


def estimate_cost(usage: UsageRecord, pricing: PricingConfig) -> float | None:
    """USD cost from token counts, or None when prices are not configured."""
    if pricing.input_per_mtok is None or pricing.output_per_mtok is None:
        return None
    cache_read = pricing.cache_read_per_mtok if pricing.cache_read_per_mtok is not None else pricing.input_per_mtok
    cache_write = pricing.cache_write_per_mtok if pricing.cache_write_per_mtok is not None else pricing.input_per_mtok
    return (usage.input_tokens * pricing.input_per_mtok + usage.output_tokens * pricing.output_per_mtok
            + usage.cache_read_tokens * cache_read + usage.cache_write_tokens * cache_write) / 1e6


def approx_token_count(text: str) -> int:
    """Rough token estimate (about 4 characters per token) for providers without a local tokenizer."""
    return max(1, len(text) // 4) if text else 0


class LLMClient(ABC):
    """Base class: caching, error wrapping, usage accounting."""

    def __init__(self, model: str, max_new_tokens: int = 200, cache: SQLiteCache | None = None,
                 context_window: int = 6000) -> None:
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.cache = cache
        self.context_window = context_window

    @property
    def provider(self) -> str:
        return type(self).__name__

    def count_tokens(self, text: str) -> int:
        return approx_token_count(text)

    def _cache_payload(self, prompt: PromptParts, max_new_tokens: int) -> dict[str, Any]:
        return {"provider": self.provider, "model": self.model, "prefix": prompt.prefix, "suffix": prompt.suffix,
                "instruction": prompt.instruction, "max_new_tokens": max_new_tokens, **self._decoding_params()}

    def _decoding_params(self) -> dict[str, Any]:
        return {}

    def complete(self, prompt: PromptParts, *, purpose: str, max_new_tokens: int | None = None) -> LLMResponse:
        """Generate a continuation. Raises :class:`LLMError` on any failure."""
        budget = max_new_tokens or self.max_new_tokens
        key = stable_hash(self._cache_payload(prompt, budget)) if self.cache is not None else None
        if key is not None and self.cache is not None:
            cached = self.cache.get(key)
            if cached is not None:
                response = LLMResponse(**cached)
                response.from_cache = True
                response.purpose = purpose
                return response
        start = time.perf_counter()
        try:
            response = self._generate(prompt, budget)
        except LLMError:
            raise
        except TimeoutError as exc:
            raise LLMTimeoutError(f"{self.provider} timed out: {exc}") from exc
        except Exception as exc:  # provider SDKs raise many types; normalise them
            raise LLMError(f"{self.provider} call failed: {type(exc).__name__}: {exc}") from exc
        if not response.latency_s:
            response.latency_s = time.perf_counter() - start
        response.purpose = purpose
        if not isinstance(response.text, str):
            raise LLMError(f"{self.provider} returned non-text output: {type(response.text).__name__}")
        if key is not None and self.cache is not None:
            to_store = response.to_dict()
            to_store["from_cache"] = False
            self.cache.set(key, to_store)
        return response

    @abstractmethod
    def _generate(self, prompt: PromptParts, max_new_tokens: int) -> LLMResponse: ...


# --------------------------------------------------------------------------- mock
class ScriptedLLM(LLMClient):
    """Deterministic fake LLM.

    ``script`` is either a list of outputs returned in order (cycling is not
    allowed: running out raises :class:`LLMError`), or a function
    ``(prompt, purpose) -> str``. An output that is an ``Exception`` instance is
    raised instead of returned, which lets tests simulate timeouts and errors.
    """

    def __init__(self, script: Sequence[str | Exception] | Callable[[PromptParts, str], str | Exception],
                 model: str = "scripted", **kwargs: Any) -> None:
        super().__init__(model=model, **kwargs)
        self._script = script
        self._position = 0
        self.prompts: list[tuple[str, PromptParts]] = []
        self._purpose = ""

    def complete(self, prompt: PromptParts, *, purpose: str, max_new_tokens: int | None = None) -> LLMResponse:
        self._purpose = purpose
        return super().complete(prompt, purpose=purpose, max_new_tokens=max_new_tokens)

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def _generate(self, prompt: PromptParts, max_new_tokens: int) -> LLMResponse:
        self.prompts.append((self._purpose, prompt))
        if callable(self._script):
            output = self._script(prompt, self._purpose)
        else:
            if self._position >= len(self._script):
                raise LLMError("ScriptedLLM ran out of scripted outputs")
            output = self._script[self._position]
            self._position += 1
        if isinstance(output, Exception):
            raise output
        return LLMResponse(text=output, model=self.model, input_tokens=self.count_tokens(prompt.text),
                           output_tokens=self.count_tokens(output), latency_s=0.001)


# --------------------------------------------------------------------------- local HF
class HFLocalLLM(LLMClient):
    """Local Hugging Face model with greedy decoding (the paper's Flan-T5 setting)."""

    def __init__(self, model: str, max_new_tokens: int = 200, device: str | None = None,
                 temperature: float = 0.0, **kwargs: Any) -> None:
        super().__init__(model=model, max_new_tokens=max_new_tokens, **kwargs)
        try:
            import torch
            from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ImportError("provider hf_local needs `pip install transformers torch sentencepiece`.") from exc
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else
                                 "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
                                 else "cpu")
        self.temperature = temperature
        hf_config = AutoConfig.from_pretrained(model)
        self.is_encoder_decoder = bool(getattr(hf_config, "is_encoder_decoder", False))
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        model_cls = AutoModelForSeq2SeqLM if self.is_encoder_decoder else AutoModelForCausalLM
        # bfloat16 only where the GPU supports it natively (Ampere or newer). T5 overflows in
        # float16, so older GPUs such as the Colab T4 run in float32.
        native_bf16 = self.device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
        dtype = torch.bfloat16 if native_bf16 else torch.float32
        loaded: Any = model_cls.from_pretrained(model, torch_dtype=dtype)
        self.hf_model = loaded.to(self.device).eval()

    def _decoding_params(self) -> dict[str, Any]:
        return {"temperature": self.temperature}

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def _generate(self, prompt: PromptParts, max_new_tokens: int) -> LLMResponse:
        torch = self._torch
        inputs = self.tokenizer(prompt.text, return_tensors="pt").to(self.device)
        n_input = int(inputs["input_ids"].shape[1])
        sample = self.temperature > 0
        gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": sample}
        if sample:
            gen_kwargs["temperature"] = self.temperature
        if not self.is_encoder_decoder and self.tokenizer.pad_token_id is None:
            gen_kwargs["pad_token_id"] = self.tokenizer.eos_token_id
        start = time.perf_counter()
        with torch.inference_mode():
            output_ids = self.hf_model.generate(**inputs, **gen_kwargs)[0]
        latency = time.perf_counter() - start
        new_ids = output_ids if self.is_encoder_decoder else output_ids[n_input:]
        text = str(self.tokenizer.decode(new_ids, skip_special_tokens=True))
        return LLMResponse(text=text, model=self.model, input_tokens=n_input,
                           output_tokens=int(new_ids.shape[0]), latency_s=latency)


# --------------------------------------------------------------------------- Anthropic
class AnthropicLLM(LLMClient):
    """Claude through the official ``anthropic`` SDK.

    Current Claude models always think (adaptive thinking), so greedy decoding is
    not available; ``effort`` controls how much they think. The few-shot prefix is
    sent as a separate, prompt-cached content block. Server-side refusal
    fallbacks are on by default (``fallbacks: default``).
    """

    def __init__(self, model: str = "claude-opus-5-5", max_new_tokens: int = 200, effort: str | None = "low",
                 fallbacks: str | None = "default", timeout_s: float = 120.0, max_retries: int = 2,
                 api_key_env: str | None = None, **kwargs: Any) -> None:
        super().__init__(model=model, max_new_tokens=max_new_tokens, **kwargs)
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ImportError("provider anthropic needs `pip install anthropic`.") from exc
        self._anthropic = anthropic
        client_kwargs: dict[str, Any] = {"timeout": timeout_s, "max_retries": max_retries}
        if api_key_env:
            key = os.environ.get(api_key_env)
            if not key:
                raise LLMError(f"Environment variable {api_key_env} is not set")
            client_kwargs["api_key"] = key
        self.client = anthropic.Anthropic(**client_kwargs)
        self.effort = effort
        self.fallbacks = fallbacks
        # Thinking tokens count towards max_tokens, so leave generous room on top of
        # the visible-answer budget; only generated tokens are billed.
        self.request_max_tokens = 16000

    def _decoding_params(self) -> dict[str, Any]:
        return {"effort": self.effort}

    def _generate(self, prompt: PromptParts, max_new_tokens: int) -> LLMResponse:
        anthropic = self._anthropic
        content: list[dict[str, Any]] = []
        if prompt.prefix:
            content.append({"type": "text", "text": prompt.prefix, "cache_control": {"type": "ephemeral"}})
        content.append({"type": "text", "text": prompt.suffix})
        params: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.request_max_tokens,
            "messages": [{"role": "user", "content": content}],
        }
        if prompt.instruction:
            params["system"] = prompt.instruction
        if self.effort:
            params["output_config"] = {"effort": self.effort}
        start = time.perf_counter()
        try:
            if self.fallbacks:
                response = self.client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks=cast(Any, self.fallbacks), **params)
            else:
                response = self.client.messages.create(**params)
        except anthropic.APITimeoutError as exc:
            raise LLMTimeoutError(f"Anthropic request timed out: {exc}") from exc
        except anthropic.RateLimitError as exc:
            raise LLMError(f"Anthropic rate limit persisted after retries: {exc}") from exc
        except anthropic.APIStatusError as exc:
            raise LLMError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"Could not reach the Anthropic API: {exc}") from exc
        latency = time.perf_counter() - start
        if response.stop_reason == "refusal":
            raise LLMError("Anthropic model declined the request (stop_reason=refusal)")
        text = "".join(block.text for block in response.content if block.type == "text")
        usage = response.usage
        return LLMResponse(
            text=text, model=response.model, input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
            cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
            latency_s=latency, stop_reason=response.stop_reason,
        )


# --------------------------------------------------------------------------- Gemini
class GeminiLLM(LLMClient):
    """Google Gemini through the REST ``generateContent`` endpoint (standard library only).

    The key is read from an environment variable (default ``GEMINI_API_KEY``) and sent
    in the ``x-goog-api-key`` header, never in the URL. Thought parts are dropped from
    the text; thinking tokens are counted as output tokens because they are billed as
    output. Overload (429, 500, 503) and timeouts are retried with exponential backoff.
    """

    API_ROOT = "https://generativelanguage.googleapis.com/v1beta"
    RETRY_STATUS = (429, 500, 502, 503, 504)
    MAX_RETRY_WAIT_S = 120.0

    def __init__(self, model: str = "gemini-4-hydrogen", max_new_tokens: int = 200,
                 temperature: float | None = None, thinking_level: str | None = None,
                 api_key_env: str | None = None, base_url: str | None = None, timeout_s: float = 120.0,
                 max_retries: int = 5, transport: Callable[[str, bytes, dict[str, str], float], dict[str, Any]]
                 | None = None, **kwargs: Any) -> None:
        super().__init__(model=model, max_new_tokens=max_new_tokens, **kwargs)
        env_names = [api_key_env] if api_key_env else ["GEMINI_API_KEY", "GOOGLE_API_KEY"]
        key = next((os.environ[n] for n in env_names if os.environ.get(n)), None)
        if not key:
            raise LLMError(f"Set {' or '.join(env_names)} to use provider gemini")
        self._key = key
        self.temperature = temperature
        self.thinking_level = thinking_level
        self.api_root = (base_url or self.API_ROOT).rstrip("/")
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self._transport = transport or _http_post_json
        # Thinking tokens count against maxOutputTokens on Gemini, so leave room for them.
        self.request_max_tokens = 16000

    def _decoding_params(self) -> dict[str, Any]:
        return {"temperature": self.temperature, "thinking_level": self.thinking_level}

    def _generate(self, prompt: PromptParts, max_new_tokens: int) -> LLMResponse:
        parts = [{"text": prompt.prefix}] if prompt.prefix else []
        parts.append({"text": prompt.suffix})
        generation: dict[str, Any] = {"maxOutputTokens": self.request_max_tokens}
        if self.temperature is not None:
            generation["temperature"] = self.temperature
        if self.thinking_level:
            generation["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        body: dict[str, Any] = {"contents": [{"role": "user", "parts": parts}], "generationConfig": generation}
        if prompt.instruction:
            body["systemInstruction"] = {"parts": [{"text": prompt.instruction}]}
        url = f"{self.api_root}/models/{self.model}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": self._key}
        payload = json.dumps(body).encode("utf-8")
        start = time.perf_counter()
        for attempt in range(self.max_retries + 1):
            try:
                data = self._transport(url, payload, headers, self.timeout_s)
                break
            except _HTTPStatusError as exc:
                daily = any("PerDay" in q for q in exc.quota_ids)
                if daily or (exc.retry_after_s or 0) > self.MAX_RETRY_WAIT_S:
                    # Waiting will not help within a run (e.g. the free tier's requests-per-day cap).
                    hours = (exc.retry_after_s or 0) / 3600
                    raise LLMQuotaError(f"Gemini quota exhausted for {self.model} "
                                        f"({', '.join(exc.quota_ids) or 'quota'}; resets in about {hours:.1f} h). "
                                        "Use another model, wait, or enable billing.") from exc
                if exc.status not in self.RETRY_STATUS or attempt == self.max_retries:
                    raise LLMError(f"Gemini API error {exc.status}: {exc.message}") from exc
                problem = f"HTTP {exc.status}"
                retry_after = exc.retry_after_s
            except TimeoutError as exc:
                if attempt == self.max_retries:
                    raise LLMTimeoutError(f"Gemini request timed out after {attempt + 1} attempts") from exc
                problem = "timeout"
                retry_after = None
            delay = retry_after if retry_after is not None else min(60.0, 2.0 * 2 ** attempt)
            logger.warning("Gemini %s on attempt %d; retrying in %.0fs", problem, attempt + 1, delay)
            time.sleep(delay)
        latency = time.perf_counter() - start
        candidates = data.get("candidates") or []
        if not candidates:
            reason = (data.get("promptFeedback") or {}).get("blockReason", "no candidates")
            raise LLMError(f"Gemini returned no answer ({reason})")
        candidate = candidates[0]
        finish = candidate.get("finishReason")
        if finish in ("SAFETY", "RECITATION", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"):
            raise LLMError(f"Gemini blocked the response (finishReason={finish})")
        text = "".join(part.get("text", "") for part in (candidate.get("content") or {}).get("parts", [])
                       if not part.get("thought"))
        usage = data.get("usageMetadata") or {}
        cached = int(usage.get("cachedContentTokenCount", 0) or 0)
        return LLMResponse(
            text=text, model=str(data.get("modelVersion") or self.model),
            input_tokens=int(usage.get("promptTokenCount", 0) or 0) - cached,
            output_tokens=int(usage.get("candidatesTokenCount", 0) or 0) + int(usage.get("thoughtsTokenCount", 0) or 0),
            cache_read_tokens=cached, latency_s=latency, stop_reason=finish,
        )


class _HTTPStatusError(Exception):
    def __init__(self, status: int, message: str, retry_after_s: float | None = None,
                 quota_ids: Sequence[str] = ()) -> None:
        super().__init__(f"{status}: {message}")
        self.status = status
        self.message = message
        self.retry_after_s = retry_after_s  # from google.rpc.RetryInfo, when the API sends one
        self.quota_ids = list(quota_ids)  # from google.rpc.QuotaFailure, e.g. "...PerDay..."


def _http_post_json(url: str, payload: bytes, headers: dict[str, str], timeout_s: float) -> dict[str, Any]:
    """POST JSON with the standard library; raises _HTTPStatusError or TimeoutError."""
    request = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            result: dict[str, Any] = json.loads(response.read().decode("utf-8"))
            return result
    except urllib.error.HTTPError as exc:
        message, retry_after, quota_ids = "", None, []
        try:
            error = json.loads(exc.read().decode("utf-8")).get("error", {})
            message = str(error.get("message", "")).split("\n")[0]
            for detail in error.get("details", []):
                kind = str(detail.get("@type", ""))
                if kind.endswith("RetryInfo") and str(detail.get("retryDelay", "")).endswith("s"):
                    retry_after = float(detail["retryDelay"][:-1])
                if kind.endswith("QuotaFailure"):
                    quota_ids += [str(v.get("quotaId", "")) for v in detail.get("violations", [])]
        except Exception:  # error bodies are not always JSON
            message = exc.reason if isinstance(exc.reason, str) else ""
        raise _HTTPStatusError(exc.code, message[:300], retry_after, quota_ids) from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError | socket.timeout):
            raise TimeoutError(str(exc.reason)) from exc
        raise _HTTPStatusError(0, f"connection failed: {exc.reason}") from exc


# --------------------------------------------------------------------------- OpenAI-compatible
class OpenAICompatibleLLM(LLMClient):
    """Any OpenAI-compatible chat endpoint, e.g. a local Ollama or vLLM server."""

    def __init__(self, model: str, max_new_tokens: int = 200, base_url: str | None = None,
                 api_key_env: str | None = "OPENAI_API_KEY", temperature: float = 0.0, timeout_s: float = 120.0,
                 max_retries: int = 2, **kwargs: Any) -> None:
        super().__init__(model=model, max_new_tokens=max_new_tokens, **kwargs)
        try:
            import openai
        except ImportError as exc:  # pragma: no cover - optional extra
            raise ImportError("provider openai_compatible needs `pip install openai`.") from exc
        self._openai = openai
        api_key = os.environ.get(api_key_env or "", "") or "not-needed-for-local-servers"
        self.client = openai.OpenAI(base_url=base_url or os.environ.get("OPENAI_BASE_URL"), api_key=api_key,
                                    timeout=timeout_s, max_retries=max_retries)
        self.temperature = temperature

    def _decoding_params(self) -> dict[str, Any]:
        return {"temperature": self.temperature}

    def _generate(self, prompt: PromptParts, max_new_tokens: int) -> LLMResponse:
        openai = self._openai
        messages: list[Any] = []
        if prompt.instruction:
            messages.append({"role": "system", "content": prompt.instruction})
        messages.append({"role": "user", "content": prompt.text})
        start = time.perf_counter()
        try:
            response = self.client.chat.completions.create(model=self.model, messages=messages,
                                                           max_tokens=max_new_tokens, temperature=self.temperature)
        except openai.APITimeoutError as exc:
            raise LLMTimeoutError(f"OpenAI-compatible request timed out: {exc}") from exc
        except openai.APIError as exc:
            raise LLMError(f"OpenAI-compatible API error: {exc}") from exc
        latency = time.perf_counter() - start
        if not response.choices:
            raise LLMError("OpenAI-compatible server returned no choices")
        text = response.choices[0].message.content or ""
        usage = response.usage
        return LLMResponse(text=text, model=self.model,
                           input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                           output_tokens=getattr(usage, "completion_tokens", 0) or 0,
                           latency_s=latency, stop_reason=response.choices[0].finish_reason)


def build_llm(config: LLMConfig, script: Any = None) -> LLMClient:
    """Instantiate the configured provider. ``script`` is only used by ``mock``."""
    cache = SQLiteCache(config.cache_dir, namespace="llm") if config.cache_dir else None
    common: dict[str, Any] = {"cache": cache, "context_window": config.context_window}
    if config.provider == "mock":
        if script is None:
            raise LLMError("provider 'mock' needs a script (used by tests and the smoke run)")
        return ScriptedLLM(script, model=config.model, max_new_tokens=config.max_new_tokens, **common)
    temperature = config.temperature if config.temperature is not None else 0.0
    if config.provider == "hf_local":
        return HFLocalLLM(config.model, config.max_new_tokens, config.device, temperature, **common)
    if config.provider == "gemini":
        return GeminiLLM(config.model, config.max_new_tokens, config.temperature, config.thinking_level,
                         config.api_key_env, config.base_url, config.timeout_s, config.max_retries, **common)
    if config.provider == "anthropic":
        return AnthropicLLM(config.model, config.max_new_tokens, config.effort, config.fallbacks, config.timeout_s,
                            config.max_retries, config.api_key_env, **common)
    return OpenAICompatibleLLM(config.model, config.max_new_tokens, config.base_url,
                               config.api_key_env or "OPENAI_API_KEY", temperature, config.timeout_s,
                               config.max_retries, **common)
