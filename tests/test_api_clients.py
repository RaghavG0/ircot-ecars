"""API clients tested against fake SDK clients: no network, no key, no cost."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from ircot_ecars.reasoning.llm_client import LLMError, PromptParts


class _Recorder:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def _anthropic_response(text: str = "So the answer is: Paris.", stop_reason: str = "end_turn") -> Any:
    usage = SimpleNamespace(input_tokens=120, output_tokens=9, cache_read_input_tokens=100,
                            cache_creation_input_tokens=0)
    content = [SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)]
    return SimpleNamespace(content=content, usage=usage, model="claude-opus-5-5", stop_reason=stop_reason)


@pytest.fixture
def anthropic_llm(monkeypatch):
    pytest.importorskip("anthropic")
    from ircot_ecars.reasoning.llm_client import AnthropicLLM

    monkeypatch.setenv("TEST_ANTHROPIC_KEY", "sk-test-not-a-real-key")
    llm = AnthropicLLM(model="claude-opus-5-5", api_key_env="TEST_ANTHROPIC_KEY", effort="low")
    recorder = _Recorder(_anthropic_response())
    llm.client = SimpleNamespace(beta=SimpleNamespace(messages=recorder), messages=recorder)
    return llm, recorder


def test_anthropic_request_shape_and_usage(anthropic_llm):
    llm, recorder = anthropic_llm
    response = llm.complete(PromptParts(prefix="DEMOS", suffix="Q: test\nA:", instruction="Continue."),
                            purpose="reason")
    request = recorder.calls[0]
    assert request["model"] == "claude-opus-5-5"
    assert request["betas"] == ["server-side-fallback-2026-07-01"] and request["fallbacks"] == "default"
    assert request["output_config"] == {"effort": "low"}
    assert request["system"] == "Continue."
    blocks = request["messages"][0]["content"]
    assert blocks[0] == {"type": "text", "text": "DEMOS", "cache_control": {"type": "ephemeral"}}
    assert blocks[1]["text"] == "Q: test\nA:" and "cache_control" not in blocks[1]
    assert "temperature" not in request and "thinking" not in request
    assert response.text == "So the answer is: Paris."  # thinking blocks are ignored
    assert (response.input_tokens, response.output_tokens, response.cache_read_tokens) == (120, 9, 100)


def test_anthropic_refusal_and_missing_key(anthropic_llm, monkeypatch):
    llm, recorder = anthropic_llm
    recorder.response = _anthropic_response(text="", stop_reason="refusal")
    with pytest.raises(LLMError, match="refusal"):
        llm.complete(PromptParts(prefix="", suffix="Q"), purpose="reason")
    from ircot_ecars.reasoning.llm_client import AnthropicLLM

    monkeypatch.delenv("MISSING_KEY_VAR", raising=False)
    with pytest.raises(LLMError, match="MISSING_KEY_VAR"):
        AnthropicLLM(api_key_env="MISSING_KEY_VAR")


def test_openai_compatible_request_and_errors(monkeypatch):
    pytest.importorskip("openai")
    from ircot_ecars.reasoning.llm_client import OpenAICompatibleLLM

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    llm = OpenAICompatibleLLM(model="qwen2.5:7b-instruct", base_url="http://localhost:11434/v1")
    choice = SimpleNamespace(message=SimpleNamespace(content="Paris."), finish_reason="stop")
    recorder = _Recorder(SimpleNamespace(choices=[choice],
                                         usage=SimpleNamespace(prompt_tokens=50, completion_tokens=2)))
    llm.client = SimpleNamespace(chat=SimpleNamespace(completions=recorder))
    response = llm.complete(PromptParts(prefix="DEMOS", suffix="Q", instruction="Answer."), purpose="read")
    request = recorder.calls[0]
    assert request["messages"][0] == {"role": "system", "content": "Answer."}
    assert request["messages"][1]["content"] == "DEMOS\n\n\nQ" and request["temperature"] == 0.0
    assert (response.text, response.input_tokens, response.output_tokens) == ("Paris.", 50, 2)

    recorder.response = SimpleNamespace(choices=[], usage=None)
    with pytest.raises(LLMError, match="no choices"):
        llm.complete(PromptParts(prefix="", suffix="Q2"), purpose="read")
    recorder.response = RuntimeError("connection refused")
    with pytest.raises(LLMError, match="connection refused"):
        llm.complete(PromptParts(prefix="", suffix="Q3"), purpose="read")


# --------------------------------------------------------------------------- Gemini (fake HTTP transport)
def _gemini(monkeypatch, responses, **kwargs):
    from ircot_ecars.reasoning import llm_client

    monkeypatch.setenv("TEST_GEMINI_KEY", "test-key-not-real")
    monkeypatch.setattr(llm_client.time, "sleep", lambda _s: None)
    calls: list[dict[str, Any]] = []

    def transport(url, payload, headers, timeout):
        import json

        calls.append({"url": url, "body": json.loads(payload), "headers": headers})
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    llm = llm_client.GeminiLLM(model="gemini-4-hydrogen", api_key_env="TEST_GEMINI_KEY", transport=transport,
                               **kwargs)
    return llm, calls


GEMINI_OK = {
    "candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True},
                                          {"text": "So the answer is: Paris."}]}, "finishReason": "STOP"}],
    "usageMetadata": {"promptTokenCount": 120, "cachedContentTokenCount": 100, "candidatesTokenCount": 7,
                      "thoughtsTokenCount": 30},
    "modelVersion": "gemini-4-hydrogen",
}


def test_gemini_request_shape_and_usage(monkeypatch):
    llm, calls = _gemini(monkeypatch, [GEMINI_OK], thinking_level="low")
    response = llm.complete(PromptParts(prefix="DEMOS", suffix="Q: test\nA:", instruction="Continue."),
                            purpose="reason")
    call = calls[0]
    assert call["url"].endswith("/models/gemini-4-hydrogen:generateContent")
    assert call["headers"]["x-goog-api-key"] == "test-key-not-real" and "key=" not in call["url"]
    assert call["body"]["systemInstruction"] == {"parts": [{"text": "Continue."}]}
    assert call["body"]["contents"][0]["parts"] == [{"text": "DEMOS"}, {"text": "Q: test\nA:"}]
    assert call["body"]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}
    assert "temperature" not in call["body"]["generationConfig"]  # model default unless configured
    assert response.text == "So the answer is: Paris."  # thought parts are dropped
    assert (response.input_tokens, response.cache_read_tokens, response.output_tokens) == (20, 100, 37)


def test_gemini_retries_overload_then_succeeds(monkeypatch):
    from ircot_ecars.reasoning.llm_client import _HTTPStatusError

    llm, calls = _gemini(monkeypatch, [_HTTPStatusError(503, "high demand"), TimeoutError("slow"), GEMINI_OK],
                         max_retries=2)
    assert llm.complete(PromptParts(prefix="", suffix="Q"), purpose="read").text == "So the answer is: Paris."
    assert len(calls) == 3


def test_gemini_errors(monkeypatch):
    from ircot_ecars.reasoning.llm_client import LLMTimeoutError, _HTTPStatusError

    llm, _ = _gemini(monkeypatch, [_HTTPStatusError(400, "bad request")])
    with pytest.raises(LLMError, match="400"):
        llm.complete(PromptParts(prefix="", suffix="Q1"), purpose="read")
    llm, _ = _gemini(monkeypatch, [TimeoutError("a"), TimeoutError("b")], max_retries=1)
    with pytest.raises(LLMTimeoutError):
        llm.complete(PromptParts(prefix="", suffix="Q2"), purpose="read")
    llm, _ = _gemini(monkeypatch, [{"promptFeedback": {"blockReason": "SAFETY"}}])
    with pytest.raises(LLMError, match="SAFETY"):
        llm.complete(PromptParts(prefix="", suffix="Q3"), purpose="read")
    monkeypatch.delenv("NO_SUCH_GEMINI_KEY", raising=False)
    from ircot_ecars.reasoning.llm_client import GeminiLLM

    with pytest.raises(LLMError, match="NO_SUCH_GEMINI_KEY"):
        GeminiLLM(api_key_env="NO_SUCH_GEMINI_KEY")


def test_gemini_daily_quota_fails_fast(monkeypatch):
    from ircot_ecars.reasoning.llm_client import LLMQuotaError, _HTTPStatusError

    daily = _HTTPStatusError(429, "quota", retry_after_s=66000.0,
                             quota_ids=["GenerateRequestsPerDayPerProjectPerModel-FreeTier"])
    llm, calls = _gemini(monkeypatch, [daily, GEMINI_OK])
    with pytest.raises(LLMQuotaError, match="PerDay"):
        llm.complete(PromptParts(prefix="", suffix="Q"), purpose="reason")
    assert len(calls) == 1  # no pointless retries


def test_quota_error_stops_run_without_recording(tmp_path, fixture_dir):
    """A used-up quota must end the run; finished questions stay saved, the failed one is not recorded."""
    from ircot_ecars.experiments import build_components, run_system
    from ircot_ecars.reasoning.llm_client import LLMQuotaError, ScriptedLLM
    from ircot_ecars.utils.config import load_config
    from ircot_ecars.utils.logging import read_jsonl

    config = load_config("configs/smoke.yaml", [f"experiment.output_dir={tmp_path}"])
    llm = ScriptedLLM(["Paris.", LLMQuotaError("daily quota")])
    components = build_components(config, llm=llm)
    with pytest.raises(LLMQuotaError):
        run_system(config, "oner", "tune", components=components)
    (pred_file,) = list(tmp_path.rglob("predictions.jsonl"))
    assert len(list(read_jsonl(pred_file))) == 1
