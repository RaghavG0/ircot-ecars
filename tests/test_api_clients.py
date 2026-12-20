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
