from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from vllm_api.client import build_request, extension_field, parse_args


def test_non_thinking_request_is_explicit() -> None:
    request = build_request("hello", thinking=False, stream=False)

    assert request["temperature"] == 0.7
    assert request["top_p"] == 0.8
    assert request["max_tokens"] == 512
    assert request["extra_body"] == {
        "top_k": 20,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def test_thinking_request_uses_reasoning_defaults() -> None:
    request = build_request("solve it", thinking=True, stream=True)

    assert request["temperature"] == 0.6
    assert request["top_p"] == 0.95
    assert request["max_tokens"] == 2048
    assert request["stream"] is True
    assert request["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True


@pytest.mark.parametrize("prompt", ["", "   "])
def test_empty_prompt_is_rejected(prompt: str) -> None:
    with pytest.raises(ValueError, match="prompt must not be empty"):
        build_request(prompt, thinking=False, stream=False)


def test_non_positive_max_tokens_is_rejected() -> None:
    with pytest.raises(ValueError, match="max_tokens must be greater than zero"):
        build_request("hello", thinking=False, stream=False, max_tokens=0)


@dataclass
class SdkValue:
    reasoning: str | None = None
    model_extra: dict[str, str] = field(default_factory=dict)


def test_extension_field_prefers_direct_attribute() -> None:
    value = SdkValue(reasoning="direct", model_extra={"reasoning": "extra"})
    assert extension_field(value, "reasoning") == "direct"


def test_extension_field_falls_back_to_model_extra() -> None:
    value = SdkValue(model_extra={"reasoning": "extra"})
    assert extension_field(value, "reasoning") == "extra"


def test_cli_defaults_to_non_thinking() -> None:
    args = parse_args(["hello"])
    assert args.thinking is False


def test_cli_can_enable_thinking() -> None:
    args = parse_args(["--thinking", "hello"])
    assert args.thinking is True
