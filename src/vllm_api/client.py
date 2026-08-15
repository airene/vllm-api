from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping
from typing import Any

from openai import OpenAI

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_MODEL = "local-chat"


def build_request(
    prompt: str,
    *,
    thinking: bool,
    stream: bool,
    max_tokens: int | None = None,
) -> dict[str, Any]:
    """Build one request using Qwen3's recommended sampling values."""
    if not prompt.strip():
        raise ValueError("prompt must not be empty")

    if max_tokens is None:
        max_tokens = 2048 if thinking else 512
    if max_tokens <= 0:
        raise ValueError("max_tokens must be greater than zero")

    return {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.6 if thinking else 0.7,
        "top_p": 0.95 if thinking else 0.8,
        "max_tokens": max_tokens,
        "stream": stream,
        "extra_body": {
            "top_k": 20,
            "chat_template_kwargs": {"enable_thinking": thinking},
        },
    }


def extension_field(value: object, name: str) -> Any | None:
    """Read a vLLM extension field retained by the OpenAI SDK."""
    direct_value = getattr(value, name, None)
    if direct_value is not None:
        return direct_value

    model_extra = getattr(value, "model_extra", None)
    if isinstance(model_extra, Mapping):
        return model_extra.get(name)
    return None


def run_chat(
    *,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    thinking: bool,
    stream: bool,
    max_tokens: int | None,
) -> None:
    client = OpenAI(base_url=base_url, api_key=api_key)
    request = build_request(
        prompt,
        thinking=thinking,
        stream=stream,
        max_tokens=max_tokens,
    )

    if stream:
        response = client.chat.completions.create(model=model, **request)
        reasoning_started = False
        for chunk in response:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            reasoning = extension_field(delta, "reasoning")
            if reasoning:
                if not reasoning_started:
                    print("[reasoning]", file=sys.stderr)
                    reasoning_started = True
                print(reasoning, end="", file=sys.stderr, flush=True)
            if delta.content:
                print(delta.content, end="", flush=True)
        if reasoning_started:
            print(file=sys.stderr)
        print()
        return

    response = client.chat.completions.create(model=model, **request)
    message = response.choices[0].message
    reasoning = extension_field(message, "reasoning")
    if reasoning:
        print("[reasoning]")
        print(reasoning)
        print("[answer]")
    print(message.content or "")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Call the local vLLM OpenAI-compatible chat endpoint."
    )
    parser.add_argument("prompt", help="User prompt")
    parser.add_argument(
        "--base-url",
        default=os.getenv("VLLM_BASE_URL", DEFAULT_BASE_URL),
        help="OpenAI-compatible base URL",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("VLLM_MODEL", DEFAULT_MODEL),
        help="Served model name",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("VLLM_API_KEY", "EMPTY"),
        help="API key placeholder; vLLM does not validate it unless configured",
    )
    thinking_group = parser.add_mutually_exclusive_group()
    thinking_group.add_argument(
        "--thinking",
        action="store_true",
        dest="thinking",
        help="Enable Qwen3 thinking mode",
    )
    thinking_group.add_argument(
        "--no-thinking",
        action="store_false",
        dest="thinking",
        help="Disable Qwen3 thinking mode (default)",
    )
    parser.set_defaults(thinking=False)
    parser.add_argument("--stream", action="store_true", help="Stream the response")
    parser.add_argument("--max-tokens", type=int, default=None)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    run_chat(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        prompt=args.prompt,
        thinking=args.thinking,
        stream=args.stream,
        max_tokens=args.max_tokens,
    )


if __name__ == "__main__":
    main()
