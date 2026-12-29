"""Thin LLM client plus helpers for reliable JSON output.

Uses the OpenAI-compatible API, so it works with Groq (default), OpenAI or any
compatible provider by changing LLM_BASE_URL / LLM_MODEL / LLM_API_KEY.
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass
class Reply:
    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)


class ChatClient(Protocol):
    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             json_mode: bool = False, temperature: float = 0.0) -> Reply: ...


class OpenAICompatibleClient:
    """Default: Groq. Retries on rate limits and transient errors with backoff."""

    def __init__(self, model: str | None = None, base_url: str | None = None,
                 api_key: str | None = None, max_retries: int = 4,
                 timeout: float | None = None, max_backoff: float = 30,
                 fallback_models: list[str] | None = None,
                 reasoning_effort: str | None = None, max_tokens: int | None = None):
        from openai import OpenAI

        self.model = model or os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
        # Models to try, in order, when the current one hits its rate limit. Each model has its
        # own limits on Groq, so a busy 120b can hand over to the smaller 20b instead of failing.
        if fallback_models is None:
            fallback_models = [m.strip() for m in
                               os.getenv("LLM_FALLBACK_MODELS",
                                         "openai/gpt-oss-20b,qwen/qwen3.8-27b").split(",")]
        self.models = [self.model] + [m for m in fallback_models if m and m != self.model]
        self.last_model = self.model
        # Groq's free tier counts input + output tokens per minute (8K for gpt-oss), so the
        # web app asks gpt-oss for short reasoning and caps the reply length.
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max_tokens
        self.client = OpenAI(
            base_url=base_url or os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"),
            api_key=api_key or os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY"),
            timeout=timeout, max_retries=0,  # retries are handled below
        )
        self.max_retries = max_retries
        self.max_backoff = max_backoff

    def chat(self, messages, tools=None, json_mode=False, temperature=0.0) -> Reply:
        kwargs: dict[str, Any] = {"model": self.model, "messages": messages,
                                  "temperature": temperature}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        elif json_mode:
            kwargs["response_format"] = {"type": "json_object"}

        for attempt in range(self.max_retries + 1):
            err = None
            for i, model in enumerate(self.models):
                try:
                    extra = {}
                    if self.max_tokens:
                        extra["max_completion_tokens"] = self.max_tokens
                    if self.reasoning_effort and model.startswith("openai/gpt-oss"):
                        extra["reasoning_effort"] = self.reasoning_effort
                    msg = self.client.chat.completions.create(
                        **{**kwargs, "model": model, **extra}).choices[0].message
                    self.last_model = model
                    calls = [ToolCall(c.id, c.function.name, c.function.arguments or "{}")
                             for c in (msg.tool_calls or [])]
                    return Reply(msg.content, calls)
                except Exception as e:  # rate limit, timeout, 5xx
                    err = e
                    status = getattr(e, "status_code", None)
                    if status == 429 or (i > 0 and status in (400, 404) and "model" in str(e).lower()):
                        continue  # this model is busy (or a fallback is retired): try the next
                    break
            status = getattr(err, "status_code", None)
            if attempt == self.max_retries:
                raise err
            if status is not None and status < 500 and status != 429:
                raise err
            time.sleep(min(2 ** attempt * 2, self.max_backoff))
        raise RuntimeError("unreachable")


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_json(text: str | None) -> dict:
    """Models sometimes wrap JSON in markdown fences or add a sentence around it."""
    if not text:
        raise ValueError("empty response")
    cleaned = _FENCE.sub("", text.strip())
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise
        return json.loads(cleaned[start:end + 1])


def _failed_generation(err: Exception) -> str | None:
    """Groq's JSON mode rejects output it can't parse (400 json_validate_failed) but returns
    what the model wrote as error.failed_generation. Often it is fine JSON with a small slip."""
    if "validate JSON" not in str(err) and "json_validate_failed" not in str(err):
        return None
    body = getattr(err, "body", None)
    if isinstance(body, dict):
        body = body.get("error", body)
        if isinstance(body, dict) and body.get("failed_generation"):
            return str(body["failed_generation"])
    return ""


def chat_json(client: ChatClient, messages: list[dict], validate=None, attempts: int = 2) -> dict:
    """Ask for JSON; if it doesn't parse or validate, send the error back and retry once.

    If the provider's JSON mode itself rejects the reply, use the text it rejected when it
    parses, and otherwise ask again without JSON mode and parse the reply ourselves."""
    msgs = list(messages)
    last_err: Exception | None = None
    json_mode = True
    for _ in range(attempts):
        try:
            reply = client.chat(msgs, json_mode=json_mode)
        except Exception as err:
            text = _failed_generation(err)
            if text is None:
                raise
            json_mode = False
            reply = Reply(text, []) if text else client.chat(msgs, json_mode=False)
        try:
            data = parse_json(reply.content)
            if validate:
                validate(data)
            return data
        except (ValueError, KeyError, TypeError) as err:
            last_err = err
            msgs = msgs + [
                {"role": "assistant", "content": reply.content or ""},
                {"role": "user", "content": f"That was not valid: {err}. Reply with only the corrected JSON."},
            ]
    raise ValueError(f"LLM output failed validation: {last_err}")
