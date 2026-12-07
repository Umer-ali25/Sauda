"""Minimal chat-model client for any OpenAI-compatible endpoint.

We use the `openai` SDK directly instead of `langchain_openai.ChatOpenAI` because Gemini 3
models attach a `thought_signature` (in `extra_content`) to every tool call and reject the
next request unless it is sent back unchanged; ChatOpenAI drops that field. This client
keeps provider-specific tool-call extras in `AIMessage.additional_kwargs` and replays them.

It implements the two methods the agent graph needs: `bind_tools(tools)` and
`invoke(messages) -> AIMessage`.
"""

import json
import threading
import time
from collections import deque
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from openai import OpenAI

from sauda.config import Role, get_settings

_EXTRAS_KEY = "tool_call_extras"  # additional_kwargs key: {tool_call_id: extra_content}


class RateLimiter:
    """Sliding-window requests-per-minute cap, shared by all threads using one model."""

    _limiters: dict[str, "RateLimiter"] = {}
    _registry_lock = threading.Lock()

    def __init__(self, rpm: int) -> None:
        self.rpm = rpm
        self.calls: deque[float] = deque()
        self.lock = threading.Lock()

    @classmethod
    def for_model(cls, model: str, rpm: int) -> "RateLimiter | None":
        if rpm <= 0:
            return None
        with cls._registry_lock:
            if model not in cls._limiters:
                cls._limiters[model] = cls(rpm)
            return cls._limiters[model]

    def acquire(self) -> None:
        while True:
            with self.lock:
                now = time.monotonic()
                while self.calls and now - self.calls[0] > 60:
                    self.calls.popleft()
                if len(self.calls) < self.rpm:
                    self.calls.append(now)
                    return
                wait = 60 - (now - self.calls[0]) + 0.05
            time.sleep(wait)


def to_openai_payload(messages: list[BaseMessage]) -> list[dict]:
    out: list[dict] = []
    for m in messages:
        if isinstance(m, SystemMessage):
            out.append({"role": "system", "content": m.content})
        elif isinstance(m, HumanMessage):
            out.append({"role": "user", "content": m.content})
        elif isinstance(m, AIMessage):
            msg: dict[str, Any] = {"role": "assistant", "content": m.content or ""}
            if m.tool_calls:
                extras = m.additional_kwargs.get(_EXTRAS_KEY, {})
                msg["tool_calls"] = []
                for c in m.tool_calls:
                    call = {
                        "id": c["id"],
                        "type": "function",
                        "function": {"name": c["name"], "arguments": json.dumps(c["args"])},
                    }
                    if c["id"] in extras:
                        call["extra_content"] = extras[c["id"]]
                    msg["tool_calls"].append(call)
            out.append(msg)
        elif isinstance(m, ToolMessage):
            out.append({"role": "tool", "tool_call_id": m.tool_call_id, "content": m.content})
    return out


def from_openai_message(raw: dict) -> AIMessage:
    tool_calls, invalid, extras = [], [], {}
    for n, c in enumerate(raw.get("tool_calls") or []):
        call_id = c.get("id") or f"call_{n}"
        fn = c.get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments are not an object")
            tool_calls.append({"name": fn.get("name", ""), "args": args, "id": call_id})
        except (json.JSONDecodeError, ValueError) as exc:
            invalid.append(
                {
                    "name": fn.get("name"),
                    "args": fn.get("arguments"),
                    "id": call_id,
                    "error": str(exc),
                    "type": "invalid_tool_call",
                }
            )
        if c.get("extra_content"):
            extras[call_id] = c["extra_content"]
    return AIMessage(
        content=raw.get("content") or "",
        tool_calls=tool_calls,
        invalid_tool_calls=invalid,
        additional_kwargs={_EXTRAS_KEY: extras} if extras else {},
    )


class ChatClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        temperature: float = 0.3,
        timeout: float = 180,
        max_retries: int = 6,
        tools: list[dict] | None = None,
        extra_body: dict | None = None,
        rpm: int = 0,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.tools = tools
        self.extra_body = extra_body
        self.limiter = RateLimiter.for_model(model, rpm)
        self._client = OpenAI(
            base_url=base_url, api_key=api_key, timeout=timeout, max_retries=max_retries
        )

    def bind_tools(self, tools: list[dict]) -> "ChatClient":
        bound = object.__new__(ChatClient)
        bound.__dict__ = {**self.__dict__, "tools": tools}
        return bound

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": to_openai_payload(messages),
            "temperature": self.temperature,
        }
        if self.tools:
            kwargs["tools"] = self.tools
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        if self.limiter:
            self.limiter.acquire()
        resp = self._client.chat.completions.create(**kwargs)
        if not resp.choices:
            return AIMessage(content="")
        return from_openai_message(resp.choices[0].message.model_dump(exclude_none=True))


def make_chat_model(
    role: Role, temperature: float = 0.3, model: str | None = None, pick: int = 0, **kwargs
) -> ChatClient:
    """Chat model on a role's endpoint.

    `model` overrides the role's model name. If the role is configured with a pool of
    models (comma-separated), `pick` chooses one round-robin, e.g. by scenario index.
    """
    cfg = get_settings().llm(role)
    return ChatClient(
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        model=model or cfg.models[pick % len(cfg.models)],
        temperature=temperature,
        rpm=cfg.rpm,
        **kwargs,
    )
