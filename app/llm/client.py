"""Unified OpenAI-compatible HTTP client with streaming, thinking toggle, and vision support."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import httpx

from app.config import AppConfig

logger = logging.getLogger("explainer.llm.client")

THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def strip_thinking_tags(text: str) -> tuple[str, str]:
    """Split <think>...</think> reasoning traces from final answer text."""
    thoughts: list[str] = []
    for match in THINK_BLOCK_RE.finditer(text):
        thoughts.append(match.group(1).strip())
    cleaned = THINK_BLOCK_RE.sub("", text).strip()
    # Handle unclosed <think> if max_tokens cut mid-thought
    if "<think>" in cleaned and "</think>" not in cleaned:
        before, _, after = cleaned.partition("<think>")
        thoughts.append(after.strip())
        cleaned = before.strip()
    return cleaned, "\n".join(thoughts).strip()


@dataclass
class ChatResult:
    content: str
    reasoning: str
    elapsed_seconds: float
    completion_tokens: int
    tokens_per_second: float


class LLMClient:
    """OpenAI-compatible /v1/chat/completions client supporting streaming & thinking toggle."""

    def __init__(self, config: AppConfig, model_name: str | None = None) -> None:
        self.config = config
        self.base_url = config.llm_base_url.rstrip("/")
        self.model_name = model_name or config.model_id
        self._supports_template_kwargs: bool | None = None

    def set_model_name(self, model_name: str) -> None:
        self.model_name = model_name

    def check_models(self) -> list[str]:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(f"{self.base_url}/models")
            resp.raise_for_status()
            data = resp.json()
            ids = [m["id"] for m in data.get("data", []) if "id" in m]
            if ids and self.model_name not in ids:
                self.model_name = ids[0]
            return ids

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        enable_thinking: bool,
        reasoning_effort: str | None,
        temperature: float,
        max_tokens: int,
        stream: bool,
        include_template_kwargs: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if include_template_kwargs:
            kwargs: dict[str, Any] = {"enable_thinking": enable_thinking}
            if enable_thinking and reasoning_effort:
                kwargs["reasoning_effort"] = reasoning_effort
            payload["chat_template_kwargs"] = kwargs
        return payload

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        stream: bool = True,
        on_token: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ChatResult:
        """Send chat completion request, retrying without chat_template_kwargs if rejected."""
        use_kwargs = self._supports_template_kwargs is not False
        try:
            return self._do_chat(
                messages,
                enable_thinking=enable_thinking,
                reasoning_effort=reasoning_effort,
                temperature=temperature,
                max_tokens=max_tokens,
                stream=stream,
                include_template_kwargs=use_kwargs,
                on_token=on_token,
                cancel_event=cancel_event,
            )
        except httpx.HTTPStatusError as exc:
            if use_kwargs and exc.response.status_code in (400, 422):
                logger.warning(
                    "LLM server rejected chat_template_kwargs (%s); retrying without it.",
                    exc.response.status_code,
                )
                self._supports_template_kwargs = False
                return self._do_chat(
                    messages,
                    enable_thinking=enable_thinking,
                    reasoning_effort=reasoning_effort,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=stream,
                    include_template_kwargs=False,
                    on_token=on_token,
                    cancel_event=cancel_event,
                )
            raise

    def _do_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        enable_thinking: bool,
        reasoning_effort: str | None,
        temperature: float,
        max_tokens: int,
        stream: bool,
        include_template_kwargs: bool,
        on_token: Callable[[str], None] | None,
        cancel_event: threading.Event | None,
    ) -> ChatResult:
        url = f"{self.base_url}/chat/completions"
        timeout_s = float(self.config.serving.get("request_timeout_seconds", 240))
        payload = self._build_payload(
            messages,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=stream,
            include_template_kwargs=include_template_kwargs,
        )

        start = time.perf_counter()
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        usage_tokens = 0

        if not stream:
            with httpx.Client(timeout=timeout_s) as client:
                resp = client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            raw_content = msg.get("content") or ""
            raw_reason = msg.get("reasoning_content") or ""
            usage_tokens = int((data.get("usage") or {}).get("completion_tokens") or 0)
            cleaned, inline_reason = strip_thinking_tags(raw_content)
            combined_reason = "\n".join(p for p in [raw_reason, inline_reason] if p)
            elapsed = max(1e-4, time.perf_counter() - start)
            toks = usage_tokens or max(1, len(raw_content.split()))
            if on_token and cleaned:
                on_token(cleaned)
            return ChatResult(
                content=cleaned,
                reasoning=combined_reason,
                elapsed_seconds=elapsed,
                completion_tokens=toks,
                tokens_per_second=toks / elapsed,
            )

        with httpx.Client(timeout=timeout_s) as client:
            with client.stream("POST", url, json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if cancel_event is not None and cancel_event.is_set():
                        raise InterruptedError("Generation cancelled by user.")
                    if not line:
                        continue
                    if line.startswith("data:"):
                        data_str = line[5:].strip()
                    else:
                        continue
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    if "usage" in chunk and chunk["usage"]:
                        usage_tokens = int(chunk["usage"].get("completion_tokens") or usage_tokens)
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    r_tok = delta.get("reasoning_content") or ""
                    if r_tok:
                        reasoning_parts.append(r_tok)
                    tok = delta.get("content") or ""
                    if tok:
                        content_parts.append(tok)
                        if on_token:
                            on_token(tok)

        raw_text = "".join(content_parts)
        cleaned, inline_reason = strip_thinking_tags(raw_text)
        combined_reason = "".join(reasoning_parts).strip()
        if inline_reason:
            combined_reason = "\n".join(p for p in [combined_reason, inline_reason] if p)
        elapsed = max(1e-4, time.perf_counter() - start)
        approx_tokens = usage_tokens or max(1, int(len(raw_text) / 3.8))
        return ChatResult(
            content=cleaned,
            reasoning=combined_reason,
            elapsed_seconds=elapsed,
            completion_tokens=approx_tokens,
            tokens_per_second=approx_tokens / elapsed,
        )

    def benchmark_tokens_per_sec(self) -> ChatResult:
        """Warm up kernel caches once, then send a concise probe for steady-state tok/s."""
        self.check_models()
        self.chat(
            [{"role": "user", "content": "Say OK."}],
            enable_thinking=False,
            temperature=0.0,
            max_tokens=8,
            stream=False,
        )
        return self.chat(
            [
                {"role": "system", "content": "You are concise."},
                {"role": "user", "content": "Explain why 2 + 2 = 4 in one clear sentence."},
            ],
            enable_thinking=False,
            temperature=0.0,
            max_tokens=64,
            stream=False,
        )
