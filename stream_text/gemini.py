from __future__ import annotations

import json
from collections.abc import AsyncIterable, Iterable, Iterator
from typing import Any

import httpx

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_SYSTEM_INSTRUCTION = (
    "Respond in plain text for text-to-speech. Do not use Markdown, headings, "
    "bullet lists, numbered lists, tables, code fences, bold or italic markers, "
    "links, or other formatting symbols."
)


class GeminiStreamError(RuntimeError):
    pass


def iter_sse_data(lines: Iterable[str]) -> Iterator[str]:
    """Yield complete SSE data payloads from line-oriented Server-Sent Events."""
    data_lines: list[str] = []
    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if not line:
            if data_lines:
                yield "\n".join(data_lines)
                data_lines.clear()
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())

    if data_lines:
        yield "\n".join(data_lines)


async def aiter_sse_data(lines: AsyncIterable[str]) -> AsyncIterable[str]:
    data_lines: list[str] = []
    async for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if not line:
            if data_lines:
                yield "\n".join(data_lines)
                data_lines.clear()
            continue
        if line.startswith(":"):
            continue
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())

    if data_lines:
        yield "\n".join(data_lines)


def extract_text_delta(payload: str) -> str:
    """Return concatenated Gemini text parts from one JSON SSE payload."""
    if payload == "[DONE]":
        return ""

    try:
        event: dict[str, Any] = json.loads(payload)
    except json.JSONDecodeError:
        return ""

    texts: list[str] = []
    for candidate in event.get("candidates", []) or []:
        content = candidate.get("content") or {}
        for part in content.get("parts", []) or []:
            text = part.get("text")
            if isinstance(text, str):
                texts.append(text)
    return "".join(texts)


def extract_text_deltas_from_sse(lines: Iterable[str]) -> Iterator[str]:
    for payload in iter_sse_data(lines):
        text = extract_text_delta(payload)
        if text:
            yield text


class GeminiClient:
    def __init__(
        self,
        api_key: str,
        model: str,
        *,
        base_url: str = GEMINI_API_BASE,
        timeout: float | None = None,
        system_instruction: str | None = DEFAULT_SYSTEM_INSTRUCTION,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.system_instruction = system_instruction

    async def stream_text(self, prompt: str) -> AsyncIterable[str]:
        url = f"{self.base_url}/models/{self.model}:streamGenerateContent"
        payload = build_stream_generate_content_payload(
            prompt,
            system_instruction=self.system_instruction,
        )
        headers = {
            "x-goog-api-key": self.api_key,
            "Accept": "text/event-stream",
        }
        timeout = httpx.Timeout(self.timeout) if self.timeout is not None else None

        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST",
                url,
                params={"alt": "sse"},
                headers=headers,
                json=payload,
            ) as response:
                try:
                    response.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    text = await response.aread()
                    detail = text.decode("utf-8", errors="replace")
                    raise GeminiStreamError(
                        f"Gemini request failed: {response.status_code} {detail}"
                    ) from exc

                async for payload_text in aiter_sse_data(response.aiter_lines()):
                    delta = extract_text_delta(payload_text)
                    if delta:
                        yield delta


def build_stream_generate_content_payload(
    prompt: str,
    *,
    system_instruction: str | None = DEFAULT_SYSTEM_INSTRUCTION,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "contents": [
            {
                "role": "user",
                "parts": [{"text": prompt}],
            }
        ],
    }
    if system_instruction:
        payload["systemInstruction"] = {
            "parts": [{"text": system_instruction}],
        }
    return payload
