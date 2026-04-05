"""OpenAI-compatible async client for the local vLLM server.

The vLLM server exposes the OpenAI Chat Completions API at:
  http://{host}:{port}/v1/chat/completions

LoRA adapters are selected per-request via the `model` field, which vLLM
routes to the correct adapter when --enable-lora is set.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import yaml


def load_config() -> dict:
    return yaml.safe_load(Path("configs/model.yaml").read_text())


class VLLMClient:
    """Async client for local vLLM inference."""

    def __init__(self, cfg: dict | None = None) -> None:
        self.cfg = cfg or load_config()
        host = self.cfg["vllm_host"]
        port = self.cfg["vllm_port"]
        self.base_url = f"http://{host}:{port}/v1"
        self._client = httpx.AsyncClient(timeout=600.0)

    @property
    def default_model(self) -> str:
        return self.cfg["model_name"]

    async def chat(
        self,
        messages: list[dict],
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stop: list[str] | None = None,
        extra: dict | None = None,
    ) -> dict:
        """Single chat completion. Returns the full response dict."""
        payload: dict[str, Any] = {
            "model": model or self.default_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if stop:
            payload["stop"] = stop
        if extra:
            payload.update(extra)

        resp = await self._client.post(
            f"{self.base_url}/chat/completions",
            json=payload,
        )
        resp.raise_for_status()
        return resp.json()

    async def chat_text(
        self,
        messages: list[dict],
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        stop: list[str] | None = None,
    ) -> str:
        """Convenience: returns just the assistant text."""
        data = await self.chat(messages, model, temperature, max_tokens, stop)
        return data["choices"][0]["message"]["content"]

    async def stream_chat(
        self,
        messages: list[dict],
        model: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> AsyncIterator[str]:
        """Streaming chat completion, yields text chunks."""
        payload = {
            "model": model or self.default_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        async with self._client.stream(
            "POST",
            f"{self.base_url}/chat/completions",
            json=payload,
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str.strip() == "[DONE]":
                    break
                chunk = json.loads(data_str)
                delta = chunk["choices"][0].get("delta", {})
                if text := delta.get("content"):
                    yield text

    async def health(self) -> bool:
        """Return True if vLLM server is reachable."""
        try:
            resp = await self._client.get(f"{self.base_url}/models", timeout=5.0)
            return resp.status_code == 200
        except Exception:
            return False

    async def list_models(self) -> list[str]:
        """Return loaded model/adapter IDs."""
        resp = await self._client.get(f"{self.base_url}/models")
        resp.raise_for_status()
        return [m["id"] for m in resp.json().get("data", [])]

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "VLLMClient":
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()
