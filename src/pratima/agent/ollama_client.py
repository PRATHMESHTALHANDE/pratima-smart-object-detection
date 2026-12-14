"""Ollama client wrapper enforcing CPU safety on 4 GB GPUs and clean JSON output."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _env_num_gpu() -> int:
    raw = (os.getenv("OLLAMA_NUM_GPU") or "0").strip()
    return int(raw) if raw else 0


def strip_thinking_blocks(text: str) -> str:
    """Remove any <think>...</think> reasoning tags emitted by Qwen3.5."""
    return THINK_BLOCK_RE.sub("", text).strip()


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract first JSON object from model output."""
    cleaned = strip_thinking_blocks(text)
    if cleaned.startswith("```"):
        lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in model output: {cleaned[:200]}")
    return dict(json.loads(cleaned[start : end + 1]))


@dataclass(frozen=True)
class OllamaConfig:
    """Runtime settings for local Ollama calls."""

    base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen3.5:4b"))
    num_gpu: int = field(default_factory=_env_num_gpu)


class OllamaClientWrapper:
    """Thin wrapper around ollama.Client with think=False and CPU VRAM protection."""

    def __init__(self, config: OllamaConfig | None = None) -> None:
        self.config = config or OllamaConfig()
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            import ollama

            self._client = ollama.Client(host=self.config.base_url)
        return self._client

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "options": {"num_gpu": self.config.num_gpu, "temperature": 0.0},
            "format": schema if schema is not None else "json",
            "think": False,
        }
        try:
            resp = client.chat(**kwargs)
        except TypeError:
            kwargs.pop("think", None)
            resp = client.chat(**kwargs)

        content = resp["message"]["content"] if isinstance(resp, dict) else resp.message.content
        return extract_json_object(str(content))

    def ask_vision_yes_no(self, image_path: Path, question: str) -> tuple[bool, str]:
        """Ask qwen3.5:4b vision a binary question on a single object crop."""
        schema = {
            "type": "object",
            "properties": {
                "matched": {"type": "boolean"},
                "rationale": {"type": "string"},
            },
            "required": ["matched", "rationale"],
        }
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": self.config.model,
            "messages": [
                {
                    "role": "system",
                    "content": "You inspect cropped object images and answer strictly in JSON.",
                },
                {
                    "role": "user",
                    "content": question,
                    "images": [str(image_path)],
                },
            ],
            "options": {"num_gpu": self.config.num_gpu, "temperature": 0.0},
            "format": schema,
            "think": False,
        }
        try:
            resp = client.chat(**kwargs)
        except TypeError:
            kwargs.pop("think", None)
            resp = client.chat(**kwargs)

        content = resp["message"]["content"] if isinstance(resp, dict) else resp.message.content
        parsed = extract_json_object(str(content))
        return bool(parsed.get("matched", False)), str(parsed.get("rationale", ""))
