"""Ollama chat with streaming, thinking, tools and images."""
from __future__ import annotations

import json
import logging
from typing import Callable, Dict, Iterator, List, Optional

import httpx

log = logging.getLogger("companion.llm")


class LlmError(Exception):
    pass


class Ollama:
    def __init__(self, base: str, model: str, keep_alive: str = "30m") -> None:
        self.base = base.rstrip("/")
        self.model = model
        self.keep_alive = keep_alive

    def alive(self) -> bool:
        try:
            return httpx.get(f"{self.base}/api/version", timeout=3).status_code == 200
        except Exception:
            return False

    def installed(self) -> List[dict]:
        """[{name, size_gb, tools, vision}] for every installed model."""
        out = []
        try:
            tags = httpx.get(f"{self.base}/api/tags", timeout=5).json().get("models", [])
        except Exception:
            return out
        for m in tags:
            caps = []
            try:
                caps = httpx.post(f"{self.base}/api/show", json={"model": m["name"]}, timeout=10).json().get("capabilities", [])
            except Exception:
                pass
            out.append({"name": m["name"], "size_gb": round(m.get("size", 0) / 1e9, 1),
                        "tools": "tools" in caps, "vision": "vision" in caps, "embedding": "embedding" in caps})
        return out

    def loaded_models(self) -> List[str]:
        try:
            return [m["name"] for m in httpx.get(f"{self.base}/api/ps", timeout=5).json().get("models", [])]
        except Exception:
            return []

    def unload(self, model: Optional[str] = None) -> None:
        """Ask Ollama to drop the model from VRAM now."""
        for m in ([model] if model else self.loaded_models()):
            try:
                r = httpx.post(f"{self.base}/api/generate", json={"model": m, "keep_alive": 0}, timeout=30)
                if r.status_code != 200:   # embedding models only answer /api/embed
                    httpx.post(f"{self.base}/api/embed", json={"model": m, "input": "", "keep_alive": 0}, timeout=30)
            except Exception as exc:
                log.warning("unload %s: %s", m, exc)

    def warm(self) -> None:
        try:
            httpx.post(f"{self.base}/api/generate",
                       json={"model": self.model, "keep_alive": self.keep_alive}, timeout=600)
        except Exception as exc:
            log.warning("warm %s: %s", self.model, exc)

    def chat_stream(self, messages: List[dict], tools: Optional[List[dict]] = None,
                    think: bool = False, images_for_last: Optional[List[str]] = None,
                    options: Optional[dict] = None, stop: Optional[Callable[[], bool]] = None,
                    format_json: bool = False) -> Iterator[dict]:
        """Yield chunks: {"content": str} | {"thinking": str} | {"tool_calls": [...]} | {"done": stats}."""
        msgs = [dict(m) for m in messages]
        if images_for_last:
            msgs[-1]["images"] = images_for_last
        body = {"model": self.model, "messages": msgs, "stream": True, "think": think,
                "keep_alive": self.keep_alive, "options": options or {}}
        if tools:
            body["tools"] = tools
        if format_json:
            body["format"] = "json"          # Ollama constrains the output to valid JSON
        try:
            with httpx.stream("POST", f"{self.base}/api/chat", json=body, timeout=httpx.Timeout(600, connect=10)) as r:
                if r.status_code != 200:
                    raise LlmError(f"ollama {r.status_code}: {r.read().decode(errors='replace')[:300]}")
                for line in r.iter_lines():
                    if not line:
                        continue
                    if stop and stop():
                        return
                    d = json.loads(line)
                    if "error" in d:
                        raise LlmError(d["error"])
                    m = d.get("message", {})
                    if m.get("thinking"):
                        yield {"thinking": m["thinking"]}
                    if m.get("content"):
                        yield {"content": m["content"]}
                    if m.get("tool_calls"):
                        yield {"tool_calls": m["tool_calls"]}
                    if d.get("done"):
                        # `model` is what the server generated with - the ground truth for switching
                        yield {"done": {k: d.get(k) for k in ("model", "eval_count", "eval_duration",
                                                              "prompt_eval_count", "load_duration")}}
        except httpx.HTTPError as exc:
            raise LlmError(f"ollama unreachable: {exc}")

    def complete(self, prompt: str, system: str = "", model: Optional[str] = None,
                 max_tokens: int = 400) -> str:
        """One-shot, no tools, no thinking - for background jobs."""
        body = {"model": model or self.model, "stream": False, "think": False,
                "keep_alive": self.keep_alive,
                "messages": ([{"role": "system", "content": system}] if system else []) +
                            [{"role": "user", "content": prompt}],
                "options": {"num_predict": max_tokens, "temperature": 0.2}}
        try:
            r = httpx.post(f"{self.base}/api/chat", json=body, timeout=300)
            r.raise_for_status()
            return r.json()["message"]["content"].strip()
        except httpx.HTTPError as exc:
            raise LlmError(f"ollama: {exc}")
