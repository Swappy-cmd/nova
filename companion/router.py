"""The tool router: a small model that picks ONE tool name (or none) from a
compact, Nova-built state snapshot plus the current request.

    Nova state ──► snapshot + request ──► small model ──► {"tool": ..., "confidence": ...}
                                                              │
                                    Nova validates strictly ──┘──► the reasoning model is
                                                                   offered only that tool

What the router is NOT: it never sees the conversation, never executes
anything, never decides permissions. Its answer is advisory; the daemon owns
the tool list it hands to the reasoning model and every approval gate stays
where it is (in the tool handlers).

Malformed JSON, unknown tools, bad confidence or low confidence all fall back
to "offer the full toolset" - exactly today's behaviour - so a bad router can
only cost a few tokens, never correctness.

Resource behaviour: its own Ollama client with a short keep_alive (unloaded
after idle) and partial GPU offload (num_gpu), so the 27B stays resident and
the two never compete for the whole card.
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from typing import List, Optional

from .llm import LlmError, Ollama

log = logging.getLogger("companion.router")

NONE, SEVERAL = "none", "several"          # pseudo-choices the router may return

SYSTEM = ("You are a tool router for a personal assistant. Read the state snapshot and the request. "
          "Choose the single best tool name from available_tools for the request; answer \"none\" if the request is "
          "plain conversation or a question the assistant can answer from what it knows; answer \"several\" only if "
          "the request clearly needs two or more different tools. Reply with JSON only, exactly of the form "
          "{\"tool\": \"<name>\", \"confidence\": <0.0-1.0>} and nothing else.")


@dataclass
class Decision:
    tool: Optional[str]          # a tool name, "none", "several", or None when invalid
    confidence: float
    raw: str
    model: str = ""
    error: str = ""
    took_s: float = 0.0

    @property
    def ok(self) -> bool:
        return self.tool is not None and not self.error


def build_snapshot(goal: str, active_files: List[str], available_tools: List[str], pending_approval: bool) -> dict:
    """Deterministic, compact, Nova-owned. No conversation history."""
    return {
        "goal": (goal or "")[:160],
        "active_files": [f[-120:] for f in active_files[:8]],
        "available_tools": list(available_tools),
        "pending_approval": bool(pending_approval),
    }


def parse_decision(raw: str, available: List[str]) -> Decision:
    """Strict: JSON object with a string `tool` in the allowed set and a
    numeric `confidence` in [0, 1]. Anything else is an error decision."""
    text = raw.strip()
    try:
        obj = json.loads(text)                        # the whole output must be the JSON value
    except ValueError as whole_exc:
        m = re.search(r"\{.*\}", text, re.S)        # tolerate only fences/prose AROUND a complete object
        if not m:
            return Decision(None, 0.0, raw, error=("malformed JSON: " + str(whole_exc)) if "{" in text else "no JSON object in output")
        try:
            obj = json.loads(m.group(0))
        except ValueError as exc:
            return Decision(None, 0.0, raw, error=f"malformed JSON: {exc}")
    if not isinstance(obj, dict):
        return Decision(None, 0.0, raw, error="JSON is not an object")
    tool = obj.get("tool")
    conf = obj.get("confidence")
    if not isinstance(tool, str) or not tool.strip():
        return Decision(None, 0.0, raw, error="missing or non-string tool")
    tool = tool.strip()
    if tool not in available and tool not in (NONE, SEVERAL):
        return Decision(None, 0.0, raw, error=f"unknown tool {tool!r}")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)):
        return Decision(None, 0.0, raw, error="missing or non-numeric confidence")
    conf = float(conf)
    if conf != conf or conf < 0.0 or conf > 1.0:     # NaN or out of range
        return Decision(None, 0.0, raw, error=f"confidence out of range: {conf}")
    return Decision(tool, conf, raw)


class Router:
    def __init__(self, base: str, model: str, keep_alive: str = "10m", num_gpu: int = 99,
                 min_confidence: float = 0.6, num_ctx: int = 4096) -> None:
        self.llm = Ollama(base, model, keep_alive)
        self.num_gpu = num_gpu
        self.num_ctx = num_ctx
        self.min_confidence = min_confidence
        self.last: Optional[Decision] = None

    @property
    def model(self) -> str:
        return self.llm.model

    def route(self, snapshot: dict, request: str, tool_descriptions: dict, same_as_reasoning: bool = False) -> Decision:
        """One small, JSON-only inference. Never raises: failures come back as
        Decision(error=...) so the caller falls back to the full toolset."""
        available = snapshot["available_tools"]
        catalogue = "\n".join(f"- {n}: {tool_descriptions.get(n, '')[:50]}" for n in available)   # ~1.1k tokens for 45 tools
        user = (f"STATE:\n{json.dumps(snapshot, ensure_ascii=False)}\n\nTOOL CATALOGUE:\n{catalogue}\n"
                f"- none: no tool, just talk\n- several: needs more than one tool\n\nREQUEST: {request[:600]}")
        t0 = time.monotonic()
        raw, model = "", ""
        try:
            for chunk in self.llm.chat_stream(
                    [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}],
                    # num_gpu changes force Ollama to reload a model; when the router IS the
                    # reasoning model (user switched to the small one) keep its settings.
                    options={"temperature": 0, "num_predict": 60,
                             **({} if same_as_reasoning else {"num_gpu": self.num_gpu, "num_ctx": self.num_ctx})},
                    format_json=True):
                if "content" in chunk:
                    raw += chunk["content"]
                if "done" in chunk:
                    model = chunk["done"].get("model") or ""
        except LlmError as exc:
            d = Decision(None, 0.0, raw, model, error=f"router inference failed: {exc}", took_s=time.monotonic() - t0)
            log.warning("router: %s", d.error)
            self.last = d
            return d
        d = parse_decision(raw, available)
        d.model, d.took_s = model, time.monotonic() - t0
        if d.ok and d.confidence < self.min_confidence:
            d.error = f"low confidence {d.confidence:.2f} < {self.min_confidence}"
        log.info("router[%s]: %s conf=%.2f in %.2fs%s", d.model or self.model, d.tool, d.confidence, d.took_s,
                 f" ({d.error})" if d.error else "")
        self.last = d
        return d

    def unload(self) -> None:
        self.llm.unload(self.llm.model)
