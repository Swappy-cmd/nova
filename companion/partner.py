"""The partner loop: Nova works with ChatGPT as an external reasoning
partner without anyone copy/pasting.

    goal -> Nova sends it to ChatGPT (with a protocol) -> ChatGPT replies ->
    Nova's own model reads the reply and ACTS with its normal tools (the same
    confirm gates as always) -> Nova reports the result back -> ChatGPT replies
    -> ... until ChatGPT says NOVA-DONE, the turn limit is hit, an approval is
    needed and nobody answers, or the user says stop.

Design choices:
  - ChatGPT never touches the computer. Its text goes through Nova's model,
    which turns it into tool calls; those are the structured actions, and
    they carry the existing policy (run_command asks, destructive is refused).
  - Every ChatGPT reply has an id + content digest. A reply seen before is
    never acted on twice (item 14).
  - State is persisted atomically after every step so a restart resumes.
  - Every transition is logged with a timestamp ("phase" lines show in
    `ai chat`; `ai partner status` shows the machine state).
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .chatgpt import ChatGPT, ChatGPTError, Reply
from .config import DATA_DIR

log = logging.getLogger("companion.partner")

STATE_FILE = DATA_DIR / "partner.json"
DONE_MARK = "NOVA-DONE"
NEED_USER_MARK = "NOVA-ASK-USER"

PROTOCOL = """You are working with Nova, a local assistant on my Linux laptop that can act: read/find/edit files in my projects, run tests, run shell commands (I confirm each), open apps, type, click, look at the screen, search the web, set reminders. Nova will carry out your instructions and report results back to you automatically, one round at a time, without me copying anything.

Rules for our exchange:
- Give ONE clear step (or a small batch of related steps) per message, concrete enough to execute: exact file paths, exact commands, exact text.
- Nova reports results after each message; wait for that before the next step.
- When the goal is fully achieved, end your message with the single line: NOVA-DONE
- If you need a decision only I (the human) can make, end with the single line: NOVA-ASK-USER
- Keep replies compact; no long essays.

GOAL: {goal}

Start with the first step."""

FOLLOWUP = """Result of your last instruction (from Nova):
{report}

What should I do next? (End with NOVA-DONE when the goal is complete, or NOVA-ASK-USER if you need me.)"""


def _atomic_write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


class Partner:
    def __init__(self, daemon) -> None:
        self.d = daemon
        cfg = getattr(daemon, "cfg", None)
        self.gpt = ChatGPT(cdp_url=f"http://127.0.0.1:{getattr(cfg, 'chatgpt_port', 9222)}",
                           email=getattr(cfg, "chatgpt_email", ""), replies_dir=DATA_DIR / "chatgpt",
                           on_event=lambda s: log.info("phase: chatgpt %s", s))
        self.state: Dict[str, Any] = self._load()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._resume = threading.Event()

    # ------------------------------------------------------------ persistence
    def _load(self) -> dict:
        try:
            return json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}
        except (OSError, ValueError):
            return {}

    def _save(self, **kw) -> None:
        self.state.update(kw)
        self.state["updated"] = time.time()
        _atomic_write(STATE_FILE, self.state)

    # ------------------------------------------------------------ control
    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, goal: str, conversation_url: str = "", max_turns: int = 30) -> str:
        if self.running:
            return "the partner loop is already running; say 'stop the partner loop' first"
        self._stop.clear(); self._resume.clear()
        self.state = {"status": "running", "goal": goal, "conversation_url": conversation_url,
                      "turn": 0, "processed": [], "actions": [], "started": time.time(),
                      "max_turns": max_turns, "last_reply_id": "", "pending_followup": "", "events": []}
        self._save()
        self._thread = threading.Thread(target=self._run, name="partner", daemon=True)
        self._thread.start()
        return f"partner loop started for: {goal}"

    def resume(self) -> str:
        if self.running:
            if self.state.get("status") == "paused":
                self._resume.set(); return "resuming"
            return "already running"
        if not self.state.get("goal"):
            return "nothing to resume"
        self._stop.clear(); self._resume.clear()
        self._save(status="running")
        self._thread = threading.Thread(target=self._run, name="partner", daemon=True)
        self._thread.start()
        return "resumed"

    def stop(self) -> str:
        self._stop.set(); self._resume.set()
        self._save(status="stopped")
        return "partner loop stopping"

    def status(self) -> dict:
        s = dict(self.state)
        s["running"] = self.running
        s["chatgpt_state"] = self.gpt.state
        s["processed_count"] = len(s.get("processed", []))
        s.pop("events", None)
        return s

    # ------------------------------------------------------------ the loop
    def _ev(self, name: str, detail: str = "") -> None:
        line = f"{time.strftime('%H:%M:%S')} {name} {detail}".strip()
        log.info("phase: partner %s %s", name, detail)
        ev = self.state.setdefault("events", [])
        ev.append(line)
        del ev[:-60]

    def _pause(self, why: str) -> None:
        self._ev("PAUSED", why)
        self._save(status="paused", pause_reason=why)
        self.d._announce(f"Partner loop paused: {why}. Say 'resume the partner loop' when you want me to continue.")
        self._resume.wait()
        self._resume.clear()
        if not self._stop.is_set():
            self._save(status="running", pause_reason="")
            self._ev("RESUMED")

    def _run(self) -> None:
        try:
            self.gpt.connect()
            if self.state.get("conversation_url"):
                self.gpt.open_conversation(self.state["conversation_url"])
            self._save(conversation_url=self.gpt.url)
        except ChatGPTError as exc:
            self._ev("ERROR", str(exc)); self._save(status="error", error=str(exc))
            self.d._announce(f"I can't reach ChatGPT: {exc}")
            return
        message = self.state.get("pending_followup") or PROTOCOL.format(goal=self.state["goal"])
        while not self._stop.is_set():
            if self.state["turn"] >= self.state.get("max_turns", 30):
                self._pause(f"reached {self.state['max_turns']} turns")
                if self._stop.is_set():
                    break
                self._save(max_turns=self.state["max_turns"] + 20)
            # ---- send & wait
            try:
                self._ev("MESSAGE_SENT", f"{len(message)} chars")
                self._save(pending_followup=message)
                reply = self.gpt.ask(message, timeout=900)
            except ChatGPTError as exc:
                self._ev("ERROR", str(exc))
                self._pause(f"ChatGPT problem: {exc}")
                if self._stop.is_set():
                    break
                continue
            self._ev("RESPONSE_CAPTURED", f"{len(reply.text)} chars id {reply.id[:8]}")
            # ---- dedupe (item 14)
            if reply.digest in self.state["processed"]:
                self._ev("DUPLICATE_IGNORED", reply.digest)
                message = "That was the same reply as before; I have already handled it. What is the next step?"
                continue
            self.state["processed"].append(reply.digest)
            self._save(last_reply_id=reply.id, pending_followup="")
            # ---- terminal markers
            body = reply.text.strip()
            if NEED_USER_MARK in body:
                self.d._announce("ChatGPT needs a decision from you. Check the conversation, then say 'resume the partner loop'.")
                self._pause("ChatGPT asked for you")
                message = "I'm back. Continue."
                continue
            if DONE_MARK in body:
                self._ev("DONE")
                self._save(status="done")
                self.d._announce("ChatGPT says the goal is complete. Partner loop finished.")
                return
            # ---- act through Nova's own model + tools (the policy lives there)
            self._ev("ACTION_STARTED")
            report, tools_used, needs_user = self.d.partner_act(body)
            self._ev("ACTION_DONE", ", ".join(tools_used) or "no tools")
            self.state["actions"].append({"reply": reply.digest, "tools": tools_used, "at": time.time()})
            self._save(turn=self.state["turn"] + 1)
            if needs_user:
                self._pause("an action needs your approval")
                if self._stop.is_set():
                    break
                report += "\n(The user has now answered; continue.)"
            message = FOLLOWUP.format(report=report)
        self._ev("STOPPED")
        self._save(status="stopped")
