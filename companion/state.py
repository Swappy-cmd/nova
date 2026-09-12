"""Nova's living "current state": a short markdown file, injected into every
turn, that says what Ab is working on right now.

Three memory tiers, deliberately separate:

  about-me.md        who Ab is         - written by Ab, never touched by Nova
  current-state.md   what is going on  - THIS FILE: Nova updates it, Ab may edit it
  memory.sqlite3     what happened     - facts and session summaries, searched by meaning

The file is plain markdown with fixed headings so a human can read and fix
it in any editor. Each bullet under "Recent events" carries a date and is
dropped after RECENT_DAYS.
"""
from __future__ import annotations

import datetime as dt
import re
import threading
from pathlib import Path
from typing import Dict, List, Optional

from .config import CONFIG_DIR

import os
STATE_FILE = Path(os.environ["COMPANION_STATE"]) if os.environ.get("COMPANION_STATE") else CONFIG_DIR / "current-state.md"
SECTIONS = ["Working on", "Priorities", "Active tasks", "Waiting on", "Recent events", "Notes to self"]
MAX_PER_SECTION = 8
RECENT_DAYS = 14

_HEADER = ("# Current state\n"
           "Kept up to date by Nova; edit freely. Empty sections are fine.\n\n")


class State:
    def __init__(self, path: Path = STATE_FILE) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.sections: Dict[str, List[str]] = {s: [] for s in SECTIONS}
        self.load()

    # ------------------------------------------------------------ file
    def load(self) -> None:
        with self._lock:
            self.sections = {s: [] for s in SECTIONS}
            if not self.path.exists():
                return
            current: Optional[str] = None
            for line in self.path.read_text().splitlines():
                m = re.match(r"^##\s+(.*)$", line)
                if m:
                    name = m.group(1).strip()
                    current = name if name in self.sections else None
                    continue
                if current and line.strip().startswith(("-", "*")):
                    self.sections[current].append(line.strip()[1:].strip())
            self._prune_locked()

    def save(self) -> None:
        with self._lock:
            self._prune_locked()
            out = [_HEADER]
            for s in SECTIONS:
                out.append(f"## {s}\n")
                out += [f"- {b}\n" for b in self.sections[s]]
                out.append("\n")
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("".join(out))

    def _prune_locked(self) -> None:
        cutoff = dt.date.today() - dt.timedelta(days=RECENT_DAYS)
        kept = []
        for b in self.sections["Recent events"]:
            m = re.match(r"(\d{4}-\d{2}-\d{2})", b)
            if m and dt.date.fromisoformat(m.group(1)) < cutoff:
                continue
            kept.append(b)
        self.sections["Recent events"] = kept
        for s in SECTIONS:
            self.sections[s] = self.sections[s][-MAX_PER_SECTION:]

    # ------------------------------------------------------------ edits
    def add(self, section: str, text: str) -> str:
        section = self._section(section)
        text = " ".join(text.split()).strip(" -*")
        if not text:
            return "nothing to add"
        if section == "Recent events" and not re.match(r"\d{4}-\d{2}-\d{2}", text):
            text = f"{dt.date.today():%Y-%m-%d} {text}"
        with self._lock:
            for i, b in enumerate(self.sections[section]):
                if _same(b, text):
                    self.sections[section][i] = text
                    break
            else:
                self.sections[section].append(text)
        self.save()
        return f"{section}: added"

    def remove(self, section: str, text: str) -> str:
        section = self._section(section)
        with self._lock:
            before = len(self.sections[section])
            self.sections[section] = [b for b in self.sections[section] if not _same(b, text) and text.lower() not in b.lower()]
            removed = before - len(self.sections[section])
        self.save()
        return f"{section}: removed {removed}" if removed else f"{section}: nothing matched {text!r}"

    def replace(self, section: str, items: List[str]) -> str:
        section = self._section(section)
        with self._lock:
            self.sections[section] = [" ".join(i.split()) for i in items if i.strip()]
        self.save()
        return f"{section}: now {len(items)} item(s)"

    def _section(self, name: str) -> str:
        n = name.strip().lower()
        for s in SECTIONS:
            if s.lower() == n or s.lower().startswith(n) or n in s.lower():
                return s
        raise ValueError(f"unknown section {name!r}; use one of {', '.join(SECTIONS)}")

    # ------------------------------------------------------------ views
    def as_prompt(self) -> str:
        with self._lock:
            parts = []
            for s in SECTIONS:
                if self.sections[s]:
                    parts.append(f"{s}: " + "; ".join(self.sections[s]))
        return "\n".join(parts) if parts else "(nothing recorded yet)"

    def as_text(self) -> str:
        with self._lock:
            return "".join(f"{s}:\n" + "".join(f"  - {b}\n" for b in self.sections[s]) for s in SECTIONS if self.sections[s]) or "(empty)\n"

    def empty(self) -> bool:
        return not any(self.sections.values())


def _same(a: str, b: str) -> bool:
    na, nb = re.sub(r"\W+", " ", a.lower()).strip(), re.sub(r"\W+", " ", b.lower()).strip()
    if na == nb:
        return True
    wa, wb = set(na.split()), set(nb.split())
    return len(wa & wb) / max(1, len(wa | wb)) > 0.7
