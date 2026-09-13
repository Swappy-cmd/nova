"""Voice shortcuts ("macros"): a phrase you say -> a fixed list of actions,
run by the daemon *without* the model. Deterministic, instant, and exactly
the same every time - the right tool for "hands off the keyboard" or
"open quick settings".

Stored in ~/.config/companion/shortcuts.json as {"phrase": ["action", ...]}.

Actions (one string each):
    press KEYS          press a key combo: "press super+s", "press ctrl+alt+t"
    type TEXT           type text with the keyboard
    say TEXT            speak
    control on|off      keyboard/mouse control (live, no restart)
    mute | unmute
    open APP            launch an app or URL, like the open_app tool
    config KEY VALUE    change a setting (saved; most need a restart)
    ask TEXT            send TEXT to the model as if you said it
    wait SECONDS
"""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .config import CONFIG_DIR

import os
FILE = Path(os.environ["COMPANION_SHORTCUTS"]) if os.environ.get("COMPANION_SHORTCUTS") else CONFIG_DIR / "shortcuts.json"

DEFAULTS: Dict[str, List[str]] = {
    "hands off keyboard":   ["control off", "say Hands off."],
    "hands off the keyboard": ["control off", "say Hands off."],
    "hands off":            ["control off", "say Hands off."],       # "Nova, hands off" - the filler strip removes the name
    "hands off the mouse":  ["control off", "say Hands off."],
    "hands off my computer": ["control off", "say Hands off."],
    "stop controlling":     ["control off", "say Hands off."],
    "hands on keyboard":    ["control on", "say Hands on."],
    "hands on the keyboard": ["control on", "say Hands on."],
    "hands on":             ["control on", "say Hands on."],
    "you can use the keyboard": ["control on", "say Hands on."],
    "stop listening":       ["mute", "say Muted. Press the mute key or say nothing - I'll come back when you unmute."],
    "go to sleep":          ["mute", "say Muted."],
    "open quick settings":  ["press super+s"],          # the top-right panel: wifi, bluetooth, power mode
    "close quick settings": ["press escape"],
    "open notifications":   ["press super+v"],
    "show overview":        ["press super"],             # Activities: windows + search
    "open overview":        ["press super"],
    "show apps":            ["press super+a"],           # the app grid
    "open app grid":        ["press super+a"],
    "open terminal":        ["open terminal"],
    "open settings app":    ["open settings"],
    "show desktop":         ["press super+d"],
    "switch window":        ["press alt+tab"],
    "go back":              ["press escape"],
}

_FILLER = re.compile(r"^(?:(?:hey|ok|okay|hi)\s+)?(?:nova[,!]?\s+)?(?:please\s+|can you\s+|could you\s+|would you\s+)?(.*?)(?:\s+please|\s+now)?[.!?]*$", re.I)


def normalise(text: str) -> str:
    t = re.sub(r"[^\w\s'+-]", " ", text.lower())
    t = re.sub(r"\s+", " ", t).strip()
    m = _FILLER.match(t)
    return (m.group(1) if m else t).strip()


class Macros:
    def __init__(self, path: Path = FILE) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.items: Dict[str, List[str]] = {}
        self.load()

    def load(self) -> None:
        with self._lock:
            if self.path.exists():
                try:
                    data = json.loads(self.path.read_text())
                    self.removed = set(data.pop("_removed_builtins", []))
                    self.items = {normalise(k): [str(a) for a in v] for k, v in data.items() if isinstance(v, list)}
                    # built-ins come back unless the user removed them on purpose
                    for k, v in DEFAULTS.items():
                        if k not in self.items and k not in self.removed:
                            self.items[k] = list(v)
                    return
                except (OSError, ValueError):
                    pass
            self.removed = set()
            self.items = dict(DEFAULTS)
            self._save_locked()

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = dict(self.items)
        if getattr(self, "removed", None):
            data["_removed_builtins"] = sorted(self.removed)
        self.path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")

    def match(self, text: str) -> Optional[Tuple[str, List[str]]]:
        """Exact phrase after normalisation; also 'phrase' followed by nothing but filler."""
        t = normalise(text)
        if not t:
            return None
        with self._lock:
            if t in self.items:
                return t, list(self.items[t])
            # allow the phrase at the start when the rest is short filler ("open quick settings for me")
            for phrase, actions in self.items.items():
                if t.startswith(phrase + " ") and len(t) - len(phrase) <= 12:
                    return phrase, list(actions)
        return None

    def add(self, phrase: str, actions: List[str]) -> str:
        p = normalise(phrase)
        if not p or not actions:
            return "need a phrase and at least one action"
        bad = [a for a in actions if a.split(" ", 1)[0].lower() not in
               ("press", "type", "say", "control", "mute", "unmute", "open", "config", "ask", "wait")]
        if bad:
            return f"unknown action(s): {', '.join(bad)}"
        with self._lock:
            self.items[p] = [a.strip() for a in actions]
            self._save_locked()
        return f"shortcut saved: say '{p}' -> {' ; '.join(actions)}"

    def remove(self, phrase: str) -> bool:
        p = normalise(phrase)
        with self._lock:
            ok = self.items.pop(p, None) is not None
            if ok:
                if p in DEFAULTS:
                    self.removed.add(p)
                self._save_locked()
        return ok

    def listing(self) -> List[Tuple[str, List[str]]]:
        with self._lock:
            return sorted(self.items.items())
