"""Was that the human? GNOME's Mutter reports milliseconds since the last
input. The companion notes when *it* injected input, so a reset that it did
not cause is the user reaching for the mouse or keyboard.
"""
from __future__ import annotations

import subprocess
import threading
import time
from typing import Optional


class Activity:
    def __init__(self) -> None:
        self._last_inject = 0.0
        self._lock = threading.Lock()

    def note_injection(self) -> None:
        with self._lock:
            self._last_inject = time.monotonic()

    @staticmethod
    def idle_ms() -> Optional[int]:
        try:
            out = subprocess.run(
                ["gdbus", "call", "--session", "--dest", "org.gnome.Mutter.IdleMonitor",
                 "--object-path", "/org/gnome/Mutter/IdleMonitor/Core",
                 "--method", "org.gnome.Mutter.IdleMonitor.GetIdletime"],
                capture_output=True, text=True, timeout=2).stdout
            return int(out.strip().strip("(),").split()[-1].rstrip(","))
        except Exception:
            return None

    def user_active_within(self, seconds: float) -> bool:
        """True if the human touched something in the last `seconds` that
        was not one of our own injections."""
        idle = self.idle_ms()
        if idle is None:
            return False
        idle_s = idle / 1000.0
        if idle_s >= seconds:
            return False
        with self._lock:
            since_inject = time.monotonic() - self._last_inject
        # The reset happened `idle_s` ago. If we injected at about that
        # moment (within 250 ms), it was us.
        return abs(since_inject - idle_s) > 0.25 and idle_s < seconds
