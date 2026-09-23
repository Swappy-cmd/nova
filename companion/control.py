"""Keyboard and mouse through /dev/uinput (this user has an ACL on it, so no
root). Three virtual devices:

  keyboard  - every KEY_* code; text is typed with real key events, anything
              not on a US keyboard goes through the clipboard (wl-copy + Ctrl+V)
  mouse     - relative: clicks, scroll, small nudges
  pen       - absolute: a virtual drawing tablet, which the compositor maps to
              the whole screen, so "move to (x, y)" lands exactly there with no
              pointer acceleration in the way

The rule the user asked for: if the human touches the mouse or keyboard,
automation freezes for `freeze_seconds` and then carries on. `Guard` does
that; every action goes through it.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from .activity import Activity

log = logging.getLogger("companion.control")

ABS_RANGE = 65535
_SHIFTED = {'!': '1', '@': '2', '#': '3', '$': '4', '%': '5', '^': '6', '&': '7', '*': '8',
            '(': '9', ')': '0', '_': 'minus', '+': 'equal', '{': 'leftbrace', '}': 'rightbrace',
            '|': 'backslash', ':': 'semicolon', '"': 'apostrophe', '<': 'comma', '>': 'dot',
            '?': 'slash', '~': 'grave'}
_PLAIN = {' ': 'space', '-': 'minus', '=': 'equal', '[': 'leftbrace', ']': 'rightbrace',
          '\\': 'backslash', ';': 'semicolon', "'": 'apostrophe', ',': 'comma', '.': 'dot',
          '/': 'slash', '`': 'grave', '\n': 'enter', '\t': 'tab'}
_ALIASES = {'ctrl': 'leftctrl', 'control': 'leftctrl', 'alt': 'leftalt', 'shift': 'leftshift',
            'super': 'leftmeta', 'meta': 'leftmeta', 'win': 'leftmeta', 'cmd': 'leftmeta',
            'esc': 'esc', 'escape': 'esc', 'return': 'enter', 'del': 'delete', 'pgup': 'pageup',
            'pgdn': 'pagedown', 'ins': 'insert', 'caps': 'capslock', 'plus': 'equal',
            'minus': 'minus', 'space': 'space'}


class ControlError(Exception):
    pass


class Guard:
    """Freeze automation while the human is using the machine."""

    def __init__(self, activity: Activity, freeze_seconds: Callable[[], float],
                 on_freeze: Optional[Callable[[bool], None]] = None) -> None:
        self.activity = activity
        self.freeze_seconds = freeze_seconds
        self.on_freeze = on_freeze
        self.abort = threading.Event()
        self.frozen = False

    def check(self) -> None:
        """Block until the user has been quiet for freeze_seconds. Raises
        ControlError if the task was aborted meanwhile."""
        # A short quiet gap: any idle reset inside it cannot have been ours.
        time.sleep(0.15)
        idle = self.activity.idle_ms()
        need = self.freeze_seconds()
        if idle is not None and idle < 140:
            self._freeze(need)
        elif self.activity.user_active_within(need):
            self._freeze(need)
        if self.abort.is_set():
            raise ControlError("automation stopped by the user")

    def _freeze(self, need: float) -> None:
        if not self.frozen:
            self.frozen = True
            log.info("user input detected - automation frozen for %.0fs of quiet", need)
            if self.on_freeze:
                self.on_freeze(True)
        while True:
            if self.abort.is_set():
                break
            idle = self.activity.idle_ms()
            if idle is None or idle >= need * 1000:
                break
            time.sleep(0.25)
        self.frozen = False
        if self.on_freeze:
            self.on_freeze(False)


class Devices:
    """Keyboard and mouse. Preferred backend: the desktop portal session
    (`screen.LiveScreen`), which moves the real pointer to exact screen-feed
    pixels and types any unicode. Fallback: /dev/uinput virtual devices
    (relative mouse + keyboard; absolute moves are unreliable there)."""

    def __init__(self, activity: Activity, desktop=None) -> None:
        self.activity = activity
        self.desktop = desktop              # LiveScreen with input methods, or None
        self._kbd = self._mouse = self._pen = None
        self._lock = threading.Lock()

    @property
    def portal(self) -> bool:
        return self.desktop is not None

    def open(self) -> None:
        if self.portal:
            # Opened lazily on the first look/click, not here: while the portal
            # session is open GNOME Shell streams the screen continuously (~17%
            # CPU on the compositor plus GPU work), which on this laptop is a
            # constant heater. If the portal turns out to be unavailable the
            # first action raises ControlError and we fall back to uinput then.
            log.info("input via desktop portal (opens on first use)")
            return
        self._open_uinput()

    def _portal_failed(self, exc: Exception) -> None:
        log.warning("portal input unavailable (%s); falling back to uinput", exc)
        self.desktop = None
        try:
            self._open_uinput()
        except Exception as exc2:
            log.warning("uinput unavailable too: %s", exc2)

    def _open_uinput(self) -> None:
        from evdev import UInput, AbsInfo, ecodes as e
        keys = [c for n, c in e.ecodes.items() if n.startswith("KEY_") and isinstance(c, int) and c < 0x2ff]
        self._kbd = UInput({e.EV_KEY: sorted(set(keys))}, name="companion-keyboard", version=1)
        self._mouse = UInput({e.EV_KEY: [e.BTN_LEFT, e.BTN_RIGHT, e.BTN_MIDDLE],
                              e.EV_REL: [e.REL_X, e.REL_Y, e.REL_WHEEL, e.REL_HWHEEL,
                                         e.REL_WHEEL_HI_RES, e.REL_HWHEEL_HI_RES]},
                             name="companion-mouse", version=1)
        abs_ = AbsInfo(value=0, min=0, max=ABS_RANGE, fuzz=0, flat=0, resolution=100)
        self._pen = UInput({e.EV_KEY: [e.BTN_TOOL_PEN, e.BTN_TOUCH, e.BTN_STYLUS],
                            e.EV_ABS: [(e.ABS_X, abs_), (e.ABS_Y, abs_),
                                       (e.ABS_PRESSURE, AbsInfo(0, 0, 4095, 0, 0, 0))]},
                           name="companion-pen", version=1)
        time.sleep(0.5)          # let the compositor pick the devices up
        log.info("uinput devices created")

    def close(self) -> None:
        for d in (self._kbd, self._mouse, self._pen):
            try:
                if d is not None:
                    d.close()
            except Exception:
                pass
        self._kbd = self._mouse = self._pen = None

    # ------------------------------------------------------------ keyboard
    @staticmethod
    def keycode(name: str) -> int:
        from evdev import ecodes as e
        n = name.strip().lower()
        n = _ALIASES.get(n, n)
        code = e.ecodes.get("KEY_" + n.upper())
        if code is None:
            raise ControlError(f"unknown key: {name}")
        return code

    def _tap(self, codes, hold: float = 0.012) -> None:
        from evdev import ecodes as e
        with self._lock:
            for c in codes:
                self._kbd.write(e.EV_KEY, c, 1)
            self._kbd.syn()
            time.sleep(hold)
            for c in reversed(codes):
                self._kbd.write(e.EV_KEY, c, 0)
            self._kbd.syn()
        self.activity.note_injection()

    def press(self, combo: str) -> None:
        """'ctrl+shift+t', 'enter', 'super'."""
        parts = [p for p in combo.replace(" ", "").split("+") if p]
        if not parts:
            raise ControlError("empty key combo")
        codes = [self.keycode(p) for p in parts]
        if self.portal:
            try:
                for c in codes:
                    self.desktop.key(c, True)
                time.sleep(0.012)
                for c in reversed(codes):
                    self.desktop.key(c, False)
            except RuntimeError as exc:
                raise ControlError(str(exc))
            self.activity.note_injection()
            time.sleep(0.03)
            return
        self._tap(codes)
        time.sleep(0.03)

    def type_text(self, text: str, cps: float = 60.0) -> None:
        if self.portal:
            try:
                self.desktop.type_text(text)
            except RuntimeError as exc:
                raise ControlError(str(exc))
            self.activity.note_injection()
            return
        from evdev import ecodes as e
        delay = 1.0 / max(cps, 1.0)
        run = ""
        for ch in text:
            if ch.isascii():
                if ch.isalpha():
                    codes = [self.keycode(ch.lower())]
                    if ch.isupper():
                        codes = [e.KEY_LEFTSHIFT] + codes
                elif ch.isdigit():
                    codes = [self.keycode(ch)]
                elif ch in _SHIFTED:
                    codes = [e.KEY_LEFTSHIFT, self.keycode(_SHIFTED[ch])]
                elif ch in _PLAIN:
                    codes = [self.keycode(_PLAIN[ch])]
                else:
                    run += ch
                    continue
                if run:
                    self._paste(run); run = ""
                self._tap(codes)
                time.sleep(delay)
            else:
                run += ch
        if run:
            self._paste(run)

    def _paste(self, text: str) -> None:
        if not shutil.which("wl-copy"):
            raise ControlError("cannot type non-ASCII text: wl-copy missing")
        subprocess.run(["wl-copy", "--", text], check=False)
        time.sleep(0.05)
        self.press("ctrl+v")
        time.sleep(0.05)

    # ------------------------------------------------------------ pointer
    def screen_size(self):
        if not self.portal:
            return (0, 0)
        if self.desktop.size == (0, 0):
            # feed not open yet (lazy): one frame opens it and tells us the size
            try:
                self.desktop.frame(Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / "companion-probe.png")
            except Exception as exc:
                self._portal_failed(exc)
                return (0, 0)
        return self.desktop.size

    def move_to(self, fx: float, fy: float) -> None:
        """fx, fy in 0..1 of the screen."""
        if self.portal:
            w, h = self.screen_size()
            self.move_px(fx * max(w - 1, 0), fy * max(h - 1, 0))
            return
        from evdev import ecodes as e
        x = int(max(0.0, min(1.0, fx)) * ABS_RANGE)
        y = int(max(0.0, min(1.0, fy)) * ABS_RANGE)
        with self._lock:
            p = self._pen
            p.write(e.EV_KEY, e.BTN_TOOL_PEN, 1)
            p.write(e.EV_ABS, e.ABS_X, x); p.write(e.EV_ABS, e.ABS_Y, y)
            p.write(e.EV_ABS, e.ABS_PRESSURE, 0)
            p.syn(); time.sleep(0.02)
            p.write(e.EV_ABS, e.ABS_X, x); p.write(e.EV_ABS, e.ABS_Y, y); p.syn()
            time.sleep(0.02)
            p.write(e.EV_KEY, e.BTN_TOOL_PEN, 0); p.syn()
        self.activity.note_injection()
        time.sleep(0.05)

    def move_px(self, x: float, y: float, duration: Optional[float] = None) -> None:
        """Absolute move in screen-feed pixels. Always a glide, never a jump:
        duration scales with distance (a short hop ~0.3 s, across the screen
        ~1 s) so the user can follow the pointer and interrupt if it heads the
        wrong way. `duration=0` forces an instant move."""
        if not self.portal:
            w, h = 1600, 900
            self.move_to(x / w, y / h); return
        W, H = self.screen_size()
        if not (W and H):
            raise ControlError("the screen feed is unavailable")
        x = min(max(0.0, x), max(0.0, W - 1)); y = min(max(0.0, y), max(0.0, H - 1))
        try:
            x0, y0 = self._last_px or (W / 2, H / 2)
            dist = ((x - x0) ** 2 + (y - y0) ** 2) ** 0.5
            if duration is None:
                duration = min(1.0, 0.25 + dist / 2500.0)
            if duration > 0 and dist > 2:
                steps = max(4, int(duration / 0.016))
                for i in range(1, steps + 1):
                    t = i / steps; t = t * t * (3 - 2 * t)          # ease in/out
                    self.desktop.move(x0 + (x - x0) * t, y0 + (y - y0) * t)
                    time.sleep(duration / steps)
            else:
                self.desktop.move(x, y)
        except RuntimeError as exc:
            raise ControlError(str(exc))
        self._last_px = (x, y)
        self.activity.note_injection()
        time.sleep(0.03)

    def forget_position(self) -> None:
        """The human moved the mouse: our idea of where the pointer is, is stale."""
        self._last_px = None

    def position(self):
        return self._last_px

    _last_px = None

    def move_by(self, dx: int, dy: int) -> None:
        if self.portal:
            W, H = self.screen_size()
            x0, y0 = self._last_px or (W / 2, H / 2)
            self.move_px(x0 + dx, y0 + dy); return
        from evdev import ecodes as e
        with self._lock:
            self._mouse.write(e.EV_REL, e.REL_X, int(dx)); self._mouse.write(e.EV_REL, e.REL_Y, int(dy)); self._mouse.syn()
        self.activity.note_injection()

    def click(self, button: str = "left", count: int = 1) -> None:
        if button not in ("left", "right", "middle"):
            raise ControlError(f"unknown button: {button}")
        if self.portal:
            try:
                for _ in range(max(1, count)):
                    self.desktop.button(button, "click"); time.sleep(0.08)
            except RuntimeError as exc:
                raise ControlError(str(exc))
            self.activity.note_injection()
            return
        from evdev import ecodes as e
        code = {"left": e.BTN_LEFT, "right": e.BTN_RIGHT, "middle": e.BTN_MIDDLE}[button]
        for _ in range(max(1, count)):
            with self._lock:
                self._mouse.write(e.EV_KEY, code, 1); self._mouse.syn(); time.sleep(0.03)
                self._mouse.write(e.EV_KEY, code, 0); self._mouse.syn()
            self.activity.note_injection()
            time.sleep(0.08)

    def scroll(self, clicks: int) -> int:
        """Positive = down. Wheel clicks are sent one at a time, paced like a
        human flick, so every app registers each one (a burst of 10 in 1 ms is
        what made scrolling feel like nothing happened)."""
        clicks = int(max(-40, min(40, clicks)))
        if self.portal:
            try:
                for i in range(abs(clicks)):
                    self.desktop.scroll(0, 1 if clicks > 0 else -1)
                    self.activity.note_injection()
                    time.sleep(0.06 if i < 3 else 0.04)
            except RuntimeError as exc:
                raise ControlError(str(exc))
            time.sleep(0.15)                       # let smooth-scrolling settle before a screenshot
            return clicks
        from evdev import ecodes as e
        step = -1 if clicks > 0 else 1
        for _ in range(abs(clicks)):
            with self._lock:
                self._mouse.write(e.EV_REL, e.REL_WHEEL, step)
                self._mouse.write(e.EV_REL, e.REL_WHEEL_HI_RES, step * 120)
                self._mouse.syn()
            self.activity.note_injection()
            time.sleep(0.05)
        return clicks
