"""Look at the screen: xdg-desktop-portal Screenshot (no root, works on
GNOME Wayland), then downscale for the vision model.
"""
from __future__ import annotations

import base64
import io
import os
import secrets
import shutil
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Optional, Tuple


class ScreenError(Exception):
    pass


def screenshot(timeout_s: float = 15.0) -> Path:
    from jeepney import DBusAddress, MatchRule, message_bus, new_method_call
    from jeepney.io.blocking import Proxy, open_dbus_connection
    conn = open_dbus_connection(bus="SESSION")
    with conn:
        sender = conn.unique_name[1:].replace(".", "_")
        token = "companion" + secrets.token_hex(6)
        req_path = f"/org/freedesktop/portal/desktop/request/{sender}/{token}"
        rule = MatchRule(type="signal", interface="org.freedesktop.portal.Request",
                         member="Response", path=req_path)
        Proxy(message_bus, conn).AddMatch(rule)
        with conn.filter(rule) as responses:
            portal = DBusAddress("/org/freedesktop/portal/desktop", bus_name="org.freedesktop.portal.Desktop",
                                 interface="org.freedesktop.portal.Screenshot")
            msg = new_method_call(portal, "Screenshot", "sa{sv}",
                                  ("", {"handle_token": ("s", token), "interactive": ("b", False),
                                        "modal": ("b", False)}))
            conn.send_and_get_reply(msg)
            resp = conn.recv_until_filtered(responses, timeout=timeout_s)
        code, results = resp.body
        if code != 0:
            raise ScreenError("screenshot was cancelled or refused" if code == 1 else f"portal error {code}")
        uri = results.get("uri", ("s", ""))[1]
    path = Path(urllib.parse.unquote(urllib.parse.urlparse(uri).path))
    if not path.exists():
        raise ScreenError("portal returned no file")
    return path


def as_base64_png(path: Path, max_side: int = 1600) -> Tuple[str, int, int]:
    """Downscale with ffmpeg (already installed) so the model gets a
    manageable image. Returns (b64, width, height) of the scaled image."""
    out = path.with_suffix(".small.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path),
                    "-vf", f"scale='min({max_side},iw)':-2", str(out)], check=True)
    w, h = _png_size(out)
    data = base64.b64encode(out.read_bytes()).decode()
    out.unlink(missing_ok=True)
    return data, w, h


def crop_base64_png(path: Path, cx: float, cy: float, frac: float = 0.2,
                    out_side: int = 1024) -> Tuple[str, int, int, Tuple[int, int, int, int]]:
    """A zoomed crop around (cx, cy) - `frac` of the screen width/height on
    each side, upscaled to `out_side` wide so small targets (a 32 px avatar)
    become large enough for the vision model to place precisely. Returns
    (b64, w, h, (x0, y0, cw, ch)) where the last tuple is the crop rectangle
    in the source image's pixels."""
    W, H = _png_size(path)
    cw, ch = max(64, int(W * frac)), max(64, int(H * frac))
    x0 = int(min(max(0, cx - cw / 2), max(0, W - cw)))
    y0 = int(min(max(0, cy - ch / 2), max(0, H - ch)))
    out = path.with_suffix(".crop.png")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path),
                    "-vf", f"crop={cw}:{ch}:{x0}:{y0},scale={out_side}:-2:flags=lanczos", str(out)], check=True)
    w, h = _png_size(out)
    data = base64.b64encode(out.read_bytes()).decode()
    out.unlink(missing_ok=True)
    return data, w, h, (x0, y0, cw, ch)


def png_size(p: Path) -> Tuple[int, int]:
    with open(p, "rb") as f:
        head = f.read(24)
    return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")


_png_size = png_size


def screen_size(path: Path) -> Tuple[int, int]:
    return _png_size(path)


def display_off() -> bool:
    """Mutter's PowerSaveMode: 0 = on, anything else = blanked/off."""
    try:
        out = subprocess.run(["gdbus", "call", "--session", "--dest", "org.gnome.Mutter.DisplayConfig",
                              "--object-path", "/org/gnome/Mutter/DisplayConfig", "--method",
                              "org.freedesktop.DBus.Properties.Get", "org.gnome.Mutter.DisplayConfig",
                              "PowerSaveMode"], capture_output=True, text=True, timeout=3).stdout
        return "<0>" not in out
    except Exception:
        return False


def mean_brightness(path: Path) -> Optional[float]:
    """0..255 average luma, via ffmpeg signalstats. None if it cannot be measured."""
    try:
        out = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-vf",
                              "signalstats,metadata=print:file=-", "-f", "null", "-"],
                             capture_output=True, text=True, timeout=20).stdout
        for line in out.splitlines():
            if "YAVG" in line:
                return float(line.rsplit("=", 1)[1])
    except Exception:
        return None
    return None


class LiveScreen:
    """A continuous screen feed (portal ScreenCast via the helper on the
    system python). Started on first use, closed after `idle_s` without a
    request so GNOME's sharing indicator only shows while Nova is actually
    looking. `frame()` returns a fresh PNG in ~30 ms with no flash."""

    def __init__(self, idle_s: float = 600.0, log=None) -> None:
        self.idle_s = idle_s
        self.log = log
        self._proc = None
        self._lock = threading.Lock()
        self._last_use = 0.0
        self.size: Tuple[int, int] = (0, 0)
        self._helper = Path(__file__).with_name("desktop_helper.py")

    def _start(self) -> bool:
        env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "PYTHONPATH", "VIRTUAL_ENV")}
        try:
            self._proc = subprocess.Popen(["/usr/bin/python3", str(self._helper)], stdin=subprocess.PIPE,
                                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                                          bufsize=1, env=env)
        except OSError as exc:
            if self.log:
                self.log.warning("screen feed: cannot start helper: %s", exc)
            return False
        line = self._readline(timeout=310.0)      # the first time, GNOME asks the user
        if not line.startswith("ready"):
            if self.log:
                self.log.warning("screen feed unavailable: %s", line or "no answer")
            self.stop()
            return False
        parts = line.split()
        self.size = (int(parts[1]), int(parts[2]))
        if self.log:
            self.log.info("screen feed open (%dx%d)", *self.size)
        threading.Thread(target=self._reaper, daemon=True).start()
        return True

    def _readline(self, timeout: float) -> str:
        import select
        proc = self._proc
        if proc is None or proc.stdout is None:
            return ""
        r, _, _ = select.select([proc.stdout], [], [], timeout)
        if not r:
            return ""
        return proc.stdout.readline().strip()

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def frame(self, path: Path) -> Optional[Tuple[int, int]]:
        """Write the newest frame to `path`. None if the feed is unavailable."""
        with self._lock:
            if not self.alive() and not self._start():
                return None
            self._last_use = time.monotonic()
            try:
                self._proc.stdin.write(f"frame {path}\n"); self._proc.stdin.flush()
            except (OSError, ValueError):
                self.stop(); return None
            line = self._readline(timeout=5.0)
            if not line.startswith("ok"):
                if self.log:
                    self.log.warning("screen feed: %s", line or "timeout")
                self.stop(); return None
            _, _, w, h = line.split()
            return int(w), int(h)

    # ---- input through the same portal session (exact stream coordinates) ----
    def _cmd(self, line: str, timeout: float = 5.0) -> str:
        with self._lock:
            if not self.alive() and not self._start():
                raise RuntimeError("desktop session unavailable")
            self._last_use = time.monotonic()
            try:
                self._proc.stdin.write(line + "\n"); self._proc.stdin.flush()
            except (OSError, ValueError):
                self.stop(); raise RuntimeError("desktop session died")
            reply = self._readline(timeout)
            if not reply.startswith("ok"):
                raise RuntimeError(reply or "no reply from desktop session")
            return reply

    def move(self, x: float, y: float) -> None:
        self._cmd(f"move {x:.1f} {y:.1f}")

    def button(self, name: str, action: str) -> None:
        self._cmd(f"button {name} {action}")

    def scroll(self, dx: int, dy: int) -> None:
        self._cmd(f"scroll {int(dx)} {int(dy)}")

    def key(self, evdev_code: int, down: bool) -> None:
        self._cmd(f"key {int(evdev_code)} {'down' if down else 'up'}")

    def type_text(self, text: str) -> int:
        for chunk in (text[i:i + 200] for i in range(0, len(text), 200)):
            self._cmd("text " + chunk.replace("\\", "\\\\").replace("\n", "\\n").replace("\t", "\\t"), timeout=60.0)
        return len(text)

    def stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.write("quit\n"); proc.stdin.flush()
            proc.wait(timeout=3)
        except Exception:
            proc.kill()
        if self.log:
            self.log.info("screen feed closed")

    def _reaper(self) -> None:
        while self.alive():
            time.sleep(15)
            if time.monotonic() - self._last_use > self.idle_s:
                with self._lock:
                    if self.alive() and time.monotonic() - self._last_use > self.idle_s:
                        self.stop()
                return
