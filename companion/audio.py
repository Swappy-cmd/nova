"""Microphone in, speaker out, through PipeWire's Pulse tools.

No Python audio library: `parec` streams raw PCM from the mic, `paplay`
plays raw PCM. Both are already on every Fedora desktop. Echo cancellation
is PipeWire's own `module-echo-cancel`, loaded per user (no root): we then
record from its source and play into its sink, so the assistant's own voice
is subtracted from what it hears.
"""
from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
import threading
from typing import Iterator, Optional

log = logging.getLogger("companion.audio")

MIC_RATE = 16000        # what whisper and silero-vad want
OUT_RATE = 24000        # what Kokoro produces
# The echo canceller asks PipeWire for 10 ms (480 samples) by default; the ALSA
# driver only runs power-of-two cycles and rounds that DOWN to 256 (5 ms), which
# this machine cannot keep up with while Nova is busy (mic W/Q 1.01, tens of
# thousands of xruns = crackle in every other app). Forcing the graph clock
# instead (512/1024) put the canceller out of step with its own 480 blocks:
# either its nodes xrun (Nova's voice choppy) or cancellation leaks and Nova
# hears itself and stops mid-sentence. So the canceller itself is asked for a
# 1024 block: the whole graph agrees on 1024 and nothing is forced.
AEC_BLOCK = 1024
AEC_SRC = "companion_aec_src"
AEC_SINK = "companion_aec_sink"
FRAME_MS = 32           # silero-vad works on 512-sample (32 ms) frames at 16 kHz
FRAME_BYTES = MIC_RATE * FRAME_MS // 1000 * 2


def _pactl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["pactl", *args], capture_output=True, text=True)


class EchoCancel:
    """Owns the lifetime of the echo-cancel module. Loaded natively through a
    pw-cli we keep open: the module lives exactly as long as that process (so it
    dies with the daemon, nothing lingers), and only the native path honours a
    top-level node.latency - the pactl compat module resets it to 480."""

    def __init__(self) -> None:
        self.module_id: Optional[str] = None
        self._proc: Optional[subprocess.Popen] = None

    def load(self, source_master: Optional[str] = None, noise_suppression: bool = True,
             auto_gain: bool = True) -> bool:
        if not shutil.which("pw-cli") or os.environ.get("COMPANION_SELFTEST"):
            return False
        # stale ones from a previous run: pactl-loaded (older versions) or an orphaned pw-cli
        for line in _pactl("list", "short", "modules").stdout.splitlines():
            if "module-echo-cancel" in line and AEC_SRC in line:
                _pactl("unload-module", line.split()[0])
        subprocess.run(["pkill", "-f", "^pw-cli -m load-module libpipewire-module-echo-cancel"], capture_output=True)
        if AEC_SRC in _pactl("list", "short", "sources").stdout:
            # loaded by the PipeWire daemon itself (~/.config/pipewire/pipewire.conf.d/50-nova-echo-cancel.conf):
            # real-time, always there, suspended while unused. Nothing to start or stop.
            self.module_id = "pipewire.conf.d"
            log.info("echo-cancel: using the daemon-loaded module (%d-sample block)", AEC_BLOCK)
            return True
        b = lambda v: "true" if v else "false"
        capture = f"capture.props = {{ target.object = \"{source_master}\" }} " if source_master else ""
        spec = (f"{{ node.latency = {AEC_BLOCK}/48000 library.name = aec/libspa-aec-webrtc "
                f"aec.args = {{ webrtc.noise_suppression = {b(noise_suppression)} webrtc.gain_control = {b(auto_gain)} "
                f"webrtc.high_pass_filter = true webrtc.voice_detection = true }} {capture}"
                f"source.props = {{ node.name = {AEC_SRC} node.description = \"Nova-internal-mic-(do-not-select)\" }} "
                f"sink.props = {{ node.name = {AEC_SINK} node.description = \"Nova-internal-voice-(do-not-select)\" }} }}")
        try:
            # -m: stay attached, so the module lives as long as this process
            self._proc = subprocess.Popen(["pw-cli", "-m", "load-module", "libpipewire-module-echo-cancel", spec],
                                          stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        except OSError as exc:
            log.warning("echo-cancel: cannot start pw-cli: %s", exc)
            return False
        # wait for the source to appear (the module answers asynchronously)
        for _ in range(40):
            if AEC_SRC in _pactl("list", "short", "sources").stdout:
                self.module_id = f"pw-cli:{self._proc.pid}"
                log.info("echo-cancel loaded (native, %d-sample block, %s)", AEC_BLOCK, self.module_id)
                return True
            if self._proc.poll() is not None:
                break
            time.sleep(0.1)
        out = ""
        try:
            out = (self._proc.communicate(timeout=2)[0] or "")[-300:]
        except Exception:
            pass
        log.warning("echo-cancel module failed to load: %s", out.strip() or "no source appeared")
        self.unload()
        return False

    def unload(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except Exception:
                proc.kill()
        if self.module_id and self.module_id != "pipewire.conf.d":
            log.info("echo-cancel unloaded")
        self.module_id = None

    @property
    def active(self) -> bool:
        return self.module_id is not None


_FRIENDLY = (("digital microphone", "Laptop built-in mic"), ("internal microphone", "Laptop built-in mic"),
             ("stereo microphone", "Headset / wired earphones mic"), ("headset", "Headset mic"),
             ("usb", "USB microphone"), ("bluetooth", "Bluetooth headset mic"))


def list_mics() -> list:
    """Real microphones only: [{name, friendly, volume, muted, default, available}]."""
    default = _pactl("get-default-source").stdout.strip()
    out = []
    cur: dict = {}
    for line in _pactl("list", "sources").stdout.splitlines() + ["Source #end"]:
        line_s = line.strip()
        if line_s.startswith("Source #"):
            if cur.get("name") and ".monitor" not in cur["name"] and AEC_SRC not in cur["name"]:
                out.append(cur)
            cur = {"available": True}
        elif line_s.startswith("Name: "):
            cur["name"] = line_s[6:]
        elif line_s.startswith("Description: "):
            d = line_s[13:]
            cur["desc"] = d
            cur["friendly"] = next((f for k, f in _FRIENDLY if k in d.lower()), d)
        elif line_s.startswith("Mute: "):
            cur["muted"] = line_s.endswith("yes")
        elif line_s.startswith("Volume: ") and "volume" not in cur:
            import re
            m = re.search(r"(\d+)%", line_s)
            cur["volume"] = int(m.group(1)) if m else 0
        elif "availability" in line_s and "not available" in line_s and line_s.startswith("[In]"):
            cur["available"] = False
    for m in out:
        m["default"] = m.get("name") == default
    return out


def set_default_mic(name: str) -> bool:
    return _pactl("set-default-source", name).returncode == 0


def set_mic_volume(name: str, percent: int) -> None:
    _pactl("set-source-volume", name, f"{max(0, min(150, percent))}%")
    _pactl("set-source-mute", name, "0")


def set_mic_mute(muted: bool) -> None:
    """Mute the *real* default microphone. GNOME shows this in the top bar,
    which is the visible indicator the user asked for."""
    _pactl("set-source-mute", "@DEFAULT_SOURCE@", "1" if muted else "0")


def mic_muted() -> bool:
    r = _pactl("get-source-mute", "@DEFAULT_SOURCE@")
    return "yes" in r.stdout.lower()


class Mic:
    """Frames of 16 kHz mono s16le PCM from the microphone."""

    def __init__(self, use_aec: bool) -> None:
        # COMPANION_MIC overrides the input device (tests feed a null sink's monitor).
        self.device = os.environ.get("COMPANION_MIC") or (AEC_SRC if use_aec else None)
        self._proc: Optional[subprocess.Popen] = None

    def open(self) -> None:
        cmd = ["parec", "--raw", "--format=s16le", f"--rate={MIC_RATE}", "--channels=1",
               "--client-name=companion-ears", "--latency-msec=40"]
        if self.device:
            cmd += ["-d", self.device]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def frames(self) -> Iterator[bytes]:
        proc = self._proc
        assert proc is not None and proc.stdout is not None
        while True:
            buf = proc.stdout.read(FRAME_BYTES)
            if not buf:
                return
            yield buf

    def close(self) -> None:
        if self._proc:
            self._proc.kill()
            try:
                self._proc.wait(timeout=3)
            except Exception:
                pass
            self._proc = None


class Player:
    """One gapless playback stream of 24 kHz mono s16le PCM."""

    def __init__(self, use_aec: bool) -> None:
        # COMPANION_SINK overrides the output device (tests use a null sink so
        # nothing is audible while the daemon is exercised).
        self.device = os.environ.get("COMPANION_SINK") or (AEC_SINK if use_aec else None)
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._killed = False

    def open(self) -> None:
        cmd = ["paplay", "--raw", "--format=s16le", f"--rate={OUT_RATE}", "--channels=1",
               "--client-name=companion-voice"]
        if self.device:
            cmd += ["-d", self.device]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def write(self, pcm: bytes) -> bool:
        proc = self._proc
        if proc is None or proc.stdin is None or self._killed:
            return False
        try:
            proc.stdin.write(pcm)
            proc.stdin.flush()
            return True
        except (BrokenPipeError, OSError, ValueError):
            return False

    def close(self) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=600)
        except subprocess.TimeoutExpired:
            proc.kill()

    def stop(self) -> None:
        with self._lock:
            self._killed = True
            if self._proc is None:
                return
            try:
                self._proc.kill()
                self._proc.wait(timeout=5)
            except Exception:
                pass
