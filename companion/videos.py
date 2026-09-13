"""Study notes -> narrated animation, by driving Local AI's video pipeline.

Local AI (~/AI/local-ai) already does notes -> Manim scene -> render ->
narrate -> mux, but as separate human-initiated steps in a browser. This
runs the same steps back to back, in a background thread, and tells the
companion when the file is ready. The result lands in ~/Videos/study/.
"""
from __future__ import annotations

import logging
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import httpx

log = logging.getLogger("companion.videos")

LOCAL_AI = Path.home() / "AI" / "local-ai"
BASE = "http://127.0.0.1:8760"
OUT_DIR = Path.home() / "Videos" / "study"


class VideoError(Exception):
    pass


def _up() -> bool:
    try:
        return httpx.get(f"{BASE}/api/health", timeout=3).status_code == 200
    except Exception:
        return False


def ensure_local_ai() -> None:
    if _up():
        return
    start = LOCAL_AI / "start.sh"
    if not start.exists():
        raise VideoError("Local AI is not installed at ~/AI/local-ai")
    # A clean environment: the companion's LD_LIBRARY_PATH carries CUDA-12 libs
    # for faster-whisper, which would break Local AI's CUDA-13 torch.
    env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "PYTHONPATH", "VIRTUAL_ENV")}
    r = subprocess.run([str(start)], capture_output=True, text=True, timeout=120, env=env)
    for _ in range(40):
        if _up():
            return
        time.sleep(0.5)
    raise VideoError("could not start Local AI: " + (r.stdout + r.stderr).strip()[-300:])


def _lower_priority() -> None:
    """Local AI's server and everything it spawns for a render (Manim, ffmpeg,
    its Kokoro) go to nice 15 / idle I/O, so Nova's voice and whatever the user
    is playing keep the CPU. A render runs a little longer; nobody hears it."""
    try:
        out = subprocess.run(["ss", "-ltnpH", "sport = :8760"], capture_output=True, text=True, timeout=5).stdout
        pids = set(re.findall(r"pid=(\d+)", out))
        for pid in pids:
            kids = subprocess.run(["pgrep", "-P", pid], capture_output=True, text=True, timeout=5).stdout.split()
            for p in [pid, *kids]:
                subprocess.run(["renice", "-n", "15", "-p", p], capture_output=True, timeout=5)
                subprocess.run(["ionice", "-c", "3", "-p", p], capture_output=True, timeout=5)
        if pids:
            log.info("video: Local AI (pid %s) at low priority for the render", ",".join(sorted(pids)))
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.warning("could not lower Local AI priority: %s", exc)


def _post(path: str, body: dict, timeout: float) -> dict:
    r = httpx.post(f"{BASE}{path}", json=body, timeout=timeout)
    if r.status_code != 200:
        try:
            msg = r.json().get("error") or r.text
        except Exception:
            msg = r.text
        raise VideoError(f"{path}: {_gist(msg)}")
    return r.json()


def _gist(err: str) -> str:
    """Manim prints a boxed rich traceback; the useful part is the last
    plain line (the exception) plus the source line it points at."""
    lines = [ln.rstrip() for ln in err.splitlines() if ln.strip()]
    tail = [ln for ln in lines if not ln.startswith(("│", "╭", "╰", "─"))]
    marked = [ln.strip("│ ").strip() for ln in lines if "❱" in ln]
    return " | ".join((tail[-1:] + marked[-1:]) or lines[-1:])[:400]


def _suspect_lines(code: str, error: str) -> str:
    """The traceback's last frames are usually inside Manim itself. Find the
    scene lines that mention the identifiers the exception names."""
    names = set(re.findall(r"'([A-Za-z_][A-Za-z0-9_]*)'", error))
    if not names:
        return ""
    hits = []
    for i, line in enumerate(code.splitlines(), 1):
        if any(re.search(rf"\b{re.escape(n)}\b", line) for n in names):
            hits.append(f"line {i}: {line.strip()}")
    return "\n".join(hits[:8])


def _fix_scene(code: str, error: str, ollama: str, model: str) -> Optional[str]:
    """Ask the model to repair a scene that failed to render."""
    suspects = _suspect_lines(code, error)
    prompt = ("This Manim (Community Edition) scene failed to render.\n\nERROR:\n" + error[-600:] +
              ("\n\nLINES IN THE SCENE THAT MENTION THE FAILING NAME:\n" + suspects if suspects else "") +
              "\n\nSCENE:\n```python\n" + code + "\n```\n\nReturn the corrected, complete scene only, "
              "as one ```python block. Keep the same class name. Fix the cause, not the symptom: use only "
              "real Manim CE names and keyword arguments (Write not Writing; Table takes a list of rows and "
              "optional col_labels/row_labels/include_outer_lines - no col_widths; Text takes font_size and "
              "color). Prefer simple Text, VGroup, Rectangle, Arrow, Create, FadeIn, Transform, and wait().")
    try:
        r = httpx.post(f"{ollama}/api/chat", json={"model": model, "stream": False, "think": False,
                       "keep_alive": "10m", "messages": [{"role": "user", "content": prompt}],
                       "options": {"temperature": 0.1, "num_predict": 3000}}, timeout=600)
        text = r.json()["message"]["content"]
    except Exception as exc:
        log.warning("fix_scene: %s", exc)
        return None
    m = re.search(r"```(?:python)?\n(.*?)```", text, re.S)
    fixed = (m.group(1) if m else text).strip()
    return fixed if "class " in fixed and "construct" in fixed else None


def _default_ollama_tag() -> Optional[str]:
    """The Ollama tag behind Local AI's default registry id."""
    try:
        import tomllib
        cli = tomllib.loads((LOCAL_AI / "config" / "cli.toml").read_text())
        models = tomllib.loads((LOCAL_AI / "config" / "models.toml").read_text())
        return models["models"][cli["default_model"]]["model"]
    except Exception:
        return None


def registry_id(ollama_model: str) -> Optional[str]:
    """Local AI names models by its own registry ids (config/models.toml);
    find the id whose `model =` matches the Ollama tag. None -> its default."""
    try:
        import tomllib
        data = tomllib.loads((LOCAL_AI / "config" / "models.toml").read_text())
    except Exception:
        return None
    for mid, spec in data.get("models", {}).items():
        if spec.get("model") == ollama_model:
            return mid
    return None


def make(notes: str, title: str, model: str, voice: str, quality: str = "m",
         progress: Optional[Callable[[str], None]] = None, ollama: str = "http://127.0.0.1:11434",
         repairs: int = 3) -> Path:
    """Blocking. Returns the path of the finished mp4. `model` is an Ollama tag
    or "" for Local AI's default (its config/cli.toml default_model)."""
    say = progress or (lambda s: None)
    ensure_local_ai()
    _lower_priority()
    proj = _post("/api/video/projects", {"notes": notes, "title": title, "source": "companion"}, 30)
    pid = proj["id"]
    say("writing the scene")
    rid = registry_id(model) if model else None
    proj = _post(f"/api/video/{pid}/generate", {"model": rid} if rid else {}, 900)
    fix_model = model or _default_ollama_tag() or "qwen3.5:9b"
    for attempt in range(repairs + 1):
        say("rendering the animation" if attempt == 0 else f"fixing the scene (attempt {attempt})")
        try:
            proj = _post(f"/api/video/{pid}/render", {"quality": quality}, 1800)
            break
        except VideoError as exc:
            if attempt == repairs:
                raise
            log.info("render failed (%s); asking %s to repair", exc, fix_model)
            fixed = _fix_scene(proj.get("code", ""), str(exc), ollama, fix_model)
            if not fixed:
                raise
            proj = _post(f"/api/video/{pid}", {"code": fixed}, 30)
    say("recording the narration")
    _post(f"/api/video/{pid}/narrate", {"engine": "kokoro", "device": "cuda", "voice": voice}, 600)
    say("putting it together")
    _post(f"/api/video/{pid}/mux", {}, 600)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", (proj.get("title") or title or "study").lower()).strip("-")[:60] or "study"
    out = OUT_DIR / f"{time.strftime('%Y-%m-%d')}-{slug}.mp4"
    with httpx.stream("GET", f"{BASE}/api/video/{pid}/file", params={"name": "narrated.mp4"}, timeout=120) as r:
        if r.status_code != 200:
            raise VideoError("finished but could not download the file")
        with open(out, "wb") as f:
            for chunk in r.iter_bytes():
                f.write(chunk)
    return out


class Jobs:
    """At most one video at a time; announces completion through a callback.
    `before`/`after` bracket the job: the daemon uses them to park its own
    models (the 27B scene writer does not fit next to them) and bring them back."""

    def __init__(self, announce: Callable[[str], None], before: Optional[Callable[[], None]] = None,
                 after: Optional[Callable[[], None]] = None) -> None:
        self.announce = announce
        self.before, self.after = before, after
        self._thread: Optional[threading.Thread] = None
        self.last: Optional[str] = None
        self.stage: str = ""
        self.title: str = ""
        self.started: float = 0.0

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def status(self) -> dict:
        return {"busy": self.busy, "stage": self.stage, "title": self.title,
                "seconds": int(time.time() - self.started) if self.busy else 0, "last": self.last}

    def start(self, notes: str, title: str, model: str, voice: str) -> str:
        if self.busy:
            return f"a video is already being made ({self.stage}, {int(time.time() - self.started)} s in); wait for it to finish"
        self.title, self.started, self.stage, self.last = title, time.time(), "starting", None

        def progress(s: str) -> None:
            self.stage = s
            log.info("video: %s", s)

        def run():
            t0 = time.time()
            try:
                if self.before:
                    self.before()
                out = make(notes, title, model, voice, progress=progress)
                self.last = str(out)
                self.stage = "done"
                self.announce(f"Your video{(' about ' + title) if title else ''} is ready. "
                              f"It took {int(time.time() - t0)} seconds and is in your Videos folder under study.")
            except Exception as exc:
                log.exception("video failed")
                self.last = f"failed: {exc}"
                self.stage = "failed"
                self.announce(f"Sorry, the video{(' about ' + title) if title else ''} failed: {str(exc)[:120]}")
            finally:
                if self.after:
                    try:
                        self.after()
                    except Exception as exc:
                        log.warning("after video: %s", exc)
        self._thread = threading.Thread(target=run, name="video", daemon=True)
        self._thread.start()
        return ("started; this takes a few minutes (scene, render, narration). "
                "I'll say when it is ready - do not wait for it")
