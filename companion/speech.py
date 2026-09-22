"""The GPU residents: Kokoro (text -> speech), faster-whisper (speech ->
text) and silero-vad (is anyone talking?). One process, loaded once on
start, released on stop.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Iterator, List, Optional

import numpy as np

log = logging.getLogger("companion.speech")

KOKORO_REPO = "hexgrad/Kokoro-82M"
OUT_RATE = 24000


# Words this household says that whisper does not expect ("ChatGPT" came back as "JGBT",
# 21 Sep). An initial_prompt biases decoding towards them; it is never transcribed itself.
_VOCAB = ("Nova, Ab, Claude, ChatGPT, Codex, Ollama, ComfyUI, SwarmUI, Fooocus, Blender, MeshForge, Studio, "
          "LinkedIn, WhatsApp, Discord, Brave, Firefox, Fedora, Linux, GNOME, terminal, Tailscale, RVCE, "
          "Kokoro, whisper, Qwen, GPT-OSS, LoRA, VRAM, GPU, RTX 5090, Manim, Hunyuan, screenshot, workflow.")


class SpeechError(Exception):
    pass


def to_pcm16(audio: np.ndarray) -> bytes:
    return (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


class Kokoro:
    def __init__(self, device: str = "cuda") -> None:
        self.device = device
        self._pipes = {}
        self._lock = threading.Lock()

    def load(self, lang: str = "a") -> None:
        with self._lock:
            if lang in self._pipes:
                return
            import torch
            if self.device == "cuda" and not torch.cuda.is_available():
                raise SpeechError("CUDA requested but torch cannot see a GPU")
            from kokoro import KPipeline
            self._pipes[lang] = KPipeline(lang_code=lang, repo_id=KOKORO_REPO, device=self.device)

    def warm(self, voice: str) -> None:
        for _ in self.synth("Ready.", voice, 1.0):
            pass

    def synth(self, text: str, voice: str, speed: float) -> Iterator[np.ndarray]:
        if not text.strip():
            return
        lang = voice[0]
        self.load(lang)
        pipe = self._pipes[lang]
        try:
            with self._lock:
                for r in pipe(text, voice=voice, speed=float(speed), split_pattern=r"\n+"):
                    if r.audio is None:
                        continue
                    yield r.audio.detach().cpu().numpy().astype(np.float32, copy=False)
        except Exception as exc:
            raise SpeechError(f"synthesis failed: {type(exc).__name__}: {exc}")

    def release(self) -> None:
        with self._lock:
            self._pipes.clear()


class Whisper:
    def __init__(self, model: str, language: str = "en") -> None:
        self.model_name = model
        self.language = language
        self._model = None
        self._lock = threading.Lock()

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            from faster_whisper import WhisperModel
            self._model = WhisperModel(self.model_name, device="cuda", compute_type="float16")

    def warm(self) -> None:
        self.transcribe(np.zeros(16000, dtype=np.float32))

    def transcribe(self, audio16k: np.ndarray) -> str:
        """audio16k: float32 mono at 16 kHz."""
        return self.transcribe_scored(audio16k)[0]

    def transcribe_scored(self, audio16k: np.ndarray):
        """-> (text, no_speech_prob, avg_logprob). The two numbers let the
        caller drop whisper's inventions on noise ('thank you', random words)."""
        self.load()
        with self._lock:
            segs, _ = self._model.transcribe(audio16k, beam_size=1, language=self.language,
                                             vad_filter=False, condition_on_previous_text=False,
                                             initial_prompt=_VOCAB)
            segs = list(segs)
        text = " ".join(s.text.strip() for s in segs).strip()
        if not segs:
            return text, 1.0, -9.0
        nsp = max(s.no_speech_prob for s in segs)
        lp = sum(s.avg_logprob for s in segs) / len(segs)
        return text, nsp, lp

    def release(self) -> None:
        with self._lock:
            self._model = None


class Vad:
    """silero-vad on 512-sample frames at 16 kHz. CPU: it is tiny, and keeping
    it off the GPU means a VAD tick never waits behind a whisper call."""

    def __init__(self, threshold: float = 0.5) -> None:
        self.threshold = threshold
        self._model = None

    def load(self) -> None:
        if self._model is None:
            from silero_vad import load_silero_vad
            self._model = load_silero_vad()

    def is_speech(self, frame: bytes) -> bool:
        import torch
        self.load()
        x = torch.from_numpy(np.frombuffer(frame, dtype="<i2").astype(np.float32) / 32768.0)
        if x.numel() != 512:
            return False
        with torch.no_grad():
            p = float(self._model(x, 16000).item())
        return p >= self.threshold

    def reset(self) -> None:
        if self._model is not None:
            self._model.reset_states()


def pcm16_to_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


class Speech:
    """The three models together, with one load/unload. `release()` drops
    whisper and kokoro from the GPU (VAD stays: it is tiny and on the CPU,
    and it is what notices that someone started talking); `load()` brings
    them back and warms them so the first real request is not slow."""

    def __init__(self, whisper_model: str, language: str, voice: str, vad_threshold: float) -> None:
        self.tts = Kokoro("cuda")
        self.stt = Whisper(whisper_model, language)
        self.vad = Vad(vad_threshold)
        self.voice = voice
        self.loaded = False
        self._load_lock = threading.Lock()

    def load(self) -> dict:
        with self._load_lock:
            if self.loaded:
                return {}
            timings = self._load()
            self.loaded = True
            return timings

    def _load(self) -> dict:
        t0 = time.monotonic()
        self.tts.load(self.voice[0]); self.tts.warm(self.voice)
        t1 = time.monotonic()
        self.stt.load(); self.stt.warm()
        t2 = time.monotonic()
        self.vad.load()
        t3 = time.monotonic()
        timings = {"kokoro_s": round(t1 - t0, 1), "whisper_s": round(t2 - t1, 1), "vad_s": round(t3 - t2, 1)}
        log.info("speech models ready: %s", timings)
        return timings

    def release(self, keep_vad: bool = False) -> None:
        with self._load_lock:
            self.tts.release(); self.stt.release()
            if not keep_vad:
                self.vad._model = None
            self.loaded = False
            try:
                import torch, gc
                gc.collect(); torch.cuda.empty_cache()
            except Exception:
                pass
            log.info("speech models released")
