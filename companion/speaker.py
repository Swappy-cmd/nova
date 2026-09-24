"""Speak text as it arrives. Sentences are synthesised ahead of playback in
a small queue; `stop()` kills the player and unwinds within one sentence.

`feed()` accepts partial text (streaming LLM tokens) and speaks each clause
as soon as it is complete, so the reply is audible while it is still being
written.
"""
from __future__ import annotations

import logging
import queue
import re
import threading
import time
from typing import Callable, Optional

from .audio import Player
from .speech import Kokoro, OUT_RATE, SpeechError, to_pcm16

log = logging.getLogger("companion.speaker")

LOOKAHEAD = 6
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|(?<=[.!?])$|\n+")
_CLAUSE_MIN = 40      # chars before we split on , ; : —


def clean_for_speech(text: str) -> str:
    out = re.sub(r"```[\w-]*\n(.*?)```", " (code block) ", text, flags=re.S)
    out = re.sub(r"`([^`]*)`", r"\1", out)
    out = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", out)
    out = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", out)
    out = re.sub(r"^\s{0,3}#{1,6}\s*", "", out, flags=re.M)
    out = re.sub(r"(\*\*|__|\*|_|~~)", "", out)
    out = re.sub(r"^\s{0,3}>\s?", "", out, flags=re.M)
    out = re.sub(r"^\s*[-*+]\s+", "", out, flags=re.M)
    out = re.sub(r"^\s*\|.*\|\s*$", " ", out, flags=re.M)
    out = re.sub(r"[\U0001F300-\U0001FAFF☀-➿]", "", out)   # emoji
    out = re.sub(r"[ \t]+", " ", out)
    return out.strip()


class Speaker:
    def __init__(self, tts: Kokoro, voice: Callable[[], str], speed: Callable[[], float],
                 use_aec: Callable[[], bool], on_state: Optional[Callable[[bool], None]] = None) -> None:
        self.tts = tts
        self._voice, self._speed, self._use_aec = voice, speed, use_aec
        self._on_state = on_state
        self._lock = threading.Lock()
        self._q: Optional[queue.Queue] = None
        self._player: Optional[Player] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._pending = ""
        self.speaking = threading.Event()
        self.recent = ""                      # last ~600 chars sent to the speaker; barge-in compares against it
        self._said_this_turn: set = set()     # spoken sentences of the current turn (repeat filter)

    # ------------------------------------------------------------ input
    def feed(self, text_delta: str) -> None:
        """Add streamed text; speak whatever sentences are now complete."""
        self._pending += text_delta
        parts = _SENTENCE_END.split(self._pending)
        if len(parts) <= 1:
            # No sentence end yet. Long clause? Speak up to the last comma.
            if len(self._pending) > 160:
                m = list(re.finditer(r"[,;:—]\s", self._pending))
                if m and m[-1].end() > _CLAUSE_MIN:
                    head, self._pending = self._pending[:m[-1].end()], self._pending[m[-1].end():]
                    self._say(head)
            return
        *done, rest = parts
        self._pending = rest
        for s in done:
            self._say(s)

    def flush(self) -> None:
        if self._pending.strip():
            self._say(self._pending)
        self._pending = ""
        self._said_this_turn.clear()          # a new turn may legitimately repeat a sentence
        with self._lock:
            if self._q is not None:
                self._q.put(None)         # end of this utterance's stream

    def say(self, text: str) -> None:
        """Whole text, now."""
        self._pending = ""
        for s in _SENTENCE_END.split(text):
            self._say(s)
        self.flush()

    def _say(self, sentence: str) -> None:
        s = clean_for_speech(sentence)
        if not s or not re.search(r"[A-Za-z0-9]", s):
            return
        # Every tool round emits its own narration, so the user heard "Okay, let me look at
        # the screen." three times in one turn (21 Sep). Say each sentence once per turn.
        key = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
        if key and key in self._said_this_turn:
            return
        self._said_this_turn.add(key)
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._start_locked()
            self._q.put(s)
            self.recent = (self.recent + " " + s)[-600:]

    def is_echo(self, heard: str) -> bool:
        """Does `heard` look like our own recent speech coming back through the
        mic? True when most of its words appear, in order, in what we said."""
        h = re.sub(r"[^a-z0-9' ]", " ", heard.lower()).split()
        r = re.sub(r"[^a-z0-9' ]", " ", self.recent.lower()).split()
        if len(h) < 2 or not r:
            return False
        pos, matched = 0, 0
        for w in h:
            try:
                pos = r.index(w, pos) + 1; matched += 1
            except ValueError:
                continue
        return matched / len(h) >= 0.6

    def strip_echo(self, heard: str) -> str:
        """What is left of `heard` once our own speech is taken off the front.
        An utterance that began while Nova was talking holds a run of her words
        first and, maybe, the user's reply after them. Her words come back as one
        contiguous run (whisper may drop or mangle a couple), so matching stops at
        the first big jump - a reply that quotes her options stays the user's."""
        raw = heard.split()
        r = re.sub(r"[^a-z0-9' ]", " ", self.recent.lower()).split()
        pos, last, matched, misses = None, -1, 0, 0
        for i, w in enumerate(raw):
            k = re.sub(r"[^a-z0-9']", "", w.lower())
            if not k:
                continue
            j = next((j for j in range(pos or 0, len(r) if pos is None else min(len(r), pos + 3))
                      if r[j] == k), None)
            if j is None:
                misses += 1
                if pos is not None and misses > 2:
                    break
                continue
            pos, last, matched, misses = j + 1, i, matched + 1, 0
        if matched < 2:
            return heard.strip()
        return " ".join(raw[last + 1:]).strip()

    # ------------------------------------------------------------ control
    def stop(self) -> bool:
        """Cut everything, now."""
        self._pending = ""
        with self._lock:
            was = self._thread is not None and self._thread.is_alive()
            self._stop.set()
            if self._player is not None:
                self._player.stop()
            q = self._q
        if q is not None:
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
            q.put(None)
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout=10)
        return was

    def wait(self, timeout: Optional[float] = None) -> None:
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout)

    # ------------------------------------------------------------ worker
    def _start_locked(self) -> None:
        self._stop = threading.Event()
        self._q = queue.Queue()
        self._thread = threading.Thread(target=self._run, args=(self._q, self._stop),
                                        name="speaker", daemon=True)
        self._thread.start()

    def _run(self, q: "queue.Queue", stop: threading.Event) -> None:
        player = Player(self._use_aec())
        try:
            player.open()
        except Exception as exc:
            log.error("player: %s", exc)
            return
        with self._lock:
            self._player = player
        self.speaking.set()
        if self._on_state:
            self._on_state(True)
        # Two stages so the stream never runs dry: a synth thread turns sentences
        # into PCM ahead of time; this thread feeds the player continuously and
        # pads with silence while the next sentence is still being made. Before,
        # synthesis happened between writes, so whenever the GPU was slow (the
        # LLM still generating, a render running) the stream underran and the
        # user heard cuts and pops "like a loose aux cable".
        pcm_q: "queue.Queue" = queue.Queue()
        END, IDLE = object(), object()

        def synth_loop():
            try:
                while not stop.is_set():
                    try:
                        item = q.get(timeout=0.3)
                    except queue.Empty:
                        continue
                    if item is None:
                        pcm_q.put(END); continue
                    try:
                        for audio in self.tts.synth(item, self._voice(), self._speed()):
                            if stop.is_set():
                                return
                            pcm_q.put(to_pcm16(audio))
                    except SpeechError as exc:
                        log.error("tts: %s", exc)
            finally:
                pcm_q.put(IDLE)
        threading.Thread(target=synth_loop, name="tts", daemon=True).start()

        silence = b"\x00" * (OUT_RATE * 20 // 1000 * 2)     # 20 ms
        last_end = None
        try:
            while not stop.is_set():
                try:
                    chunk = pcm_q.get(timeout=0.02)
                except queue.Empty:
                    if last_end is not None and time.monotonic() - last_end > 1.5:
                        break                                   # utterance over, nothing new: close
                    if not player.write(silence):               # keep the stream fed
                        return
                    continue
                if chunk is IDLE:
                    break
                if chunk is END:
                    last_end = time.monotonic(); continue
                last_end = None
                if not player.write(chunk):
                    return
            if not stop.is_set():
                player.close()
        finally:
            player.stop()
            self.speaking.clear()
            if self._on_state:
                self._on_state(False)
            with self._lock:
                if self._player is player:
                    self._player = None
