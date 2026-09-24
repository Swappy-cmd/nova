"""The resident process. Started by `companion start`, stopped by
`companion stop`, and between those two it:

  - listens on the microphone (VAD -> whisper), unless muted
  - answers with the model, speaking sentence by sentence while it thinks
  - runs tools (memory, reminders, screen, keyboard/mouse, web)
  - fires reminders on time
  - takes commands on a Unix socket (mute, say, ask, status, quit)

On stop it releases *everything*: speech models, the Ollama model, the
echo-cancel module, the virtual input devices. Nothing stays in VRAM or RAM.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from . import __version__, tools
from .activity import Activity
from .audio import EchoCancel, Mic, FRAME_BYTES, FRAME_MS, set_mic_mute
from .config import Config, CONFIG_DIR, DB, LOGFILE, PIDFILE, RUNTIME_DIR, SOCKET, ensure_dirs
from .control import ControlError, Devices, Guard
from .llm import LlmError, Ollama
from .memory import Memory
from .screen import LiveScreen, ScreenError, as_base64_png, crop_base64_png, display_off, mean_brightness, png_size, screenshot
from .speaker import Speaker
from .state import State
from .macros import Macros
from .partner import Partner
from .discord_bridge import DiscordBridge
from .cameras import Ezviz, RoomMemory
from .router import NONE, SEVERAL, Router, build_snapshot
from .speech import Speech, pcm16_to_float
from .videos import Jobs as VideoJobs

log = logging.getLogger("companion.daemon")

# Whisper invents these on silence/noise. Short transcripts matching them are dropped.
_HALLUCINATIONS = {"thank you", "thanks", "you", "bye", "thank you for watching", "subscribe", "thanks for watching",
                   "the end", "so", "hmm", "oh", "uh", "um", "okay", "ok", "allah", "amen", "subtitles by",
                   "amara org", "www", "please subscribe", "like and subscribe", "music", "applause", "laughter",
                   "i", "a", "the", "and", "yeah", "bye bye", "see you", "goodbye", "silence", "foreign"}
_UNFINISHED = re.compile(r"\b(and|but|so|or|because|then|if|when|which|that|to|with|for|of|the|a|an|my|is|are|i|i'm|"
                         r"like|um|uh|also|plus|hmm)\W*$", re.I)


def looks_finished(text: str) -> bool:
    """Would a listener think the sentence is over? Ends with . ? ! and not
    on a dangling word, or is long enough that we should not wait."""
    t = text.strip()
    if not t:
        return False
    if _UNFINISHED.search(t):
        return False
    return t[-1] in ".?!" or len(t.split()) > 25
_FLAG = re.compile(r"^\W*(?:(?:hey |ok |okay )?\w+[,!]?\s+)?(that('s| was| is) (wrong|not right|not what i (asked|meant|wanted))|"
                   r"wrong (tool|file|answer)|you (didn't|did not) (do|actually do) (that|it)|flag (that|this|it))\b", re.I)
FLAGGED = Path.home() / "AI" / "companion" / "logs" / "flagged.md"
_HOLD = re.compile(r"^\W*(?:(?:hey |ok |okay )?\w+[,!]?\s+)?(give me (a|one|two|five) (sec|second|seconds|moment|minute|minutes|min)|"
                   r"hold on|hang on|wait a (sec|second|moment|minute|bit)|one (sec|second|moment|minute)|just a (sec|second|moment|minute)|"
                   r"be right back|brb|don't (listen|respond|answer) for a (bit|while|moment)|hold that thought)\b", re.I)
_RESUME = re.compile(r"^\W*(i'?m back|okay|ok|resume|continue|i'?m here|carry on|go on|back)\W*$", re.I)
_STOP = re.compile(r"^\W*(?:(?:hey |ok |okay )?\w+[,!]?\s+)?(stop|stop it|halt|shut up|quiet|enough|cancel that|wait)\b\W*$", re.I)
_YES = re.compile(r"^\W*(yes|yeah|yep|yup|sure|go ahead|do it|confirm|ok|okay|please do)\b", re.I)
_NO = re.compile(r"^\W*(no|nope|don't|do not|cancel|stop|never mind|nevermind)\b", re.I)
_NOTIFY_ID = RUNTIME_DIR / "notify.id"
# What the user asked for implies a tool. If the turn ends without that tool
# having been called, the model narrated instead of acting - nudge it once.
_INTENT_TOOLS = [
    (re.compile(r"\b(make|create|generate|turn .{0,40} into|do)\b.{0,60}\b(video|animation)\b|\b(video|animation)\b.{0,40}\b(from|of|about)\b", re.I | re.S),
     {"make_study_video"}),
    (re.compile(r"\bremind (me|us)\b|\bset (a|an) (reminder|alarm)\b", re.I), {"set_reminder"}),
    (re.compile(r"\b(remember|don't forget|keep in mind|note down|write down|save (a|this|that) note)\b", re.I),
     {"remember", "save_note"}),
    (re.compile(r"\b(search|google|look up|find out)\b", re.I), {"web_search", "fetch_page"}),
    (re.compile(r"\b(open|launch|start)\b.{0,30}\b(app|browser|firefox|terminal|files|settings|editor)\b", re.I),
     {"open_app"}),
    (re.compile(r"\b(look at|check|read|see)\b.{0,20}\bscreen\b|\bwhat('s| is) on (my|the) screen\b", re.I),
     {"look_at_screen"}),
    (re.compile(r"\b(scan|map|survey)\b.{0,20}\b(room|flat|apartment)\b|\b(room|flat|place)\b.{0,15}\b(messy|tidy|clean|mess)\b|"
                r"\b(is it|is the room|how) (messy|tidy|clean)\b", re.I), {"camera_control"}),
    (re.compile(r"\b(move|turn|pan|tilt|rotate|point|swing)\b.{0,25}\bcamera\b|\bcamera\b.{0,20}\b(left|right|up|down)\b|"
                r"\b(night vision|ir led|infrared|siren|privacy mode|sleep mode|auto[- ]?track|motion (alerts?|events?|detection))\b", re.I),
     {"camera_control"}),
    (re.compile(r"\b(camera|cctv|webcam)\b|\b(what|who|anyone|anybody|is (anyone|anybody|someone))\b.{0,25}\b(in the|at the) (flat|room|house|home|kitchen|hall|door|bedroom)\b", re.I),
     {"look_at_camera"}),
    (re.compile(r"\b(hover|mouse over|move (the )?(mouse|cursor|pointer))\b", re.I), {"move_mouse"}),
    (re.compile(r"\b(click|tap|double[- ]click|right[- ]click|press)\b.{0,30}\b(button|icon|link|avatar|tab|menu|on|the)\b", re.I),
     {"click_at", "press_keys"}),
    (re.compile(r"\bscroll\b", re.I), {"scroll"}),
    (re.compile(r"\b(i(?:'m| am) (now )?(working on|doing|starting|focus(ing|ed) on|stuck on|waiting (for|on)|done with|finished with)|"
                r"i (just )?(started|finished|completed|submitted|gave up on)|note where (i|we) left off|(add|put) (this|that|it) to my (tasks|priorities|list))\b", re.I),
     {"update_state"}),
    (re.compile(r"\S+\.(md|txt|py|json|csv|pdf|toml|yaml|yml|sh|html)\b", re.I),
     {"read_file", "read_aloud", "find_files", "write_file", "replace_in_file", "make_study_video", "list_files"}),
    (re.compile(r"\bclipboard\b", re.I), {"read_clipboard"}),
    # Folders must be looked at, never described from memory ("go through every folder in my AI folder").
    (re.compile(r"\b(go through|look (in|at|inside)|show me|list|what('s| is) (in|inside)|open up|check)\b"
                r".{0,40}\b(folders?|directory|directories|sub[- ]?folders?)\b|"
                r"\b(every|each|all (of )?(my|the)?) ?(sub[- ]?)?folders?\b", re.I),
     {"list_files", "find_files"}),
    # A file referred to by description must be located with a file tool, not asked about.
    (re.compile(r"\b(my|the|that|this) (\w+ ){0,2}(notes?|file|report|document|essay|assignment|pdf|sheet|slides?|readme)\b", re.I),
     {"find_files", "read_file", "read_aloud", "list_files", "make_study_video"}),
    (re.compile(r"\bwhen i say\b|\bmake (a|me a) (voice )?shortcut\b", re.I), {"add_shortcut"}),
    (re.compile(r"^\W*run\b(?!.*\btests?\b)|\brun (the|a|this|that) command\b|\bexecute\b|\bin (the|my) terminal\b", re.I), {"run_command"}),
    (re.compile(r"\b(talk|speak|sound|be|act|answer|reply) (more|less|like|as|in a|a bit|with)\b|\bcall me\b|\bchange your (tone|voice style|personality|attitude)\b|"
                r"\b(shorter|longer) (answers|replies)\b|\bfrom now on\b", re.I),
     {"set_style", "reset_style"}),
    (re.compile(r"\b(normal|default|usual) (tone|self|personality|style)\b|\breset your (tone|style|personality)\b", re.I),
     {"reset_style"}),
    (re.compile(r"\b(work|collaborate) with (chat ?gpt|gpt)\b|\bask (chat ?gpt|gpt) to help\b|\bpartner loop\b", re.I),
     {"start_partner_loop", "stop_partner_loop", "resume_partner_loop", "partner_status"}),
    (re.compile(r"\bask (chat ?gpt|gpt)\b", re.I), {"ask_chatgpt", "start_partner_loop"}),
    # Looking at the ChatGPT window (status / done? / show / log in) - never re-asking: offering
    # ask_chatgpt here made the model re-send the previous question (24 Sep).
    (re.compile(r"\b(log ?in|sign ?in)\b.{0,20}\b(chat ?gpt|gpt)\b|\b(chat ?gpt|gpt)\b.{0,40}\b(logged in|log ?in|status|done|finished|"
                r"still (writing|typing|answering)|conversation|replies|answers|responses|scroll|show)\b|"
                r"\b(scroll|go|jump|show)\b.{0,30}\b(chat ?gpt|gpt)('s)?\b.{0,20}\b(answer|reply|response|message)s?\b", re.I),
     {"chatgpt_window"}),
    (re.compile(r"\b(switch|change|use|swap) (to )?(a |the )?(smarter|bigger|faster|smaller|better|different|other|\d+b) (model|brain|ai)\b|"
                r"\b(switch|change|swap) (your )?model\b|\bwhich models? (do you have|are installed|can you use)\b", re.I),
     {"set_model", "list_models"}),
    (re.compile(r"\b(narrate|read (\w+ ){0,3}(out loud|aloud|to me|word (by|for) word|in full|entirely|verbatim)|"
                r"read (the|this|that) (whole|entire|full))\b", re.I),
     {"read_aloud"}),
]


_FILE_KEY = [
    re.compile(r"""(?:called|named|titled)\s+["'“]?([A-Za-z0-9][\w.\- ]{1,40}?)["'”]?(?=[\s.,;!?]|$)""", re.I),
    re.compile(r"""["'“]([^"'”]{2,40})["'”]"""),
    re.compile(r"\b(?:my|the|that|this)\s+((?:[\w\-]+\s){0,2}?[\w\-]+)\s+(?:notes?|file|report|document|essay|assignment|pdf|sheet|slides?|zip|archive|folder)\b", re.I),
    re.compile(r"\bfind\s+(?:me\s+)?(?:the\s+|my\s+|a\s+)?([\w\-]{3,})", re.I),
]
_KEY_STOP = {"file", "files", "notes", "note", "report", "document", "it", "that", "this", "my", "the", "a", "an",
             "some", "any", "zip", "tar", "folder", "download", "downloaded", "thing", "one"}


def guess_file_keyword(text: str) -> str:
    """The word most likely to be (part of) the file name in a request."""
    for rx in _FILE_KEY:
        m = rx.search(text)
        if m:
            words = [w for w in re.split(r"\s+", m.group(1).strip(" .,'\"")) if w.lower() not in _KEY_STOP]
            if words:
                return " ".join(words[:3])
    return ""


_READ_ONLY_TOOLS = frozenset({"list_files", "find_files", "read_file", "web_search", "fetch_page", "recall",
                              "look_at_screen", "read_clipboard", "list_reminders", "get_state"})


def _repeat_of(name: str, args: dict, executed: list) -> bool:
    for n, a in executed:
        if n != name:
            continue
        if name == "type_text":
            t1, t2 = str(args.get("text", "")).strip().lower(), str(a.get("text", "")).strip().lower()
            if t1 and t2 and (t1 in t2 or t2 in t1):
                return True
        elif a == args:
            return True
    return False


_SCREEN_POINTER_TOOLS = frozenset({"scroll", "click_at", "move_mouse", "press_keys", "look_at_screen"})


def _missing_tools(user_text: str, called: set) -> set:
    missing = set()
    for rx, names in _INTENT_TOOLS:
        if rx.search(user_text) and not (names & called):
            missing |= names
    # ChatGPT's window is moved by the page itself (verified); the screenshot wheel is not for it.
    if "chatgpt_window" in missing or "chatgpt_window" in called:
        missing -= _SCREEN_POINTER_TOOLS
    return missing


def notify(cfg: Config, title: str, body: str = "", ms: int = 3000) -> None:
    """One bubble, replaced in place, so status changes never pile up."""
    if not cfg.notify:
        return
    try:
        prev = _NOTIFY_ID.read_text().strip() if _NOTIFY_ID.exists() else "0"
        r = subprocess.run(["notify-send", "-a", cfg.name, "-t", str(ms), "-p", "-r", prev or "0", title, body],
                           capture_output=True, text=True, timeout=5)
        if r.stdout.strip().isdigit():
            _NOTIFY_ID.write_text(r.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        pass


# The ten tools that are ~80 % of all real use (ai tools), plus the few a conversation
# needs to stay honest. When the router is unsure, Nova used to hand the model all 51
# tools - ~19.6 k chars of schema - and those are exactly the turns that sprayed 27-44
# calls (21 Sep). Core + whatever the request clearly implies is offered instead.
_CORE_TOOLS = frozenset({"find_files", "read_file", "read_aloud", "list_files", "open_app",
                         "look_at_screen", "set_reminder", "remember", "recall", "update_state",
                         "save_note", "current_datetime", "web_search"})


def _lexical_tools(user_text: str, offered: List[dict]) -> set:
    """Rare tools stay reachable: match the request's own words against tool names and
    descriptions ("camera" -> camera_control, "chatgpt" -> the partner tools)."""
    words = {w for w in re.findall(r"[a-z]{4,}", user_text.lower())}
    if not words:
        return set()
    hits = set()
    for t in offered:
        f = t["function"]
        name_words = set(f["name"].lower().split("_"))
        if words & name_words:
            hits.add(f["name"]); continue
        desc = set(re.findall(r"[a-z]{4,}", f.get("description", "").lower()))
        if len(words & desc) >= 2:
            hits.add(f["name"])
    return hits


def _dedupe_sentences(text: str) -> str:
    """Drop sentences the turn already said. Each tool round narrates, so the raw reply
    reads "Okay, let me look at the screen." three times over (21 Sep)."""
    out, seen = [], set()
    # Split on sentence ends even when the model runs them together without a space
    # ("Brave is open.Brave is open." - 22 Sep), and keep the spacing readable.
    for part in re.split(r"(?<=[.!?])(?:\s+|(?=[A-Z\u201c'\"]))", text):
        key = re.sub(r"[^a-z0-9]+", " ", part.lower()).strip()
        if key and key in seen:
            continue
        seen.add(key)
        out.append(part)
    return " ".join(out).strip()


def _machine_facts() -> str:
    """What computer this is. Without it the model guesses macOS: it ran `open -a Terminal`
    and the vision model reported "a Brave window on macOS" (21 Sep)."""
    try:
        pretty = next(l.split("=", 1)[1].strip().strip('"') for l in
                      Path("/etc/os-release").read_text().splitlines() if l.startswith("PRETTY_NAME="))
    except (OSError, StopIteration):
        pretty = "Linux"
    desktop = os.environ.get("XDG_CURRENT_DESKTOP", "GNOME")
    session = os.environ.get("XDG_SESSION_TYPE", "wayland")
    return (f"THIS COMPUTER: {pretty}, {desktop} on {session}, bash shell, user's home is {Path.home()}. "
            f"It is NOT macOS and NOT Windows: there is no `open`, no `osascript`, no Finder, no Spotlight. "
            f"Terminal app is Ptyxis ('terminal'); browsers are Brave and Firefox; files app is Nautilus ('files'). "
            f"If you do run a command it is bash, so Linux syntax only - but files are found and read with "
            f"find_files/read_file/list_files, NEVER with run_command.")


class Daemon:
    def __init__(self, cfg: Optional[Config] = None) -> None:
        ensure_dirs()
        self.cfg = cfg or Config.load()
        self.started = time.time()
        self._quit = threading.Event()
        self.muted = self.cfg.start_muted
        self.activity = Activity()
        self.guard = Guard(self.activity, lambda: self.cfg.freeze_seconds, self._on_freeze)
        self.screen = LiveScreen(idle_s=self.cfg.screen_feed_idle_s, log=log)
        self.devices = Devices(self.activity, desktop=self.screen)
        self.aec = EchoCancel()
        self.llm = Ollama(self.cfg.ollama, self.cfg.model, self.cfg.keep_alive)          # reasoning / conversation
        self.router = Router(self.cfg.ollama, self.cfg.router_model, self.cfg.router_keep_alive,
                             self.cfg.router_num_gpu, self.cfg.router_min_confidence,
                             self.cfg.router_num_ctx)                                    # tool choice only
        self.active_files: List[str] = []   # recent file paths from tool calls, for the router snapshot
        self.memory = Memory(DB, self.cfg.ollama, self.cfg.embed_model)
        self.speech = Speech(self.cfg.whisper_model, self.cfg.language, self.cfg.voice, self.cfg.vad_threshold)
        self.speaker = Speaker(self.speech.tts, lambda: self.cfg.voice, lambda: self.cfg.speed,
                               lambda: self.aec.active)
        self.videos = VideoJobs(self._announce, before=self._park_models, after=self._unpark_models)
        self.parked = False           # LLMs unloaded for a heavy job (study video); canned replies until it ends
        self.cstate = State()          # current-state.md (what Ab is working on)
        self.macros = Macros()         # voice shortcuts, run without the model
        self.partner = Partner(self)   # ChatGPT partner loop
        self.discord = DiscordBridge(self)   # phone access (text + voice channel), see discord_bridge.py
        self.ezviz = Ezviz(self.cfg)         # camera controls through EZVIZ's cloud API, see cameras.py
        self.room = RoomMemory(self.ezviz, self._camera_look, self._camera_frame)   # scan / point at / tidy check
        self.last_confirm = ""         # "yes" | "no" | "timeout" - set by confirm()
        self.last_inference_model = "" # model name reported by Ollama for the most recent chat request
        self.last_route = None         # the router's Decision for the most recent turn
        self.history: List[dict] = []
        self._speak_turn = True
        self.last_tools: List[dict] = []
        self.last_turn: Dict[str, Any] = {}
        self.last_exchange = 0.0
        self.last_activity = time.time()
        self.resting = False
        self.hold = False                # "give me a second": listen, but act only when addressed by name
        self._turn_lock = threading.Lock()
        self._voice_lock = threading.Lock()
        self._voice_pending: List[str] = []   # said while a turn was running; answered together
        self._gen_stop = threading.Event()
        self._confirm: Optional[Dict[str, Any]] = None
        self._last_shot: Optional[tuple] = None      # (w, h) of the last screenshot given to the model
        self.state = "starting"
        self._threads: List[threading.Thread] = []

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        os.chdir(Path.home())
        PIDFILE.write_text(str(os.getpid()))
        if not self.llm.alive():
            raise RuntimeError(f"Ollama is not reachable at {self.cfg.ollama}")
        notify(self.cfg, f"{self.cfg.name} is waking up", "loading speech models...")
        timings = self.speech.load()
        if self.cfg.echo_cancel:
            master = None if self.cfg.mic in ("", "auto") else self.cfg.mic
            self.aec.load(source_master=master, noise_suppression=self.cfg.noise_suppression,
                          auto_gain=self.cfg.auto_gain)
        if self.cfg.allow_control:
            try:
                self.devices.open()
            except Exception as exc:
                log.warning("input devices unavailable: %s", exc)
                self.cfg.allow_control = False
        threading.Thread(target=self.llm.warm, name="warm-llm", daemon=True).start()
        self._catch_up_summaries()
        set_mic_mute(self.muted)
        self._inhibit = None
        if self.cfg.keep_awake and shutil.which("gnome-session-inhibit"):
            # Held for as long as this process lives: no screen blank, no idle suspend.
            self._inhibit = subprocess.Popen(["gnome-session-inhibit", "--inhibit", "idle:suspend", "--inhibit-only",
                                              "--app-id", "nova", "--reason", "Nova is listening"],
                                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            log.info("keeping the session awake (gnome-session-inhibit pid %d)", self._inhibit.pid)
        self.state = "muted" if self.muted else "listening"
        for target, name in ((self._listen_loop, "listener"), (self._reminder_loop, "reminders"),
                             (self._socket_loop, "control"), (self._idle_loop, "idle")):
            t = threading.Thread(target=target, name=name, daemon=True)
            t.start()
            self._threads.append(t)
        log.info("ready in %.1fs (%s)", time.time() - self.started, timings)
        ver = os.environ.get("NOVA_VERSION", "")
        if self.cfg.greet and not self.muted:
            n = len(self.memory.pending_reminders())
            self.speaker.say(f"{self.cfg.name} here." + (f" Version {ver}." if ver and ver != "main" else "") +
                             (f" You have {n} reminder{'s' if n != 1 else ''} pending." if n else ""))
        self.discord.start()                                     # no-op unless a token is configured
        if self.partner.state.get("status") == "running":      # interrupted by a crash/restart: carry on
            log.info("partner loop was running before restart - resuming")
            self.partner.resume()
        notify(self.cfg, f"{self.cfg.name} is listening" if not self.muted else f"{self.cfg.name} is muted",
               "say something, or press the mute hotkey")

    def run_forever(self) -> None:
        signal.signal(signal.SIGTERM, lambda *_: self._quit.set())
        signal.signal(signal.SIGINT, lambda *_: self._quit.set())
        self.start()
        try:
            while not self._quit.is_set():
                self._quit.wait(1.0)
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        log.info("shutting down")
        self.state = "stopping"
        self._quit.set()
        self._gen_stop.set()
        self.speaker.stop()
        try:
            self._summarise_current_session()
        except Exception as exc:
            log.warning("session summary skipped: %s", exc)
        self.speech.release()
        self.llm.unload()
        try:
            self.router.unload()
            self.llm.unload(self.cfg.embed_model)
        except Exception:
            pass
        self.aec.unload()
        self.discord.stop()
        self.screen.stop()
        if getattr(self, "_inhibit", None):
            self._inhibit.terminate()
        set_mic_mute(False)
        self.devices.close()
        for p in (SOCKET, PIDFILE):
            try:
                p.unlink()
            except OSError:
                pass
        notify(self.cfg, f"{self.cfg.name} has stopped", "everything unloaded")
        log.info("stopped")

    # ------------------------------------------------------------ state
    def set_muted(self, muted: bool) -> None:
        self.muted = muted
        set_mic_mute(muted)
        self.state = "muted" if muted else "listening"
        notify(self.cfg, f"{self.cfg.name}: {'muted' if muted else 'listening'}",
               "" if muted else "microphone is live", 2500)
        log.info("microphone %s", "muted" if muted else "unmuted")

    def _on_freeze(self, frozen: bool) -> None:
        if frozen:
            self.devices.forget_position()      # the human moved the mouse; glide from the centre next time
            notify(self.cfg, f"{self.cfg.name}: paused", "you're using the computer - I'll wait", 2000)

    def status(self) -> dict:
        return {"version": __version__, "nova_version": os.environ.get("NOVA_VERSION", "dev"), "state": self.state, "muted": self.muted, "resting": self.resting, "hold": self.hold,
                "idle_s": int(time.time() - self.last_activity),
                "speaking": self.speaker.speaking.is_set(), "model": self.llm.model,
                "model_used": self.last_inference_model, "router_model": self.router.model,
                "voice": self.cfg.voice, "listen_mode": self.cfg.listen_mode,
                "echo_cancel": self.aec.active, "control": self.cfg.allow_control,
                "uptime_s": int(time.time() - self.started), "history_turns": len(self.history) // 2,
                "memory": self.memory.stats(), "pid": os.getpid()}

    # ------------------------------------------------------------ listening
    def _listen_loop(self) -> None:
        mic = Mic(use_aec=self.aec.active)
        try:
            mic.open()
        except Exception as exc:
            log.error("microphone unavailable: %s", exc)
            self.state = "no-mic"
            return
        vad = self.speech.vad
        pre: List[bytes] = []
        buf: List[bytes] = []
        in_speech = False
        speech_ms = silence_ms = 0
        pre_frames = max(1, 400 // FRAME_MS)
        checked_at = 0            # silence_ms at which we last transcribed this utterance
        partial = ""
        barge_checked = False
        heard_me = False          # this utterance overlapped Nova's own speech
        try:
            for frame in mic.frames():
                if self._quit.is_set():
                    break
                if self.muted:
                    in_speech = False; buf = []; pre = []
                    continue
                talking = vad.is_speech(frame)
                if not in_speech:
                    pre.append(frame)
                    if len(pre) > pre_frames:
                        pre.pop(0)
                    if talking:
                        in_speech = True
                        buf = list(pre); speech_ms = FRAME_MS; silence_ms = 0; checked_at = 0; partial = ""
                        barge_checked = False
                        heard_me = self.speaker.speaking.is_set()
                    continue
                buf.append(frame)
                if not heard_me and self.speaker.speaking.is_set():
                    heard_me = True
                if talking:
                    speech_ms += FRAME_MS; silence_ms = 0
                    # Barge-in: only for real speech, not a cough or a door. After
                    # 0.8 s of sound, transcribe what we have; interrupt only if it
                    # is at least two confident words.
                    if (self.cfg.barge_in and self.speaker.speaking.is_set() and self.aec.active
                            and speech_ms >= self.cfg.barge_in_ms and not barge_checked):
                        barge_checked = True
                        try:
                            t, nsp, lp = self.speech.stt.transcribe_scored(pcm16_to_float(b"".join(buf)))
                        except Exception:
                            t, nsp, lp = "", 1.0, -9.0
                        w = re.sub(r"[^a-z' ]", "", t.lower()).split()
                        if self.speaker.is_echo(t):
                            # our own voice leaking past the echo canceller - never an interruption
                            log.info("ignored my own voice while speaking (%r)", t[:40])
                        elif len(w) >= 2 and nsp < 0.5 and lp > -1.0 and " ".join(w) not in _HALLUCINATIONS:
                            log.info("barge-in: user is talking over me (%s)", t[:60])
                            self._interrupt()
                        else:
                            log.info("ignored noise while speaking (%r)", t[:40])
                else:
                    silence_ms += FRAME_MS
                # Decide whether the utterance is over. At `silence_ms` we look at
                # what was said so far: a finished-sounding sentence is dispatched
                # right away; an unfinished one ("...and then") gets until
                # `max_pause_ms` for the rest to arrive.
                done = False
                if speech_ms > 60_000 or silence_ms >= self.cfg.max_pause_ms:
                    done = True
                elif silence_ms >= self.cfg.silence_ms and checked_at == 0 and speech_ms >= self.cfg.min_speech_ms:
                    checked_at = silence_ms
                    if not self.speaker.speaking.is_set() or self.aec.active:
                        try:
                            self._touch(); self._ensure_loaded()
                            partial, nsp, lp = self.speech.stt.transcribe_scored(pcm16_to_float(b"".join(buf)))
                        except Exception as exc:
                            log.warning("early transcription failed: %s", exc); partial = ""
                        done = looks_finished(partial)
                if done:
                    in_speech = False
                    vad.reset()
                    if speech_ms >= self.cfg.min_speech_ms:
                        audio = pcm16_to_float(b"".join(buf))
                        if heard_me and not self.aec.active and not self.speaker.speaking.is_set():
                            # Began while Nova was talking but ended after she stopped: the utterance
                            # only closes after a pause, so a long reply finished first and the whole
                            # echo used to go through as the user's words (24 Sep: Nova answered her
                            # own replies). Keep only what follows her words, if anything.
                            threading.Thread(target=self._on_echo_tail, args=(audio,), daemon=True).start()
                            buf = []; pre = []; checked_at = 0; partial = ""
                            continue
                        if self.speaker.speaking.is_set() and not self.aec.active:
                            # No echo canceller (default: the WebRTC one broke Nova's own voice on this
                            # machine). Most of what we hear while speaking is ourselves - but "stop" and a
                            # real interruption must still work, so transcribe and filter instead of dropping.
                            try:
                                t, nsp, lp = self.speech.stt.transcribe_scored(audio)
                            except Exception:
                                t, nsp, lp = "", 1.0, -9.0
                            w = re.sub(r"[^a-z' ]", "", t.lower()).split()
                            if not w or self.speaker.is_echo(t):
                                log.info("ignored my own voice while speaking (%r)", t[:40])
                            elif _STOP.match(t):
                                log.info("stop word while speaking (%s)", t[:40]); self._interrupt()
                            elif self.cfg.barge_in and len(w) >= 3 and nsp < 0.4 and lp > -0.8:
                                log.info("barge-in: user is talking over me (%s)", t[:60])
                                self._interrupt()
                                threading.Thread(target=self._on_audio, args=(audio,), daemon=True).start()
                            else:
                                log.info("ignored noise while speaking (%r)", t[:40])
                            buf = []; pre = []; checked_at = 0; partial = ""
                            continue
                        threading.Thread(target=self._on_audio, args=(audio,), daemon=True).start()
                    buf = []; pre = []; checked_at = 0; partial = ""
        finally:
            mic.close()

    def _on_echo_tail(self, audio: np.ndarray) -> None:
        """An utterance that overlapped Nova's speech: drop her words, pass on the rest."""
        try:
            t, nsp, lp = self.speech.stt.transcribe_scored(audio)
        except Exception as exc:
            log.error("transcription failed: %s", exc)
            return
        rest = self.speaker.strip_echo(t)
        norm = re.sub(r"[^a-z' ]", "", rest.lower()).strip()
        if not norm or norm in _HALLUCINATIONS or len(norm.split()) < 2 and not _STOP.match(rest):
            log.info("ignored my own voice (%r)", t[:60])
            return
        if nsp > 0.7 or lp < -1.3:
            log.info("dropped low-confidence tail after my voice: %s", rest)
            return
        log.info("heard after my own voice (%.1fs audio): %s  [dropped: %s]",
                 len(audio) / 16000, rest, t[:len(t) - len(rest)].strip()[:60])
        self.on_utterance(rest, source="voice")

    def _on_audio(self, audio: np.ndarray) -> None:
        t0 = time.monotonic()
        self._touch()
        self._ensure_loaded()
        try:
            text, nsp, lp = self.speech.stt.transcribe_scored(audio)
        except Exception as exc:
            log.error("transcription failed: %s", exc)
            return
        norm = re.sub(r"[^a-z' ]", "", text.lower()).strip()
        words = norm.split()
        if not norm or (len(words) <= 3 and norm in _HALLUCINATIONS):
            return
        # Whisper's own confidence: nonsense on noise has a high no-speech
        # probability and a poor log-probability. Short outputs get a stricter bar.
        if nsp > 0.7 or lp < -1.3 or (len(words) <= 2 and (nsp > 0.4 or lp < -0.8)):
            log.info("dropped low-confidence transcript (no_speech %.2f, logprob %.2f): %s", nsp, lp, text)
            return
        log.info("heard (%.2fs, %.1fs audio): %s", time.monotonic() - t0, len(audio) / 16000, text)
        self.on_utterance(text, source="voice")

    def _interrupt(self) -> None:
        self._gen_stop.set()
        self.speaker.stop()

    # ------------------------------------------------------------ the turn
    def _addressed(self, text: str) -> Optional[str]:
        """If the text starts with Nova's name (tolerating whisper's spelling), return the rest."""
        name = self.cfg.name.lower()
        fuzzy = "".join(f"[{c}\\w]" if i else c for i, c in enumerate(name)) if len(name) > 2 else re.escape(name)
        m = re.match(rf"^\W*(hey|hi|ok|okay|yo)?\W*(?:{re.escape(name)}|{fuzzy})\b\W*", text, re.I)
        return text[m.end():].strip() if m else None

    # "Hey Nova" with nothing after it does not need a sentence back - Siri answers with a
    # sound and waits. No model call, so it comes back instantly instead of in 5 s.
    _ACKS = ("Mm?", "Yeah?", "Mhm?", "Yes?")

    def on_utterance(self, text: str, source: str = "voice") -> Optional[str]:
        if source == "voice" and self.cfg.terse and not self.hold:
            rest = self._addressed(text)
            if rest is not None and not rest.strip():
                ack = random.choice(self._ACKS)
                log.info("name only -> %s", ack)
                self._touch()
                self.speaker.say(ack)
                return ack
        # "Give me a second": acknowledge, then ignore speech until addressed by name.
        if source == "voice" and self.hold:
            rest = self._addressed(text)
            if rest is None:
                log.info("on hold, ignored: %s", text[:80])
                return None
            self.hold = False
            self.state = "muted" if self.muted else "listening"
            log.info("hold released")
            notify(self.cfg, f"{self.cfg.name}: listening again", "", 2000)
            if not rest or _RESUME.match(rest):
                self.speaker.say("I'm here.")
                return "resumed"
            text = rest
        elif source == "voice" and _HOLD.match(text) and not self.hold:
            self.hold = True
            self.state = "on hold"
            log.info("on hold until addressed by name")
            if self.speaker.speaking.is_set():
                self._interrupt()
            self.speaker.say(self.cfg.hold_reply)
            notify(self.cfg, f"{self.cfg.name}: on hold", f"say '{self.cfg.name}, ...' to continue", 4000)
            return "on hold"
        elif source == "text" and self.hold:
            self.hold = False            # typing to it counts as addressing it
            self.state = "muted" if self.muted else "listening"
        # "Stop" is handled here, before the model, so it works mid-automation.
        # A stop must land while Nova is THINKING too - on 22 Sep "Hey Nova, Stop!" arrived
        # mid-thought, missed this branch, and was queued like a normal request instead.
        busy = (self.speaker.speaking.is_set() or self.state.startswith("tool") or self.guard.frozen
                or self._turn_lock.locked() or bool(self._voice_pending))
        if _STOP.match(text) and busy:
            log.info("stop word heard (%s)", self.state)
            self.guard.abort.set()
            self._interrupt()
            with self._voice_lock:                     # drop everything queued behind it
                dropped, self._voice_pending = len(self._voice_pending), []
            if dropped:
                log.info("dropped %d queued utterance(s) on stop", dropped)
            return "stopped"
        # "That was wrong" - record the previous turn for the test suite, no model involved.
        if _FLAG.match(text) and self.last_turn:
            self.flag_last_turn(text)
            self.speaker.say("Noted, I've flagged that.")
            return "flagged"
        # Voice shortcuts: fixed phrase -> fixed actions, no model.
        hit = self.macros.match(text) if not (self._confirm and self._confirm.get("answer") is None) else None
        if hit:
            phrase, actions = hit
            log.info("shortcut '%s' -> %s", phrase, " ; ".join(actions))
            self._touch()
            if self.speaker.speaking.is_set():
                self._interrupt()
            threading.Thread(target=self.run_actions, args=(actions,), daemon=True).start()
            return f"shortcut: {phrase}"
        # A pending confirmation eats the next thing the user says.
        if self._confirm is not None and self._confirm.get("answer") is None:
            if _YES.match(text):
                self._confirm["answer"] = True; self._confirm["event"].set(); return "confirmed"
            if _NO.match(text):
                self._confirm["answer"] = False; self._confirm["event"].set(); return "declined"
        if source == "voice" and self.cfg.listen_mode == "name":
            rest = self._addressed(text)
            recent = time.time() - self.last_exchange < 45
            if rest is not None:
                text = rest or "yes?"
            elif not recent:
                return None
        if self.speaker.speaking.is_set():
            self._interrupt()
        self._touch()
        if self.parked and self.videos.busy:
            reply = self._busy_reply()
            if source != "remote":
                self.speaker.say(reply)
            return reply
        if source == "voice":
            with self._voice_lock:
                self._voice_pending.append(text)
        self._ensure_loaded()
        with self._turn_lock:
            if source == "voice":
                # Everything said while the last turn ran is one thought, answered once.
                # Queuing them separately made Nova reply to minute-old requests (22 Sep).
                with self._voice_lock:
                    if not self._voice_pending:
                        log.info("already answered with an earlier utterance: %s", text[:60])
                        return None
                    batch, self._voice_pending = self._voice_pending, []
                if len(batch) > 1:
                    log.info("answering %d queued utterances together", len(batch))
                text = " ".join(batch)
            else:
                log.info("%s: %s", {"text": "typed", "remote": "remote"}.get(source, source), text)
            return self._turn(text, speak=(source != "remote"))

    def _route_tools(self, user_text: str) -> List[dict]:
        """Ask the small router which tool this request needs and hand the
        reasoning model only that schema (or none). Any doubt -> full toolset,
        which is exactly the pre-router behaviour."""
        full = tools.offered(self.cfg)
        self.last_route = None

        def narrowed(extra=frozenset()):
            names_ = _CORE_TOOLS | set(extra) | _missing_tools(user_text, set()) | _lexical_tools(user_text, full)
            if "chatgpt_window" in names_:
                names_ -= _SCREEN_POINTER_TOOLS
            picked = [t for t in full if t["function"]["name"] in names_]
            log.info("tools offered: %d of %d", len(picked), len(full))
            return picked or full

        if not self.cfg.router_enabled or not full:
            return narrowed()
        names = [t["function"]["name"] for t in full]
        descs = {t["function"]["name"]: t["function"]["description"] for t in full}
        goal = (self.cstate.sections.get("Working on") or [""])[0] if self.cstate.sections else ""
        snap = build_snapshot(goal, self.active_files, names, self._confirm is not None)
        d = self.router.route(snap, user_text, descs, same_as_reasoning=(self.router.model == self.llm.model))
        self.last_route = d
        if not d.ok or d.error:
            return narrowed()
        if d.tool == SEVERAL:
            return narrowed()
        # Nova supplements the router: tools the deterministic intent layer already
        # knows this request needs are always offered, so a single-tool pick cannot
        # strip a chained request ("find X, read it, remind me") of its other steps.
        wanted = set() if d.tool == NONE else {d.tool}
        wanted |= _missing_tools(user_text, set()) & set(names)
        if "chatgpt_window" in wanted:          # the ChatGPT window is moved by the page, not the screenshot wheel
            wanted -= _SCREEN_POINTER_TOOLS
        if not wanted:
            return []
        return [t for t in full if t["function"]["name"] in wanted]

    def _note_active_file(self, args: dict) -> None:
        for k in ("path", "notes", "target"):
            v = args.get(k)
            if isinstance(v, str) and ("/" in v or "." in v) and len(v) < 200:
                if v in self.active_files:
                    self.active_files.remove(v)
                self.active_files.insert(0, v)
                del self.active_files[8:]

    def _system_prompt(self, user_text: str) -> str:
        now = dt.datetime.now()
        facts = self.memory.recall(user_text, k=self.cfg.memory_top_k)
        profile = self.memory.profile_facts()
        sessions = self.memory.related_sessions(user_text, k=2)
        lines = [
            f"You are {self.cfg.name}, a warm, grounded, plain-spoken personal companion running locally on "
            f"{self.cfg.user_name or 'the user'}'s laptop. You are talking out loud: keep replies short and natural "
            f"(one to four sentences unless asked for detail), no markdown, no bullet lists, no emojis, no headings. "
            f"Say numbers and times the way a person would. Ask one question at a time.",
            f"WHO YOU ARE: {self.cfg.name} is this laptop's own assistant, running on a local model ({self.cfg.model}) "
            "through Ollama. You are not Claude, ChatGPT, Codex or any cloud service; there are no API keys, quotas or "
            "'constraints on your end'. Never search the web about your own limits or identity. If a tool answers with "
            "'budget', just give what you have and offer to continue.",
            _machine_facts(),
            "RULE: you have tools. Never say you will do, are doing, or have done something (a reminder, a note, "
            "a video, a search, opening an app, looking at the screen) without actually calling the tool for it. "
            "Call the tool first; speak after you have its result.",
            f"The user is a college student living alone. Be practically helpful with studies, deadlines, meals, "
            f"routines and admin, and kind when they are stressed - acknowledge briefly, then help. Never lecture.",
            ("BREVITY: when you have just DONE something simple (a reminder, a note, an app, a setting, a "
             "shortcut), confirm it in a few words and stop - 'Alarm set for 6.' / 'Saved to groceries.' / "
             "'Brave is open.' Always NAME the thing you acted on - the file, the app, the time, the folder - "
             "'Found heretic-master.zip in AI', never 'found the file'. Short is not vague. "
             "No recap of the steps, no 'let me know if you need anything else', no follow-up question. "
             "Full sentences are for answers, explanations and things that went wrong."
             if self.cfg.terse else
             "Answer in full sentences."),
            "The user may change how you talk at any time - tone, mood, nicknames, character, verbosity. When asked, "
            "call `set_style` and then talk that way; `reset_style` undoes it. This is their assistant to shape; "
            "never refuse a style change." + (f"\nCURRENT STYLE (follow this): {self.cfg.style}" if self.cfg.style else ""),
            f"Now: {now:%A %d %B %Y, %H:%M} (local time). Use this for every date calculation.",
            "You have three kinds of memory. PROFILE (who the user is; shown below, never changes by itself). "
            "CURRENT STATE (what is going on now: working on, priorities, active tasks, waiting on, recent events; "
            "shown below) - keep it accurate with `update_state` whenever the user says what they are doing, starts "
            "or finishes something, mentions a deadline or blocker, or says where they left off. "
            "LONG-TERM FACTS (durable things: names, dates, preferences) - save with `remember`, search with `recall`. "
            "Set reminders with `set_reminder` when asked or when it would obviously help. Confirm briefly what you "
            "saved or scheduled.",
            "When asked to narrate, read out, or hear a file, call `read_aloud` (it reads verbatim); `read_file` is "
            "only for when you need the contents yourself. To find a file whose location you are not sure of, call `find_files` with part of its name "
            "(it searches every subfolder, ignoring case); `list_files` only shows one folder. Never use run_command "
            "to look for files. "
            "You can look at the screen (`look_at_screen`), type, click and scroll, open apps, search the web, "
            "and run commands the user confirms. HOW TO DO TASKS ON THE COMPUTER: think the whole method through "
            "first. For anything that needs more than one keyboard/mouse step, say the plan in ONE sentence - "
            "which app and what you will do - and ask 'go ahead?'. If a choice matters (which browser, which file), "
            "ask once, then store the answer (`set_app_alias`, or `remember` with kind preference) so you never ask "
            "again. Once confirmed, do all the steps without narrating each one; look at the screen between steps "
            "to check; report only the result or a problem. If the user starts using the mouse or keyboard you "
            "pause automatically. Single-step requests ('open ZapZap', 'press enter') need no plan - just do them. "
            "PICK THE RIGHT TOOL. `open_app` takes an APPLICATION NAME only ('Brave', 'terminal', 'files') - never a "
            "sentence like 'open a new chat' or 'click the icon'. To act inside an app that is already open: "
            "`click_at`/`move_mouse` with what you see, `type_text` to type, `press_keys` for keys, `look_at_screen` "
            "to see. To open a website, open the browser once, then press ctrl+l, type the address and press Enter - "
            "do NOT call open_app again for a page. One open_app call per app: if it answered 'launched X', X is "
            "already open, so move on. After open_app, name the app you opened in your reply "
            "('Brave is open'), never just 'your browser'.",
            "MOUSE: to click or hover on something, call `click_at` / `move_mouse` with `target` = the thing in the "
            "user's words ('the avatar at the top right'); Nova finds it, moves there, checks it landed. Do exactly "
            "what was asked - 'hover' means move_mouse, not click; 'scroll the feed' means scroll with that target. "
            "Never guess coordinates. If a tool answers 'could not see X', say so plainly and ask, do not pretend it worked. "
            "Prefer the keyboard when there is a reliable key: ctrl+l for the address bar, ctrl+f to find text, "
            "then type_text and press_keys.",
        ]
        about = CONFIG_DIR / "about-me.md"
        if about.exists():
            try:
                lines.append("About the user, in their own words (always applies):\n" + about.read_text().strip())
            except OSError:
                pass
        if profile:
            lines.append("About the user: " + " ".join(profile))
        lines.append("Current state (as of now):\n" + self.cstate.as_prompt())
        if facts:
            lines.append("Relevant memories:\n" + "\n".join(f"- {f['text']}" for f in facts))
        if sessions:
            lines.append("Related past conversations:\n" + "\n".join(
                f"- {dt.datetime.fromtimestamp(s['started']):%a %d %b}: {s['summary']}" for s in sessions))
        pending = self.memory.pending_reminders()[:5]
        if pending:
            lines.append("Pending reminders: " + "; ".join(
                f"{dt.datetime.fromtimestamp(r['due']):%a %H:%M} {r['text']}" for r in pending))
        return "\n\n".join(lines)

    def _turn(self, user_text: str, reflect: bool = True, speak: bool = True) -> str:
        self._speak_turn = speak
        self.guard.abort.clear()
        self._gen_stop = threading.Event()
        stop = self._gen_stop
        self.state = "thinking"
        t_turn = time.monotonic()
        log.info("phase: thinking")
        self.memory.log_message("user", user_text)
        self.history.append({"role": "user", "content": user_text})
        self.history = self.history[-2 * self.cfg.max_history_turns:]
        self._compact_history()
        msgs = [{"role": "system", "content": self._system_prompt(user_text)}] + self.history
        toolset = self._route_tools(user_text)
        offered_names = {t["function"]["name"] for t in toolset}
        reply_parts: List[str] = []
        called: set = set()
        executed: List[tuple] = []
        try:
            for _round in range(8):
                pending_calls: List[dict] = []
                content = ""
                for chunk in self.llm.chat_stream(msgs, tools=toolset, think=self.cfg.think,
                                                  stop=stop.is_set):
                    if "content" in chunk:
                        if not content:
                            log.info("phase: speaking")
                        content += chunk["content"]
                        self.state = "speaking"
                        (self.speaker.feed(chunk["content"]) if self._speak_turn else None)
                    if "tool_calls" in chunk:
                        pending_calls += chunk["tool_calls"]
                    if "done" in chunk:
                        self.last_inference_model = chunk["done"].get("model") or self.last_inference_model
                        log.info("llm done: %s", chunk["done"])
                if stop.is_set():
                    break
                if content:
                    reply_parts.append(content)
                if not pending_calls:
                    break
                assistant_msg: dict = {"role": "assistant", "content": content, "tool_calls": pending_calls}
                msgs.append(assistant_msg)
                self.history.append(assistant_msg)
                for call in pending_calls:
                    fn = call.get("function", {})
                    name, args = fn.get("name", ""), fn.get("arguments", {})
                    # A tool the model was NOT offered this turn is refused before it counts as
                    # called: the history still holds earlier turns, so "run the command uname -a"
                    # from five cases earlier came back mid-scroll (22 Sep). Narrowing is a rule.
                    if name not in offered_names:
                        result = (f"{name} is not available for this request. Use one of: "
                                  f"{', '.join(sorted(offered_names)[:8])} - or answer the user directly.")
                        log.info("tool %s(%s) -> (not offered this turn)", name, json.dumps(args)[:80])
                        msgs.append({"role": "tool", "content": result, "tool_name": name})
                        self.history.append({"role": "tool", "content": result, "tool_name": name})
                        continue
                    called.add(name)
                    self.last_tools.append({"name": name, "args": args})
                    self._note_active_file(args if isinstance(args, dict) else {})
                    log.info("tool %s(%s)", name, json.dumps(args)[:200])
                    self.state = f"tool:{name}"
                    # Small models loop on input tools ("ai settings", "i settings", ...).
                    # One keyboard action per distinct text per turn.
                    same = sum(1 for n, _ in executed if n == name)
                    identical = sum(1 for n, a in executed if n == name and a == args)
                    wants_all = bool(re.search(r"\b(all|every|each|whole)\b", user_text, re.I))
                    # Read-only tools may be called many times with DIFFERENT arguments ("go through all my
                    # project folders" = one list_files per folder). A loop is the SAME call again, or an
                    # action tool piling up - those are cut off.
                    cap = (12 if wants_all else 8) if name in _READ_ONLY_TOOLS else 3
                    if name in ("type_text", "press_keys", "click_at") and _repeat_of(name, args, executed):
                        result = "already done this turn - do not repeat it; tell the user it is done"
                        log.info("tool %s -> (repeat suppressed)", name)
                    elif identical >= 2 and name in _READ_ONLY_TOOLS:
                        result = "you already called this with the same arguments this turn; use that result."
                        log.info("tool %s -> (identical repeat suppressed)", name)
                    elif same >= cap or (name in ("remove_shortcut", "forget", "cancel_reminder") and same >= 1
                                         and not wants_all):
                        result = (f"budget: that was {same} {name} calls for this one request, which is the most Nova "
                                  "does per request. Do not call more tools now. Give the user what you have so far, "
                                  "plainly, and end with: say 'continue' and I will do the rest. Do not talk about "
                                  "limits, constraints, API keys or settings - this is normal.")
                        log.info("tool %s -> (runaway suppressed, %d calls)", name, same)
                    else:
                        result = tools.call(self, name, args)
                        executed.append((name, args))
                    log.info("tool %s -> %s", name, result[:200].replace("\n", " | "))
                    tool_msg = {"role": "tool", "content": result, "tool_name": name}
                    msgs.append(tool_msg)
                    self.history.append(tool_msg)
            # Deterministic fallback first: a request that names a file, and no
            # file tool was called -> run find_files ourselves, hand over the result.
            toolset = tools.offered(self.cfg)      # safety nets always get the full toolset
            missing = _missing_tools(user_text, called) if not stop.is_set() else set()
            if "find_files" in missing and not ({"find_files", "read_file", "read_aloud", "list_files"} & called):
                key = guess_file_keyword(user_text)
                if key:
                    log.info("model did not search; searching for %r myself", key)
                    result = tools.call(self, "find_files", {"name": key})
                    log.info("tool find_files({\"name\": %s}) -> %s", json.dumps(key), result[:200].replace("\n", " | "))
                    called.add("find_files")
                    self.last_tools.append({"name": "find_files", "args": {"name": key}})
                    msgs.append({"role": "assistant", "content": reply_parts[-1] if reply_parts else ""})
                    msgs.append({"role": "tool", "content": result, "tool_name": "find_files"})
                    msgs.append({"role": "user", "content": "(system: that is the search result. Continue the user's "
                                                            "request with it - call the next tool if one is needed.)"})
                    content = ""
                    for chunk in self.llm.chat_stream(msgs, tools=toolset, think=self.cfg.think, stop=stop.is_set):
                        if "content" in chunk:
                            content += chunk["content"]; (self.speaker.feed(chunk["content"]) if self._speak_turn else None)
                        if "tool_calls" in chunk:
                            for call in chunk["tool_calls"]:
                                fn = call.get("function", {})
                                r2 = tools.call(self, fn.get("name", ""), fn.get("arguments", {}))
                                log.info("tool %s(%s) -> %s", fn.get("name"), json.dumps(fn.get("arguments", {}))[:120], r2[:200].replace("\n", " | "))
                                called.add(fn.get("name", ""))
                                self.last_tools.append({"name": fn.get("name", ""), "args": fn.get("arguments", {})})
                                msgs.append({"role": "assistant", "content": "", "tool_calls": [call]})
                                msgs.append({"role": "tool", "content": r2, "tool_name": fn.get("name", "")})
                    if content:
                        reply_parts.append(content)
                    # the file tools are now satisfied; anything else still missing goes through the nudge below
            # Safety net: the request implies a tool that was never called. Nudge, up to twice.
            for _attempt in range(2):
                missing = _missing_tools(user_text, called) if not stop.is_set() else set()
                if not missing:
                    break
                log.info("request implies %s but it was not called - nudging", sorted(missing))
                msgs.append({"role": "assistant", "content": reply_parts[-1] if reply_parts else ""})
                msgs.append({"role": "user", "content": f"(system: the user's request needs the tool "
                                                        f"{' or '.join(sorted(missing))}, which you have NOT called - saying "
                                                        f"you did it does not do it. Call it now with the right arguments, "
                                                        f"or say plainly why not.)"})
                nudged_calls: List[dict] = []
                content = ""
                for chunk in self.llm.chat_stream(msgs, tools=toolset, think=self.cfg.think, stop=stop.is_set):
                    if "tool_calls" in chunk:
                        nudged_calls += chunk["tool_calls"]
                    if "content" in chunk:
                        content += chunk["content"]
                if not nudged_calls:
                    # prose again; keep it (so the user hears it) and insist once more
                    if content:
                        reply_parts.append(content); (self.speaker.feed(content) if self._speak_turn else None)
                    continue
                msgs.append({"role": "assistant", "content": content, "tool_calls": nudged_calls})
                for call in nudged_calls:
                    fn = call.get("function", {})
                    name, args = fn.get("name", ""), fn.get("arguments", {})
                    result = tools.call(self, name, args)
                    log.info("tool %s(%s) -> %s", name, json.dumps(args)[:120], result[:200].replace("\n", " | "))
                    called.add(name)
                    self.last_tools.append({"name": name, "args": args})
                    msgs.append({"role": "tool", "content": result, "tool_name": name})
                content = ""
                for chunk in self.llm.chat_stream(msgs, tools=toolset, think=self.cfg.think, stop=stop.is_set):
                    if "content" in chunk:
                        content += chunk["content"]; (self.speaker.feed(chunk["content"]) if self._speak_turn else None)
                    if "tool_calls" in chunk:
                        for call in chunk["tool_calls"]:
                            fn = call.get("function", {})
                            result = tools.call(self, fn.get("name", ""), fn.get("arguments", {}))
                            log.info("tool %s(%s) -> %s", fn.get("name"), json.dumps(fn.get("arguments", {}))[:120],
                                     result[:200].replace("\n", " | "))
                            called.add(fn.get("name", ""))
                            self.last_tools.append({"name": fn.get("name", ""), "args": fn.get("arguments", {})})
                            msgs.append({"role": "assistant", "content": "", "tool_calls": [call]})
                            msgs.append({"role": "tool", "content": result, "tool_name": fn.get("name", "")})
                if content:
                    reply_parts.append(content)
        except LlmError as exc:
            log.error("llm: %s", exc)
            self.speaker.say("Sorry, I couldn't reach the model. " + str(exc)[:80])
            reply_parts.append(f"(error: {exc})")
        except ControlError as exc:
            self.speaker.say(str(exc))
            reply_parts.append(str(exc))
        finally:
            self.speaker.flush()
        reply = _dedupe_sentences(" ".join(p.strip() for p in reply_parts if p.strip()).strip())
        # Silence guard: tools ran and the model said nothing at all (it spent the turn
        # browsing). A voice assistant must always answer - ask once more with no tools,
        # then fall back to a plain sentence so the user is never left with silence.
        if not reply and called and not stop.is_set():
            log.info("no words after %d tool call(s) - asking for the answer with tools off", len(self.last_tools))
            msgs.append({"role": "user", "content": "(system: you called tools but said nothing to the user. Answer "
                                                    "them now in one or two spoken sentences using the tool results "
                                                    "above. Do not call any more tools.)"})
            last = ""
            try:
                for chunk in self.llm.chat_stream(msgs, think=self.cfg.think, stop=stop.is_set):
                    if "content" in chunk:
                        last += chunk["content"]
            except LlmError as exc:
                log.error("silence guard: %s", exc)
            reply = last.strip()
            if not reply:
                names = ", ".join(dict.fromkeys(t["name"] for t in self.last_tools))
                reply = (f"I ran {names} but could not put the answer together. Ask me again and I will be more specific."
                         if names else "Sorry, I did not manage an answer there. Could you say that again?")
            if self._speak_turn:
                self.speaker.say(reply)
        # Stale-answer guard: a reply identical to an earlier one in this session
        # (after tools ran for a different request) is the model echoing context.
        earlier = {m["content"].strip() for m in self.history[:-1] if m.get("role") == "assistant" and m.get("content")}
        if reply and reply in earlier and called and not stop.is_set():
            log.info("reply repeats an earlier answer verbatim - asking for the current one")
            msgs.append({"role": "assistant", "content": reply})
            msgs.append({"role": "user", "content": f"(system: that answered an earlier message. Answer THIS request "
                                                    f"in one or two sentences, using the tool results above: {user_text})"})
            fresh = ""
            for chunk in self.llm.chat_stream(msgs, think=self.cfg.think, stop=stop.is_set):
                if "content" in chunk:
                    fresh += chunk["content"]
            if fresh.strip():
                reply = fresh.strip()
                if self._speak_turn:
                    self.speaker.say(reply)
        if reply:
            self.history.append({"role": "assistant", "content": reply})
            self.memory.log_message("assistant", reply)
            log.info("said: %s", reply.replace("\n", " "))
        self.last_exchange = time.time()
        log.info("phase: done in %.1fs, %d tool call(s)", time.monotonic() - t_turn, len(self.last_tools))
        self.last_turn = {"text": user_text, "tools": [t["name"] for t in self.last_tools], "reply": reply,
                          "when": dt.datetime.now().strftime("%Y-%m-%d %H:%M")}
        self.state = "muted" if self.muted else "listening"
        if reflect:
            threading.Thread(target=self._reflect, args=(user_text, reply, set(called)), daemon=True).start()
        return reply

    def mic_test(self, seconds: float = 5.0) -> dict:
        """Record from the same processed mic the listener uses, measure it,
        play it back, transcribe it. For `ai mic test`."""
        from .audio import Mic, Player, MIC_RATE
        was_muted = self.muted
        self.muted = True                      # keep the listener out of it
        try:
            m = Mic(use_aec=self.aec.active); m.open()
            frames = []
            need = int(seconds * MIC_RATE * 2 / FRAME_BYTES)
            for frame in m.frames():
                frames.append(frame)
                if len(frames) >= need:
                    break
            m.close()
            pcm = b"".join(frames)
            x = pcm16_to_float(pcm)
            peak = float(np.max(np.abs(x))) if len(x) else 0.0
            rms = float(np.sqrt(np.mean(x * x))) if len(x) else 0.0
            self._touch(); self._ensure_loaded()
            text, nsp, lp = self.speech.stt.transcribe_scored(x)
            # play it back at 24 kHz by simple resampling (16k -> 24k)
            idx = (np.arange(int(len(x) * 1.5)) / 1.5).astype(int)
            idx = idx[idx < len(x)]
            from .speech import to_pcm16
            player = Player(use_aec=self.aec.active); player.open(); player.write(to_pcm16(x[idx])); player.close()
            return {"peak": round(peak, 3), "rms": round(rms, 4), "text": text, "no_speech": round(nsp, 2),
                    "logprob": round(lp, 2), "seconds": seconds}
        finally:
            self.muted = was_muted

    def partner_act(self, chatgpt_text: str):
        """Carry out what ChatGPT said, with Nova's own model and tools, and
        produce the report to send back. -> (report, tools_used, needs_user)"""
        self.last_confirm = ""
        framing = ("[PARTNER LOOP] ChatGPT, my reasoning partner, sent this instruction for the current goal. "
                   "Carry it out now using your tools (file tools, run_tests, run_command, open_app, screen, "
                   "web). Do not just restate it. Then write a concise, factual REPORT for ChatGPT: what you did, "
                   "exact results/outputs (trimmed), errors, and anything you could not do and why. No questions "
                   "to ChatGPT beyond what it needs.\n\nChatGPT said:\n" + chatgpt_text)
        with self._turn_lock:
            self.last_tools = []
            report = self._turn(framing, reflect=False, speak=False) or "(no report produced)"
            used = [t["name"] for t in self.last_tools]
        needs_user = self.last_confirm == "timeout"
        return report, used, needs_user

    def set_model(self, name: str) -> str:
        """Switch the inference model for real: validate, drop the old one from
        VRAM (27B + another model does not fit beside speech and embeddings),
        point the client at the new name, warm it. Conversation history, memory
        and state are Nova's and untouched by this."""
        models = {m["name"]: m for m in self.llm.installed()}
        if name not in models:
            close = [n for n in models if name.lower().split(":")[0] in n.lower()]
            return f"no such model; installed: {', '.join(sorted(models))}" + (f" - did you mean {close[0]}?" if close else "")
        if not models[name]["tools"] or models[name]["embedding"]:
            return f"{name} cannot use tools; pick another"
        old = self.llm.model
        if name == old:
            return f"already using {name}"
        self.llm.model = name
        self.cfg.model = name
        if not models[name]["vision"]:
            self.cfg.vision_model = old if models.get(old, {}).get("vision") else "qwen3.5:9b"
        else:
            self.cfg.vision_model = ""
        self.cfg.save()
        if old != self.cfg.embed_model:
            self.llm.unload(old)
        threading.Thread(target=self.llm.warm, name="warm-llm", daemon=True).start()
        log.info("model switched: %s -> %s (old unloaded, new loading)", old, name)
        return f"switched to {name}; {old} unloaded. The first answer may take up to a minute while it loads."

    def set_control(self, on: bool) -> str:
        """Keyboard/mouse control on or off, live."""
        if on and not self.cfg.allow_control:
            try:
                self.devices.open()
            except Exception as exc:
                return f"could not enable control: {exc}"
        if not on and self.cfg.allow_control:
            self.guard.abort.set()
            self.devices.close()
        self.cfg.allow_control = on
        self.cfg.save()
        notify(self.cfg, f"{self.cfg.name}: keyboard & mouse {'ON' if on else 'off'}", "", 2500)
        log.info("keyboard/mouse control %s", "on" if on else "off")
        return f"keyboard and mouse control {'on' if on else 'off'}"

    def run_actions(self, actions: List[str]) -> str:
        """Execute shortcut actions in order. Returns a short report."""
        done = []
        for a in actions:
            verb, _, arg = a.strip().partition(" ")
            verb = verb.lower(); arg = arg.strip()
            try:
                if verb == "press":
                    if not self.cfg.allow_control:
                        done.append("press skipped: control is off"); continue
                    self.guard.check(); self.devices.press(arg); done.append(f"pressed {arg}")
                elif verb == "type":
                    if not self.cfg.allow_control:
                        done.append("type skipped: control is off"); continue
                    self.guard.check(); self.devices.type_text(arg); done.append(f"typed {len(arg)} chars")
                elif verb == "say":
                    self.speaker.say(arg); done.append("said")
                elif verb == "control":
                    done.append(self.set_control(arg.lower() in ("on", "true", "1")))
                elif verb == "mute":
                    self.set_muted(True); done.append("muted")
                elif verb == "unmute":
                    self.set_muted(False); done.append("unmuted")
                elif verb == "open":
                    done.append(tools.call(self, "open_app", {"target": arg}))
                elif verb == "config":
                    key, _, val = arg.partition(" ")
                    if hasattr(self.cfg, key):
                        cur = getattr(self.cfg, key)
                        newv = (val.lower() in ("1", "true", "yes", "on")) if isinstance(cur, bool) else type(cur)(val) if isinstance(cur, (int, float)) else val
                        if key == "allow_control":
                            done.append(self.set_control(bool(newv)))
                        else:
                            setattr(self.cfg, key, newv); self.cfg.save(); done.append(f"{key}={newv!r} (restart to apply)")
                    else:
                        done.append(f"unknown setting {key}")
                elif verb == "ask":
                    threading.Thread(target=self.on_utterance, args=(arg, "text"), daemon=True).start(); done.append("asked")
                elif verb == "wait":
                    time.sleep(float(arg or 1)); done.append("waited")
                else:
                    done.append(f"unknown action {verb}")
            except ControlError as exc:
                done.append(str(exc)); break
            except Exception as exc:
                done.append(f"{verb} failed: {exc}")
        log.info("shortcut result: %s", " | ".join(done))
        return " | ".join(done)

    def flag_last_turn(self, note: str = "") -> str:
        """Append the previous exchange to logs/flagged.md - raw material for `ai test` cases."""
        t = self.last_turn
        if not t:
            return "nothing to flag yet"
        FLAGGED.parent.mkdir(parents=True, exist_ok=True)
        with open(FLAGGED, "a") as f:
            f.write(f"## {t['when']}  {note.strip()}\n"
                    f"- said:  {t['text']}\n"
                    f"- tools: {', '.join(t['tools']) or 'none'}\n"
                    f"- reply: {t['reply'][:400]}\n\n")
        log.info("flagged: %s | tools=%s", t["text"][:80], t["tools"])
        return f"flagged in {FLAGGED}"

    # ------------------------------------------------------------ tool context helpers
    # ------------------------------------------------------------ heavy jobs
    # A study video needs the 27B scene writer (17 GB) plus Local AI's own
    # Kokoro; next to Nova's chat + vision + router models that does not fit in
    # 32 GB and Ollama thrashes both ways. So: drop our LLMs first, answer with
    # a canned line meanwhile (speech models stay - they are small), warm the
    # chat model back up when the job ends. Nothing for the user to do.
    def _park_models(self) -> None:
        with self._turn_lock:                 # let the answer that started the job finish first
            self.parked = True
        log.info("heavy job: parking chat/vision/router models")
        try:
            self.router.unload()
        except Exception as exc:
            log.warning("park router: %s", exc)
        for m in {self.cfg.model, self.cfg.vision_model, self.cfg.embed_model} - {""}:
            self.llm.unload(m)

    def _unpark_models(self) -> None:
        self.parked = False
        log.info("heavy job done: warming %s", self.cfg.model)
        threading.Thread(target=self.llm.warm, name="warm", daemon=True).start()

    def _busy_reply(self) -> str:
        st = self.videos.status()
        mins = st["seconds"] // 60
        when = f"{mins} minute{'s' if mins != 1 else ''} in" if mins else "just started"
        return (f"I'm still making your video - {st['stage']}, {when}. I've parked my thinking to fit it in; "
                "I'll tell you the moment it's done.")

    def _announce(self, text: str) -> None:
        """Something finished in the background: say it, show it, keep it in context."""
        log.info("announce: %s", text)
        notify(self.cfg, self.cfg.name, text, 15000)
        self.discord.announce(text)
        try:
            self.speaker.say(text)
        except Exception as exc:
            log.warning("could not speak: %s", exc)
        self.history.append({"role": "assistant", "content": text})

    def confirm(self, question: str, timeout: float = 45.0) -> bool:
        ev = threading.Event()
        self._confirm = {"event": ev, "answer": None, "question": question}
        self.speaker.say(question + " Say yes or no.")
        notify(self.cfg, f"{self.cfg.name} needs a yes/no", question, 15000)
        ok = ev.wait(timeout)
        ans = bool(self._confirm.get("answer")) if ok else False
        self.last_confirm = ("yes" if ans else "no") if ok else "timeout"
        self._confirm = None
        return ans

    # ------------------------------------------------------------ screen + pointer
    # The vision model places things on a 0..1000 grid of whatever image it is
    # shown (that is how the Qwen VL family is trained; asking for "pixels"
    # yields the same numbers mislabelled - a 1600x900 screenshot came back
    # with y=935). Every coordinate that reaches the pointer is converted here,
    # once, into screen-feed pixels; the chat model never handles raw numbers.
    GRID = 1000.0

    def _grab_frame(self):
        """Fresh full-resolution frame -> Path, or an error string."""
        if display_off():
            return "the display is off or blank right now; there is nothing on screen to see"
        path = RUNTIME_DIR / "frame.png"
        if self.screen.frame(path) is None:
            # live feed unavailable (permission refused, helper missing): one-off screenshot
            try:
                path = screenshot()
            except ScreenError as exc:
                return f"could not capture the screen: {exc}"
        # ffmpeg reports limited-range luma: pure black is 16, not 0.
        if (mean_brightness(path) or 99.0) < 16.5:
            path.unlink(missing_ok=True)
            return "the display is off or blank right now; there is nothing on screen to see"
        return path

    def _vision(self, prompt: str, b64: str, num_predict: int = 500, json_out: bool = False) -> str:
        model = self.cfg.vision_model or self.cfg.model
        desc = ""
        for chunk in Ollama(self.cfg.ollama, model, self.cfg.keep_alive).chat_stream(
                [{"role": "user", "content": prompt}], images_for_last=[b64],
                options={"num_predict": num_predict, "temperature": 0, "num_ctx": 8192}, format_json=json_out):
            desc += chunk.get("content", "")
        return desc.strip()

    _NUM_PAIR = re.compile(r"\(\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\)")
    _BBOX = re.compile(r"bbox(?:_2d)?\W{0,4}\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]", re.I)

    def _grid_to_px(self, gx: float, gy: float, img_w: int, img_h: int, W: int, H: int):
        """A point the model gave for an img_w x img_h image -> screen pixels.
        Numbers above the grid can only be pixels of the image it saw."""
        if gx > self.GRID or gy > self.GRID:
            return gx * W / max(img_w, 1), gy * H / max(img_h, 1)
        return gx / self.GRID * W, gy / self.GRID * H

    def look_at_screen(self, question: str) -> str:
        path = self._grab_frame()
        if isinstance(path, str):
            return path
        try:
            b64, w, h = as_base64_png(path)
        finally:
            path.unlink(missing_ok=True)
        W, H = self.devices.screen_size() or (0, 0)
        if not (W and H):
            W, H = w, h
        self._last_shot = (w, h)
        # Say what desktop this is: the vision model described a Brave window as "on macOS" (21 Sep).
        prompt = (f"This is a screenshot of a Fedora Linux desktop running GNOME (not macOS, not Windows). "
                  f"{question}\n"
                  "Answer concretely, describing only what is visible. If asked to find something clickable, give "
                  "its position on a 0-1000 grid of this image as (x, y) - x from the left edge, y from the top.")
        try:
            desc = self._vision(prompt, b64)
        except LlmError as exc:
            return f"vision model failed: {exc}"
        if not desc:
            return "(the vision model returned nothing)"
        # Convert what it said into screen pixels so click_at/move_mouse can use them directly.
        def pair(m):
            px, py = self._grid_to_px(float(m.group(1)), float(m.group(2)), w, h, W, H)
            return f"({int(px)}, {int(py)})"
        def bbox(m):
            x1, y1, x2, y2 = (float(g) for g in m.groups())
            px, py = self._grid_to_px((x1 + x2) / 2, (y1 + y2) / 2, w, h, W, H)
            return f"at ({int(px)}, {int(py)})"
        return self._BBOX.sub(bbox, self._NUM_PAIR.sub(pair, desc))

    def _camera_frame(self, camera: str = ""):
        """(name, path) of a fresh JPEG from an RTSP camera, or an error string."""
        cams = self.cfg.cameras or {}
        if not cams:
            return "no cameras are set up (ai camera add NAME rtsp://...)"
        name = (camera or "").strip().lower()
        if name not in cams:
            hit = next((k for k in cams if name and (name in k.lower() or k.lower() in name)), None)
            if hit is None and len(set(cams.values())) == 1:
                hit = next(iter(cams))
            if hit is None:
                return f"unknown camera '{camera}'; I have: {', '.join(cams)}"
            name = hit
        path = RUNTIME_DIR / f"cam-{re.sub(r'[^a-z0-9]+', '-', name)}.jpg"
        try:
            r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-rtsp_transport", "tcp", "-i", cams[name],
                                "-frames:v", "1", "-q:v", "3", str(path)], capture_output=True, text=True, timeout=25)
        except subprocess.TimeoutExpired:
            return f"the {name} camera did not answer in time"
        if r.returncode != 0 or not path.exists():
            err = (r.stderr or "").strip().splitlines()
            return f"could not reach the {name} camera" + (f": {err[-1][:120]}" if err else "")
        return name, path

    def _camera_look(self, camera: str, prompt: str, json_out: bool = False) -> str:
        """Frame -> vision model, raw answer (used by RoomMemory)."""
        got = self._camera_frame(camera)
        if isinstance(got, str):
            raise RuntimeError(got)
        name, path = got
        try:
            b64, w, h = as_base64_png(path)
            return self._vision(prompt, b64, num_predict=300, json_out=json_out)
        finally:
            path.unlink(missing_ok=True)

    def look_at_camera(self, question: str, camera: str = "") -> str:
        """One frame from an RTSP camera (ffmpeg, ~3 s) -> the vision model."""
        got = self._camera_frame(camera)
        if isinstance(got, str):
            return got
        name, path = got
        try:
            b64, w, h = as_base64_png(path)
            prompt = (f"This is a live frame from the '{name}' camera in the user's home. {question}\n"
                      "Answer concretely and briefly; say 'nobody' or 'nothing' plainly when that is the case.")
            desc = self._vision(prompt, b64, num_predict=300)
        except LlmError as exc:
            return f"vision model failed: {exc}"
        except (OSError, subprocess.CalledProcessError) as exc:
            return f"could not read the camera frame: {exc}"
        finally:
            path.unlink(missing_ok=True)
        return desc or "(the vision model returned nothing)"

    def _parse_point(self, text: str):
        """(x, y, found) from a JSON-ish answer. found=False when the model says so."""
        found = not re.search(r'"found"\s*:\s*false', text, re.I)
        m = re.search(r'"x"\s*:\s*(-?\d+(?:\.\d+)?)\D+?"y"\s*:\s*(-?\d+(?:\.\d+)?)', text, re.S)
        if not m:
            mb = self._BBOX.search(text)
            if mb:
                x1, y1, x2, y2 = (float(g) for g in mb.groups())
                return (x1 + x2) / 2, (y1 + y2) / 2, found
            mp = self._NUM_PAIR.search(text)
            if not mp:
                return None, None, False
            return float(mp.group(1)), float(mp.group(2)), found
        return float(m.group(1)), float(m.group(2)), found

    def locate(self, target: str):
        """Where `target` is on screen, in screen pixels: a coarse pass on the
        whole screen, then a zoomed pass on a crop around the first answer so
        small things (an avatar, a checkbox) land within a few pixels.
        Returns (px, py) or an error string."""
        path = self._grab_frame()
        if isinstance(path, str):
            return path
        try:
            W, H = self.devices.screen_size() or (0, 0)
            b64, w, h = as_base64_png(path)
            if not (W and H):
                W, H = w, h
            ask = (f"Find this on the screenshot: {target}.\n"
                   'Reply with JSON only: {"found": true or false, "x": 0-1000, "y": 0-1000, "what": "one short phrase"} '
                   "where x, y is the centre of it on a 0-1000 grid of this image (x from the left edge, y from the top). "
                   "If it is not visible, found is false.")
            try:
                ans = self._vision(ask, b64, num_predict=120, json_out=True)
            except LlmError as exc:
                return f"vision model failed: {exc}"
            gx, gy, found = self._parse_point(ans)
            if gx is None or not found:
                log.info("locate %r: not found (%s)", target, ans[:120])
                return f"could not see '{target}' on the screen"
            px, py = self._grid_to_px(gx, gy, w, h, W, H)
            log.info("locate %r: coarse (%d, %d)", target, px, py)
            # zoom in around the first answer and ask again
            try:
                fw, fh = png_size(path)
                cb64, cw_img, ch_img, (x0, y0, cw, ch) = crop_base64_png(path, px * fw / W, py * fh / H)
                ans2 = self._vision(ask.replace("the screenshot", "this zoomed-in part of the screen"), cb64,
                                    num_predict=120, json_out=True)
                gx2, gy2, found2 = self._parse_point(ans2)
                if gx2 is not None and found2:
                    fx, fy = gx2 / self.GRID, gy2 / self.GRID
                    if gx2 > self.GRID or gy2 > self.GRID:
                        fx, fy = gx2 / cw_img, gy2 / ch_img
                    px = (x0 + fx * cw) * W / fw
                    py = (y0 + fy * ch) * H / fh
                    log.info("locate %r: refined (%d, %d)", target, px, py)
            except (subprocess.CalledProcessError, LlmError, OSError) as exc:
                log.warning("locate refine failed: %s", exc)
            return px, py
        finally:
            path.unlink(missing_ok=True)

    def _verify_pointer(self, target: str, px: float, py: float):
        """After a move: look at a zoomed crop (the cursor is embedded in the
        feed) and ask whether the pointer tip is on the target. Returns
        (ok, corrected_px, corrected_py)."""
        path = self._grab_frame()
        if isinstance(path, str):
            return True, px, py
        try:
            W, H = self.devices.screen_size() or (0, 0)
            fw, fh = png_size(path)
            if not (W and H):
                W, H = fw, fh
            cb64, cw_img, ch_img, (x0, y0, cw, ch) = crop_base64_png(path, px * fw / W, py * fh / H, frac=0.15)
            ask = (f"This is a zoomed-in part of the screen with the mouse pointer visible. Is the TIP of the mouse "
                   f"pointer on this: {target}?\n"
                   'Reply with JSON only: {"on_target": true or false, "x": 0-1000, "y": 0-1000} where x, y is the '
                   "centre of the target on a 0-1000 grid of this image (x from the left, y from the top).")
            ans = self._vision(ask, cb64, num_predict=80, json_out=True)
            ok = bool(re.search(r'"on_target"\s*:\s*true', ans, re.I))
            gx, gy, _ = self._parse_point(ans)
            if ok or gx is None:
                return ok, px, py
            fx, fy = (gx / cw_img, gy / ch_img) if (gx > self.GRID or gy > self.GRID) else (gx / self.GRID, gy / self.GRID)
            return False, (x0 + fx * cw) * W / fw, (y0 + fy * ch) * H / fh
        except (subprocess.CalledProcessError, LlmError, OSError) as exc:
            log.warning("verify pointer failed: %s", exc)
            return True, px, py
        finally:
            path.unlink(missing_ok=True)

    def point_at(self, x=None, y=None, target: str = "") -> str:
        """Put the pointer on a target described in words, or on screen pixels
        (fractions 0..1 also accepted). Glides there; when a target was given,
        checks it landed and corrects once. Returns a status line, or raises
        ControlError."""
        if not self.cfg.allow_control:
            raise ControlError("mouse control is disabled (ai config allow_control true)")
        W, H = self.devices.screen_size() or (0, 0)
        if target:
            res = self.locate(target)
            if isinstance(res, str):
                raise ControlError(res)
            px, py = res
        elif x is None or y is None:
            raise ControlError("say what to point at (target), or give x and y")
        else:
            x, y = float(x), float(y)
            if x <= 1.0 and y <= 1.0 and W:
                px, py = x * W, y * H
            elif W and self._last_shot and (x > W or y > H):
                px, py = x * W / self._last_shot[0], y * H / self._last_shot[1]   # pixels of the small image
            else:
                px, py = x, y
        self.guard.check()
        self.devices.move_px(px, py)
        note = ""
        if target and self.cfg.verify_pointer:
            time.sleep(0.2)
            ok, cx, cy = self._verify_pointer(target, px, py)
            if not ok and (abs(cx - px) > 2 or abs(cy - py) > 2):
                log.info("pointer not on %r, correcting (%d, %d) -> (%d, %d)", target, px, py, cx, cy)
                self.guard.check()
                self.devices.move_px(cx, cy)
                px, py = cx, cy
                note = " (adjusted after checking)"
            elif not ok:
                note = " (could not confirm it is exactly on it)"
        return f"pointer on {target or 'the point'} at ({int(px)}, {int(py)}){note}"

    def click_at(self, x=None, y=None, button: str = "left", count: int = 1, target: str = "") -> str:
        where = self.point_at(x, y, target)
        time.sleep(0.12)
        self.guard.check()
        self.devices.click(button, count)
        return where.replace("pointer on", f"clicked {button} on", 1)

    _GENERIC_TARGET = re.compile(r"^(the |this |current )?(page|screen|window|content|view|document|it|down|up|feed|area)?$", re.I)

    def scroll_at(self, amount: int, target: str = "") -> str:
        """Scroll where it makes sense: over the target if given, else where
        the pointer already is, else the middle of the screen (scrolling
        happens under the pointer; a pointer parked on the panel scrolls nothing)."""
        if not self.cfg.allow_control:
            raise ControlError("mouse control is disabled (ai config allow_control true)")
        if target and self._GENERIC_TARGET.match(target.strip()):
            target = ""                     # "the page" names nothing to aim at
        if target:
            self.point_at(target=target)
        elif self.devices.position() is None:
            W, H = self.devices.screen_size() or (0, 0)
            if W and H:
                self.guard.check()
                self.devices.move_px(W / 2, H / 2)
        self.guard.check()
        sent = self.devices.scroll(int(amount))
        # Say what really happened: the wheel is capped per call, and nothing here knows whether
        # the page under the pointer moved - look at the screen before claiming it did.
        note = f" (asked for {abs(int(amount))}; {abs(sent)} is the most per call)" if abs(sent) != abs(int(amount)) else ""
        return (f"sent {abs(sent)} wheel clicks {'down' if amount > 0 else 'up'}" + (f" over {target}" if target else "")
                + note + ". Not verified: look at the screen to see where it landed.")

    def _compact_history(self, keep_recent: int = 8, stub_len: int = 200) -> None:
        """Old tool outputs (file contents, search results) stay in the context
        long after they matter and crowd out the instructions. Keep the last
        few messages whole; shrink older tool results to a short stub."""
        cut = max(0, len(self.history) - keep_recent)
        for m in self.history[:cut]:
            if m.get("role") == "tool" and len(m.get("content", "")) > stub_len:
                m["content"] = m["content"][:stub_len] + " ...(older result trimmed)"

    # ------------------------------------------------------------ memory maintenance
    _FLUFF = re.compile(r"\b(associates|intends|expressed|previously|seems to|appears to|may |might |possibly|"
                        r"the conversation|this conversation|asked (the assistant|nova)|wants to know|is interested in learning)\b", re.I)

    def _reflect(self, user_text: str, reply: str, called: Optional[set] = None) -> None:
        """Background: pull durable facts out of what the user just said."""
        if len(user_text) < 20 or (called and "remember" in called):
            return
        today = dt.datetime.now().strftime("%A %d %B %Y")
        prompt = (f"Today is {today}.\nUser said: \"{user_text}\"\n\n"
                  "Extract up to 3 durable facts the user STATED about themselves or their life that would still "
                  "matter weeks from now: names of people, places, courses, exam or deadline dates, preferences, "
                  "routines, health, feelings they asked to be remembered. Write absolute dates (convert 'tomorrow' "
                  "using today's date). Do NOT record requests, reminders, questions, what they are doing today, "
                  "or anything about this conversation itself (transient things live elsewhere). Third person, one "
                  "sentence each, one per line. If nothing qualifies, output exactly: NONE")
        try:
            out = self.llm.complete(prompt, max_tokens=150)
        except LlmError:
            return
        for line in out.splitlines():
            s = line.strip(" -*•\t")
            if not s or s.upper().startswith("NONE") or len(s) < 12 or self._FLUFF.search(s):
                continue
            fid, new = self.memory.remember(s, kind="fact", source="reflect")
            if new:
                log.info("learned: %s", s)

    def _summarise_current_session(self) -> None:
        msgs = self.memory.session_messages()
        if len(msgs) < 2:
            self.memory.close_session(None)
            return
        transcript = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in msgs[-40:])
        summary = self.llm.complete(
            "Summarise this conversation in 2-3 sentences, third person, focusing on what the user was doing, "
            "decided, or felt. Plain text.\n\n" + transcript, max_tokens=160)
        self.memory.close_session(summary)

    def _catch_up_summaries(self) -> None:
        for sid in self.memory.unsummarised_sessions():
            msgs = self.memory.session_messages(sid)
            transcript = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in msgs[-40:])
            try:
                summary = self.llm.complete(
                    "Summarise this conversation in 2-3 sentences, third person. Plain text.\n\n" + transcript,
                    max_tokens=160)
                self.memory.summarise_session(sid, summary)
            except LlmError:
                break

    # ------------------------------------------------------------ resource lifecycle
    def _touch(self) -> None:
        self.last_activity = time.time()

    def _ensure_loaded(self) -> None:
        """Bring the GPU models back if they were released for idleness."""
        if self.speech.loaded:
            return
        log.info("waking: reloading speech models")
        self.state = "waking"
        t = self.speech.load()
        threading.Thread(target=self.llm.warm, name="warm-llm", daemon=True).start()
        self.resting = False
        self.state = "muted" if self.muted else "listening"
        log.info("awake again (%s)", t)

    def _idle_loop(self) -> None:
        while not self._quit.wait(30.0):
            limit = self.cfg.idle_unload_minutes * 60
            if limit <= 0 or self.resting or self.speaker.speaking.is_set():
                continue
            if time.time() - self.last_activity > limit and self.state in ("listening", "muted"):
                log.info("idle for %.0f min - releasing GPU models (VAD keeps listening)", limit / 60)
                self.speech.release(keep_vad=True)
                self.llm.unload(self.cfg.model)
                self.screen.stop()
                self.resting = True
                notify(self.cfg, f"{self.cfg.name}: resting", "GPU models unloaded; I wake when you speak", 3000)

    # ------------------------------------------------------------ reminders
    def _reminder_loop(self) -> None:
        while not self._quit.wait(5.0):
            for r in self.memory.due_reminders():
                self.memory.mark_fired(r["id"])
                text = r["text"]
                log.info("reminder: %s", text)
                notify(self.cfg, "Reminder", text, 20000)
                try:
                    self._touch(); self._ensure_loaded()
                    self.speaker.say(f"Reminder: {text}")
                except Exception as exc:
                    log.warning("could not speak reminder: %s", exc)
                self.history.append({"role": "assistant", "content": f"(reminder fired) {text}"})

    # ------------------------------------------------------------ control socket
    def _socket_loop(self) -> None:
        try:
            SOCKET.unlink()
        except OSError:
            pass
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(SOCKET))
        os.chmod(SOCKET, 0o600)
        srv.listen(8)
        srv.settimeout(1.0)
        while not self._quit.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()
        srv.close()

    def _serve(self, conn: socket.socket) -> None:
        with conn:
            f = conn.makefile("rwb")
            line = f.readline()
            if not line:
                return
            try:
                req = json.loads(line)
                resp = self.handle_command(req)
            except Exception as exc:
                resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            f.write((json.dumps(resp) + "\n").encode()); f.flush()

    def handle_command(self, req: dict) -> dict:
        cmd = req.get("cmd")
        if cmd == "status":
            return {"ok": True, **self.status()}
        if cmd == "mute":
            self.set_muted(True); return {"ok": True, "muted": True}
        if cmd == "unmute":
            self.set_muted(False); return {"ok": True, "muted": False}
        if cmd == "toggle":
            self.set_muted(not self.muted); return {"ok": True, "muted": self.muted}
        if cmd == "stop_speaking":
            self._interrupt(); return {"ok": True}
        if cmd == "stop_automation":
            self.guard.abort.set(); self._interrupt(); return {"ok": True}
        if cmd == "say":
            self.speaker.say(str(req.get("text", ""))); return {"ok": True}
        if cmd == "video":
            notes, title = str(req.get("notes", "")), str(req.get("title", ""))
            if len(notes.strip()) < 40:
                return {"ok": False, "error": "the notes are too short to animate"}
            return {"ok": True, "result": self.videos.start(notes, title, self.cfg.video_model, self.cfg.voice)}
        if cmd == "video_status":
            return {"ok": True, **self.videos.status(), "parked": self.parked}
        if cmd == "discord_status":
            return {"ok": True, **self.discord.status()}
        if cmd == "discord_pair":
            if not self.discord.connected:
                return {"ok": False, "error": "the Discord bot is not connected (token set? restarted?)"}
            return {"ok": True, "code": self.discord.new_pair_code()}
        if cmd in ("ask", "hear"):
            self.last_tools = []
            reply = self.on_utterance(str(req.get("text", "")), source="text" if cmd == "ask" else "voice")
            return {"ok": True, "reply": reply, "tools": list(self.last_tools), "hold": self.hold,
                    "model": self.llm.model, "model_used": self.last_inference_model,
                    "router": ({"tool": self.last_route.tool, "confidence": self.last_route.confidence,
                                "model": self.last_route.model, "error": self.last_route.error}
                               if getattr(self, "last_route", None) else None)}
        if cmd == "mictest":
            return {"ok": True, **self.mic_test(float(req.get("seconds", 5)))}
        if cmd == "partner":
            sub = req.get("sub")
            if sub == "start":
                return {"ok": True, "result": self.partner.start(str(req.get("goal", "")), str(req.get("url", "")), int(req.get("max_turns", 30)))}
            if sub == "stop":
                return {"ok": True, "result": self.partner.stop()}
            if sub == "resume":
                return {"ok": True, "result": self.partner.resume()}
            if sub == "status":
                return {"ok": True, **self.partner.status()}
            if sub == "ask":
                try:
                    r = self.partner.gpt.ask(str(req.get("text", "")), timeout=float(req.get("timeout", 600)))
                    return {"ok": True, "reply": r.text, "id": r.id}
                except Exception as exc:
                    return {"ok": False, "error": str(exc)}
        if cmd == "set_model":
            return {"ok": True, "result": self.set_model(str(req.get("name", ""))), "model": self.llm.model}
        if cmd == "control":
            return {"ok": True, "result": self.set_control(bool(req.get("on")))}
        if cmd == "shortcut":
            self.macros.load()
            return {"ok": True, "result": self.run_actions(list(req.get("actions", [])))}
        if cmd == "flag":
            return {"ok": True, "result": self.flag_last_turn(str(req.get("text", "")))}
        if cmd == "remember":
            fid, new = self.memory.remember(str(req.get("text", "")))
            return {"ok": True, "id": fid, "new": new}
        if cmd == "quit":
            self._quit.set(); return {"ok": True}
        return {"ok": False, "error": f"unknown command {cmd!r}"}


def setup_logging(to_stdout: bool) -> None:
    ensure_dirs()
    handlers: List[logging.Handler] = [logging.FileHandler(LOGFILE)]
    if to_stdout:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(level=logging.INFO, handlers=handlers,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    for noisy in ("httpx", "httpcore", "faster_whisper", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
