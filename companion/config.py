"""Configuration: one JSON file, sensible defaults, no surprises."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import List

CONFIG_DIR = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "companion"
# COMPANION_CONFIG lets the self-test run on a throwaway copy of the settings.
CONFIG_FILE = Path(os.environ["COMPANION_CONFIG"]) if os.environ.get("COMPANION_CONFIG") else CONFIG_DIR / "config.json"
DATA_DIR = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "companion"
RUNTIME_DIR = Path(os.environ["COMPANION_RUNTIME"]) if os.environ.get("COMPANION_RUNTIME") else \
    Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")) / "companion"
SOCKET = RUNTIME_DIR / "control.sock"
PIDFILE = RUNTIME_DIR / "daemon.pid"
LOGFILE = DATA_DIR / "daemon.log"
# COMPANION_DB lets the self-test run against a scratch database.
DB = Path(os.environ["COMPANION_DB"]) if os.environ.get("COMPANION_DB") else DATA_DIR / "memory.sqlite3"


@dataclass
class Config:
    name: str = "Nova"                 # how the assistant refers to itself
    style: str = ""                    # tone/personality instructions the user has asked for (set by voice: "talk more casually")
    hold_reply: str = "Okay."          # what Nova says to "give me a second" (it then waits to be addressed by name)
    terse: bool = True                 # confirm finished actions in a few words; "Nova?" on its own gets a sound, not a speech
    barge_in: bool = True              # let the user interrupt Nova by talking over it
    barge_in_ms: int = 800             # how long you must be talking before Nova stops (then it checks it was words)
    user_name: str = ""                # filled in by the user, or learned
    model: str = "qwen3.5:9b"          # chat + tools + vision
    vision_model: str = ""             # empty = use `model` (it has vision)
    video_model: str = ""              # scene-writing model for study videos; empty = Local AI's default (27B, better code)
    embed_model: str = "qwen3-embedding:0.6b"
    # Tool router: a small model that only picks WHICH tool (or none) from a Nova-built snapshot.
    # Measured 12 Sep with the 27B resident and a 1.2k-token routing prompt:
    #   qwen3.5:9b  num_gpu 20 = 4.4 s/turn +4.6 GB | 30 = 0.9-1.4 s +6.0 GB | all = 0.24 s +7.9 GB (OOM risk)
    #   qwen3.5:4b  all layers, num_ctx 4096 = 0.23 s/turn +4.3 GB, same routing accuracy (9/10) as the 9B
    # so the 4B fully on the GPU is the default: fastest, least VRAM, and no CPU/GPU juggling.
    # A 10-minute idle unload avoids a ~4 s cold load on every voice turn.
    router_model: str = "qwen3.5:4b"
    router_enabled: bool = True
    router_keep_alive: str = "10m"
    router_num_gpu: int = 99           # all layers; lower it (e.g. 20) to push the router onto CPU RAM
    router_num_ctx: int = 4096         # the routing prompt is ~1.2k tokens; bounding this bounds VRAM
    router_min_confidence: float = 0.6 # below this the reasoning model gets the full toolset (today's behaviour)
    ollama: str = "http://127.0.0.1:11434"
    keep_alive: str = "30m"            # how long Ollama keeps the model loaded while running
    idle_unload_minutes: float = 20.0  # release whisper/kokoro (and the LLM) after this much silence; reload on demand
    think: bool = False                # reasoning mode (slower, better for hard questions)
    voice: str = "af_heart"
    speed: float = 1.05
    whisper_model: str = "large-v3-turbo"
    language: str = "en"
    listen_mode: str = "always"        # always | name  (name: must start with the assistant's name)
    start_muted: bool = False
    mic: str = "auto"                  # "auto" = system default microphone, or a PipeWire source name
    noise_suppression: bool = False    # WebRTC noise suppression - costs half a CPU core on this laptop (heat -> throttling -> audio pops)
    auto_gain: bool = False            # WebRTC automatic gain control - same cost; whisper copes without it
    vad_threshold: float = 0.55        # 0.3 = sensitive, 0.8 = only clear speech
    silence_ms: int = 900              # pause that ends a finished-sounding sentence
    max_pause_ms: int = 2000           # pause that ends an unfinished-sounding one
    min_speech_ms: int = 400
    echo_cancel: bool = False          # WebRTC echo canceller. OFF: on this laptop it made Nova's own voice break up (13 Sep 2026,
                                       # verified by A/B: off = clean). Off means half-duplex: Nova ignores the mic while it talks,
                                       # except 'stop' and clear interruptions. Turn on only to test.
    freeze_seconds: float = 5.0        # after user input, pause automation this long
    max_history_turns: int = 30        # turns kept in the live context
    memory_top_k: int = 8
    screen_feed_idle_s: float = 60.0   # close the live screen feed after this idle time - while open, GNOME streams the screen non-stop (heat)
    keep_awake: bool = True            # while Nova runs, stop GNOME blanking/locking the screen and suspending on idle
    notify: bool = True
    greet: bool = True                 # say a short line when started (proves audio works)
    allow_shell: bool = True           # run_command tool
    allow_control: bool = True         # keyboard/mouse tools
    discord_token: str = ""            # ai discord setup - Nova on your phone through a private Discord bot
    discord_owner_id: str = ""         # set by pairing (ai discord pair); the only user the bot listens to
    cameras: dict = field(default_factory=dict)   # name -> RTSP url (ai camera add NAME URL); holds the camera password, stays local
    ezviz_account: str = ""            # ai camera login - EZVIZ cloud account for pan/tilt, night vision, siren, motion events
    ezviz_password: str = ""           # stays in this file only
    ezviz_region: str = "apiieu.ezvizlife.com"   # auto-corrected on first login
    camera_serials: dict = field(default_factory=dict)   # name -> EZVIZ serial (filled by ai camera login)
    verify_pointer: bool = True        # after moving to a described target, look again and correct once
    web_search: bool = True
    chatgpt_email: str = ""          # the account Nova logs in to ChatGPT with (the password lives in the GNOME keyring: ai secret set chatgpt)
    chatgpt_port: int = 9222           # debugging port of Nova's own Brave (dedicated profile, see chatgpt.py)

    @classmethod
    def load(cls) -> "Config":
        cfg = cls()
        if CONFIG_FILE.exists():
            try:
                data = json.loads(CONFIG_FILE.read_text())
                for k, v in data.items():
                    if hasattr(cfg, k):
                        setattr(cfg, k, v)
            except (OSError, ValueError):
                pass
        return cfg

    def save(self) -> None:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        CONFIG_FILE.write_text(json.dumps(asdict(self), indent=2) + "\n")


BACKUP_FILE = CONFIG_DIR / "config.saved.json"


def ensure_dirs() -> None:
    for d in (CONFIG_DIR, DATA_DIR, RUNTIME_DIR):
        d.mkdir(parents=True, exist_ok=True)
