# Companion ("Nova")

A voice assistant that lives on this laptop, remembers you between
conversations, and can do things on the machine. Speech and the default
language models run on the laptop. Web search, reading web pages, the home
camera's controls and the optional ChatGPT and Discord links go online.
Nothing runs until you start it; everything is unloaded when you stop it.

Status: parked. It works, but small local models often pick the wrong tool.
I planned and tested it; AI wrote much of the code.

```
ai start          # ~20 s: loads speech models, mic goes live
   ... talk ...
ai stop           # unloads everything (VRAM back to ~400 MiB)
```

Hotkeys (installed under Settings → Keyboard → Custom Shortcuts):

| Key | What |
|---|---|
| **Super + M** | mute / unmute the microphone. GNOME's own mic icon in the top bar shows the state. |
| **Super + X** | stop talking and abort any keyboard/mouse automation |

Other ways in: `ai ask "text"` types to it (it still answers out loud);
`ai talk` runs it in the terminal with logs (Ctrl‑C stops it).

## What it does

**Listens** all the time it is unmuted (silero‑VAD → faster‑whisper on the
GPU, ~0.1 s per sentence). Talk normally; no wake word by default. Set
`ai config listen_mode name` if you want it to answer only when you say
"Nova …".

**Speaks** with Kokoro (GPU, ~40 ms per sentence), sentence by sentence
while the reply is still being generated. `ai voices` renders every voice
into `~/Music/companion-voices/`; pick one with `ai config voice af_bella`.

**Remembers.** Every session is stored. Facts you tell it (names, dates,
deadlines, preferences, how you feel about things) are extracted and saved
with embeddings; the relevant ones are put in front of the model on every
turn, and past sessions are summarised so it can say "last night you were
worried about the DBMS exam". Look at or edit the memory:

```
ai facts                 # everything it knows
ai recall "exam"         # what it would pull up for a topic
ai forget 12             # delete one
ai remember "I hate cilantro"
```

**Knows what you're doing.** A small `current-state.md` (working on,
priorities, active tasks, waiting on, recent events) is kept up to date by
Nova when you say things like "I'm working on X" or "I finished Y", and shown
to it every turn — separate from the permanent profile (`about-me.md`) and
from long-term facts. `ai state` shows it; edit the file freely.

**Rests when idle.** After 20 quiet minutes it unloads whisper, Kokoro and
the model (~3.8 GB → ~1 GB VRAM) and wakes in ~4 s when you next speak.

**Reminders** are spoken and shown as a notification when due:
"remind me tomorrow at 8 to submit the OS assignment". `ai reminders`
lists them; `ai remind "in 20 minutes" "check the rice"` sets one from the
shell.

**Sees the screen** (`look_at_screen`): a live screen feed (desktop-portal
ScreenCast → PipeWire), so there is no shutter flash and every look is the
current frame, cursor included. GNOME asks "Share your screen?" once and
remembers it; its orange sharing pill in the top bar shows while the feed is
open, and the feed closes itself after 10 idle minutes. "What does the last
WhatsApp message say", "is there a new post on Classroom".

**Uses the keyboard and mouse** (`type_text`, `press_keys`, `click_at`,
`scroll`, `open_app`) through virtual input devices. The rule you asked for
is built in: the moment *you* touch the mouse or keyboard, automation
freezes, waits for 5 s of quiet, and continues. Super+X or "stop" aborts.
This is **off** in the config right now (`allow_control false`) — see the
morning report for why; turn it on with `ai config allow_control true`.

**Searches the web** (DuckDuckGo) and reads pages. **Saves notes** to
`~/Documents/companion-notes/`. **Runs shell commands** only after reading
the command back and hearing you say "yes"; destructive commands are refused
outright (`sudo`, `rm -rf /`, disk tools, `curl | sh`, shutdown).

## Working with ChatGPT, versions, supervisor

See `~/AI/COMMANDS.txt` (sections "WORKING WITH CHATGPT" and "NOVA VERSIONS"). In short: `ai partner browser` once, then
`ai partner start "goal"`; ChatGPT advises, Nova's own tools act, the same confirmation gates apply; `ai partner stop`
or Super+X stops the loop at the next checkpoint, **Super+Escape / `ai estop`** kills everything at once via the
supervisor. New versions: `ai update begin` → edit `~/AI/companion-next` → `ai update apply` (tests gate it, live
handover with health check, `ai update rollback` to go back).

## Settings

`ai config` shows everything; `ai config key value` changes one (restart to
apply). The ones you will actually touch:

| key | default | |
|---|---|---|
| `model` | `qwen3.5:9b` | fast, has vision + tools. `qwen3.8:27b` is smarter and slower to load. |
| `voice` / `speed` | `af_heart` / `1.05` | |
| `listen_mode` | `always` | or `name` |
| `think` | `false` | reasoning mode, slower, better for hard questions |
| `allow_control` | `false` | keyboard/mouse tools |
| `allow_shell` | `true` | `run_command` (still confirmation‑gated) |
| `echo_cancel` | `true` | lets it hear you while it is speaking (barge‑in) |
| `freeze_seconds` | `5` | quiet time required after you touch the machine |
| `name` / `user_name` | `Nova` / `""` | |

Files: config `~/.config/companion/config.json`, memory
`~/.local/share/companion/memory.sqlite3`, log
`~/.local/share/companion/daemon.log`.

## How it is built

```
companion/
  daemon.py     the resident process: listener, turn loop, reminders, control socket
  speech.py     Kokoro + faster-whisper + silero-vad, one GPU process
  speaker.py    streaming sentence-by-sentence playback, interruptible
  audio.py      parec/paplay + PipeWire echo-cancel (no Python audio libs)
  llm.py        Ollama streaming chat with tools
  tools.py      the 20 tools and their safety rules
  memory.py     SQLite: facts + embeddings, sessions, messages, reminders
  control.py    uinput keyboard / mouse / pen, and the freeze Guard
  activity.py   "was that the human?" via GNOME's idle monitor
  screen.py     live screen feed (LiveScreen) with screenshot fallback, downscaling
  screencast_helper.py  the feed itself: portal ScreenCast + GStreamer, runs on the system python
  selftest.py   `ai test`: 30 real requests, asserts which tools were called
  shortcuts.py  GNOME custom keybindings via gsettings
  __main__.py   the CLI
```

Own venv (`.venv`, Python 3.12, torch 2.14+cu130 for the RTX 5090). The
launcher `companion-cli` sets `LD_LIBRARY_PATH` to the CUDA‑12 libs
faster‑whisper needs and `HF_HOME` to the shared cache in
`~/AI/local-ai/cache/huggingface`. Rebuild from scratch with
`uv venv --python 3.12 .venv && uv pip install -r requirements.txt`.

Resource footprint while running: ~2.5 GB VRAM for speech (Kokoro 0.5 +
whisper 1.5 + VAD), plus whatever Ollama model is selected (9B ≈ 7 GB,
27B ≈ 17 GB), plus 1 GB for the embedding model. `ai stop` releases all of it.

## How it was built
The idea, the requirements and the design decisions (what Nova should do, when it should stay quiet, how it uses the GPU) are mine; I built it with Claude Code as a pair programmer, which is why most commits list Claude as co-author. Every feature was tested live on my laptop before it was kept.
