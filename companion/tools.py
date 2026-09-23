"""What the assistant can *do*. Each tool is a JSON schema the model sees
plus a handler that runs here. Handlers return short strings; the model
turns them into speech.

Safety model, in one place:
  - memory / reminders / notes / web: harmless, always available
  - screen look: read-only
  - keyboard & mouse: go through `Guard`, which freezes the moment the human
    touches anything, and `stop_automation` aborts outright
  - shell: OFF unless `allow_shell` is set, and even then every command is
    read back and must be confirmed by the user ("yes") before it runs;
    destructive patterns are refused outright
"""
from __future__ import annotations

import datetime as dt
import glob
import html
import difflib
import json
import logging
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import httpx

from .control import ControlError

log = logging.getLogger("companion.tools")

TOOLS: List[dict] = []
HANDLERS: Dict[str, Callable] = {}

# Set by `ai test`: side-effecting tools (launching apps, typing, clicking,
# rendering videos, shell) report what they WOULD do instead of doing it.
SELFTEST = bool(os.environ.get("COMPANION_SELFTEST"))


def tool(name: str, description: str, params: Optional[dict] = None, required: Optional[List[str]] = None,
         needs: Optional[str] = None):
    """needs: config flag that must be true for the tool to be offered."""
    def deco(fn):
        TOOLS.append({"type": "function", "function": {
            "name": name, "description": description,
            "parameters": {"type": "object", "properties": params or {}, "required": required or []}},
            "_needs": needs})
        HANDLERS[name] = fn
        return fn
    return deco


def offered(cfg) -> List[dict]:
    out = []
    for t in TOOLS:
        needs = t.get("_needs")
        if needs and not getattr(cfg, needs, False):
            continue
        out.append({k: v for k, v in t.items() if not k.startswith("_")})
    return out


def parse_when(when: str, now: Optional[dt.datetime] = None) -> dt.datetime:
    now = now or dt.datetime.now()
    s = when.strip()
    try:
        return dt.datetime.fromisoformat(s.replace("Z", ""))
    except ValueError:
        pass
    m = re.match(r"(?:in\s+)?(\d+(?:\.\d+)?)\s*(s|sec|seconds?|m|min|minutes?|h|hr|hours?|d|days?)\b", s, re.I)
    if m:
        n = float(m.group(1)); u = m.group(2)[0].lower()
        mult = {"s": 1, "m": 60, "h": 3600, "d": 86400}[u]
        return now + dt.timedelta(seconds=n * mult)
    m = re.match(r"(today|tomorrow)?\s*(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", s, re.I)
    if m and m.group(2):
        h = int(m.group(2)); mi = int(m.group(3) or 0); ap = (m.group(4) or "").lower()
        if ap == "pm" and h < 12:
            h += 12
        if ap == "am" and h == 12:
            h = 0
        d = now.replace(hour=h, minute=mi, second=0, microsecond=0)
        if (m.group(1) or "").lower() == "tomorrow" or d <= now:
            d += dt.timedelta(days=1)
        return d
    raise ValueError(f"cannot understand time: {when!r}")


# ---------------------------------------------------------------- memory
@tool("remember", "Save a durable fact about the user or their life for future conversations "
      "(names, dates, preferences, deadlines, routines, feelings they want you to keep in mind). "
      "Use whenever the user tells you something worth remembering.",
      {"fact": {"type": "string", "description": "one self-contained sentence, third person: 'User's DBMS exam is on 24 Sep'"},
       "kind": {"type": "string", "enum": ["fact", "profile", "preference", "deadline"]}}, ["fact"])
def _remember(ctx, fact: str, kind: str = "fact"):
    fid, new = ctx.memory.remember(fact, kind=kind, source="assistant")
    return f"saved (id {fid})" if new else f"already known (id {fid}, updated)"


@tool("recall", "Search long-term memory for facts about the user related to a query.",
      {"query": {"type": "string"}}, ["query"])
def _recall(ctx, query: str):
    hits = ctx.memory.recall(query, k=8)
    return "\n".join(f"[{h['id']}] {h['text']}" for h in hits) or "nothing relevant in memory"


@tool("forget", "Delete a remembered fact by id (use recall first to find the id).",
      {"fact_id": {"type": "integer"}}, ["fact_id"])
def _forget(ctx, fact_id: int):
    return "forgotten" if ctx.memory.forget(int(fact_id)) else "no such fact"


# ---------------------------------------------------------------- current state
@tool("update_state", "Update Nova's CURRENT STATE - what the user is working on right now, their priorities, "
      "active tasks, things they are waiting on, recent events. Call it when the user says what they are doing, "
      "starts or finishes something, mentions a deadline or a blocker, or asks you to note where they left off. "
      "This is for the present situation; use `remember` for permanent facts.",
      {"section": {"type": "string", "enum": ["Working on", "Priorities", "Active tasks", "Waiting on", "Recent events", "Notes to self"]},
       "action": {"type": "string", "enum": ["add", "remove", "replace"]},
       "text": {"type": "string", "description": "one short bullet (for replace: bullets separated by ' | ')"}},
      ["section", "action", "text"])
def _update_state(ctx, section: str, action: str, text: str):
    st = ctx.cstate
    try:
        if action == "add":
            return st.add(section, text)
        if action == "remove":
            return st.remove(section, text)
        if action == "replace":
            return st.replace(section, [t for t in text.split("|")])
    except ValueError as exc:
        return str(exc)
    return "action must be add, remove or replace"


# ---------------------------------------------------------------- reminders
@tool("set_reminder", "Schedule a spoken reminder. ALWAYS call this when the user asks to be reminded; never "
      "claim a reminder is set without calling it. For `when` prefer the user's own relative phrase: "
      "'in 20 minutes', 'tomorrow 8am', 'today 6pm', '7:30pm'. ISO 8601 local time is also accepted.",
      {"when": {"type": "string"}, "text": {"type": "string", "description": "what to say when it fires"}},
      ["when", "text"])
def _set_reminder(ctx, when: str, text: str):
    due = parse_when(when)
    if due < dt.datetime.now() - dt.timedelta(minutes=1):
        return f"that time ({due:%a %d %b %H:%M}) is in the past; ask the user for a new time"
    rid = ctx.memory.add_reminder(due.timestamp(), text)
    return f"reminder {rid} set for {due:%A %d %B at %H:%M}"


@tool("list_reminders", "List pending reminders.")
def _list_reminders(ctx):
    items = ctx.memory.pending_reminders()
    if not items:
        return "no pending reminders"
    return "\n".join(f"[{r['id']}] {dt.datetime.fromtimestamp(r['due']):%a %d %b %H:%M} - {r['text']}" for r in items)


@tool("cancel_reminder", "Cancel a pending reminder by id.", {"reminder_id": {"type": "integer"}}, ["reminder_id"])
def _cancel_reminder(ctx, reminder_id: int):
    return "cancelled" if ctx.memory.cancel_reminder(int(reminder_id)) else "no such pending reminder"


# ---------------------------------------------------------------- time
@tool("current_datetime", "Current local date and time.")
def _now(ctx):
    return dt.datetime.now().strftime("%A %d %B %Y, %H:%M:%S")


# ---------------------------------------------------------------- notes
NOTES_DIR = Path.home() / "Documents" / "companion-notes"


@tool("save_note", "Write a markdown note to the user's notes folder (study notes, summaries, lists).",
      {"title": {"type": "string"}, "content": {"type": "string", "description": "markdown"}}, ["title", "content"])
def _save_note(ctx, title: str, content: str):
    NOTES_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:60] or "note"
    p = NOTES_DIR / f"{dt.datetime.now():%Y-%m-%d}-{slug}.md"
    p.write_text(f"# {title}\n\n{content.strip()}\n")
    return f"saved to {p}"


@tool("read_clipboard", "Read the current clipboard text.")
def _clipboard(ctx):
    try:
        out = subprocess.run(["wl-paste", "--no-newline"], capture_output=True, text=True, timeout=5).stdout
    except Exception as exc:
        return f"clipboard unavailable: {exc}"
    if not out:
        return "(clipboard is empty)"
    if len(out) > 8000:     # say so, or the model reports a mid-sentence cut as "the last line" (seen 24 Sep)
        return (out[:8000] + f"\n[... clipboard continues: {len(out) - 8000} more characters not shown; "
                f"{len(out)} in total. Its real last line is: {out.rstrip().splitlines()[-1][:200]!r}]")
    return out


# ---------------------------------------------------------------- screen
@tool("look_at_screen", "Take a screenshot and answer a question about what is on screen (read messages, "
      "check a page, see whether the last action worked). Returns a description; any (x, y) it mentions are "
      "screen pixels you can pass to click_at / move_mouse. To click or hover on something, you do not need this "
      "first - give click_at / move_mouse a `target` instead.",
      {"question": {"type": "string"}}, ["question"])
def _look(ctx, question: str):
    return ctx.look_at_screen(question)


@tool("look_at_camera", "Look through one of the home cameras (a live frame) and answer a question about it: "
      "is anyone there, what is on the desk, is the light on, did I leave the door open. camera: its name "
      "(omit if there is only one).",
      {"question": {"type": "string"}, "camera": {"type": "string"}}, ["question"])
def _camera(ctx, question: str, camera: str = ""):
    if SELFTEST:
        return f"(self-test) would look at camera {camera or '(default)'}: {question}"
    return ctx.look_at_camera(question, camera or "")


@tool("camera_control", "Operate a home camera. action: 'move' (value left/right/up/down, steps 1-10); "
      "'point_at' (value: a thing or area from the room map, e.g. 'the main door', 'the desk' - works even if it is not "
      "in view now); 'scan' (sweep the whole room, remember what is where; value 'baseline' = this is how tidy it should be); "
      "'tidy_check' (compare the room with the baseline: is it messy, what is out of place); 'home' / 'set_home'; "
      "'night_vision' / 'sleep' / 'privacy' / 'audio' / 'auto_track' / 'motion_alerts' (value on/off); 'siren' ('stop' to stop); "
      "'events' (recent motion); 'status'. To just SEE the current view use look_at_camera.",
      {"action": {"type": "string", "enum": ["move", "point_at", "scan", "tidy_check", "home", "set_home", "night_vision",
                                             "sleep", "privacy", "audio", "auto_track", "motion_alerts", "siren", "events", "status"]},
       "value": {"type": "string"}, "steps": {"type": "integer"}, "camera": {"type": "string"}}, ["action"])
def _camera_control(ctx, action: str, value: str = "", steps: int = 1, camera: str = ""):
    if SELFTEST:
        return f"(self-test) would {action} {value} on camera {camera or '(default)'}"
    return ctx.room.control(action, camera or "", value or "", int(steps or 1))


_TARGET = {"type": "string", "description": "What to aim at, in words, as a person would say it: 'the Me avatar "
           "at the top right', 'the blue Post button', 'the search box'. Preferred over x, y."}


@tool("click_at", "Click something on screen. Give `target` (a description) and Nova finds it, glides the pointer "
      "there, checks it landed, then clicks. x, y (screen pixels from look_at_screen, or fractions 0..1) only if "
      "you already have exact numbers. Never invent coordinates.",
      {"target": _TARGET, "x": {"type": "number"}, "y": {"type": "number"},
       "button": {"type": "string", "enum": ["left", "right", "middle"]},
       "double": {"type": "boolean"}}, [], needs="allow_control")
def _click(ctx, target: str = "", x: float = None, y: float = None, button: str = "left", double: bool = False):
    if SELFTEST:
        return f"(self-test) would click {button} on {target or (x, y)}"
    return ctx.click_at(x, y, button, 2 if double else 1, target or "")


@tool("move_mouse", "Move the pointer without clicking - to hover over something (a menu, an avatar, a tooltip). "
      "Give `target` (a description) and Nova finds it, glides there and checks it landed. Or x, y (screen "
      "pixels / fractions 0..1), or dx, dy for a small relative nudge.",
      {"target": _TARGET, "x": {"type": "number"}, "y": {"type": "number"}, "dx": {"type": "number"}, "dy": {"type": "number"}},
      [], needs="allow_control")
def _move(ctx, target: str = "", x: float = None, y: float = None, dx: float = None, dy: float = None):
    if SELFTEST:
        return f"(self-test) would move mouse to {target or (x, y)} / by ({dx}, {dy})"
    if not target and (dx is not None or dy is not None):
        ctx.guard.check()
        ctx.devices.move_by(int(dx or 0), int(dy or 0)); return f"moved by ({dx or 0}, {dy or 0})"
    return ctx.point_at(x, y, target or "")


@tool("type_text", "Type text with the keyboard into the focused window.",
      {"text": {"type": "string"}}, ["text"], needs="allow_control")
def _type(ctx, text: str):
    if SELFTEST:
        return f"(self-test) would type {len(text)} characters"
    ctx.guard.check()
    ctx.devices.type_text(text)
    return f"typed {len(text)} characters"


@tool("press_keys", "Press a key or combination: 'enter', 'ctrl+t', 'alt+tab', 'super', 'ctrl+shift+v'.",
      {"keys": {"type": "string"}}, ["keys"], needs="allow_control")
def _press(ctx, keys: str):
    if SELFTEST:
        return f"(self-test) would press {keys}"
    ctx.guard.check()
    ctx.devices.press(keys)
    return f"pressed {keys}"


@tool("scroll", "Scroll the mouse wheel. amount: positive = down, negative = up, in wheel clicks (3 = a little, "
      "10 = a screenful). Scrolling happens under the pointer: give `target` (e.g. 'the LinkedIn feed', 'the chat "
      "list on the left') only when the user names a particular area; otherwise leave target out.",
      {"amount": {"type": "integer"}, "target": _TARGET}, ["amount"], needs="allow_control")
def _scroll(ctx, amount: int, target: str = ""):
    if SELFTEST:
        return f"(self-test) would scroll {amount}" + (f" over {target}" if target else "")
    return ctx.scroll_at(int(amount), target or "")


# ---------------------------------------------------------------- apps
def _desktop_files() -> List[Path]:
    dirs = ["/usr/share/applications", "/usr/local/share/applications",
            os.path.expanduser("~/.local/share/applications"),
            "/var/lib/flatpak/exports/share/applications",
            os.path.expanduser("~/.local/share/flatpak/exports/share/applications")]
    out: List[Path] = []
    for d in dirs:
        out += [Path(p) for p in glob.glob(f"{d}/*.desktop")]
    return out


APPS_FILE = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "companion" / "apps.json"
_GENERIC = {"browser": "web browser", "web browser": "web browser", "files": "file manager", "file manager": "file manager",
            "terminal": "terminal", "editor": "text editor", "text editor": "text editor", "settings": "settings",
            "mail": "email", "email": "email", "music": "music player", "video player": "video player", "player": "video player"}


def _app_aliases() -> dict:
    try:
        return json.loads(APPS_FILE.read_text()) if APPS_FILE.exists() else {}
    except (OSError, ValueError):
        return {}


def _desktop_entries() -> List[dict]:
    out = []
    for p in _desktop_files():
        try:
            txt = p.read_text(errors="ignore")
        except OSError:
            continue
        if "NoDisplay=true" in txt or "Type=Application" not in txt:
            continue
        head = txt.split("[Desktop Action", 1)[0]
        def field(k):
            m = re.search(rf"^{k}=(.*)$", head, re.M)
            return (m.group(1).strip() if m else "")
        out.append({"file": p, "stem": p.stem, "name": field("Name"), "generic": field("GenericName"),
                    "comment": field("Comment"), "keywords": field("Keywords").lower().split(";")})
    return out


def find_apps(target: str) -> List[tuple]:
    """Ranked [(score, entry)] for a spoken app name: exact name, keywords
    ('WhatsApp' -> ZapZap), generic category ('browser'), comment."""
    want = target.strip().lower()
    alias = _app_aliases().get(want)
    if alias:
        want = alias.lower()
    generic = _GENERIC.get(want)
    scored = []
    for e in _desktop_entries():
        n, st, g, c = e["name"].lower(), e["stem"].lower(), e["generic"].lower(), e["comment"].lower()
        score = 0.0
        # 'browser' must not match com.brave.Browser by its id suffix: generic words go by category
        if n == want or (not generic and (st == want or st.endswith("." + want))):
            score = 5
        elif want in e["keywords"] or any(want == k.strip() for k in e["keywords"]):
            score = 4
        elif generic and g == generic:
            score = 3
        elif want in n or want in st:
            score = 2.5
        elif any(want in k for k in e["keywords"]) or want in g:
            score = 2
        elif re.search(rf"\b{re.escape(want)}\b", c):
            score = 1.5
        if score and e["stem"] not in ("extlinks",):          # anaconda's fake browser
            scored.append((score, e))
    scored.sort(key=lambda t: (-t[0], t[1]["name"]))
    return scored


@tool("open_app", "Launch a desktop application by name or by what it is for ('whatsapp' opens the WhatsApp client "
      "installed here, 'browser' the web browser), or open a URL / file path. If several apps fit equally, this "
      "returns the candidates - ask the user which one, then call set_app_alias so you never ask again.",
      {"target": {"type": "string"}}, ["target"])
def _open(ctx, target: str):
    t = target.strip()
    if re.match(r"^(https?://|file://|/|~)", t):
        if SELFTEST:
            return f"(self-test) would open {t}"
        subprocess.Popen(["xdg-open", os.path.expanduser(t)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return f"opened {t}"
    ranked = find_apps(t)
    if not ranked:
        # The model uses open_app as a do-anything tool ("click the ChatGPT shortcut",
        # "open a new chat in the browser") and then loops on "not installed" (21 Sep).
        verbs = re.match(r"(?i)\s*(click|press|type|search|look|see|check|scroll|go to|navigate|find|start a|open a new)\b", t)
        if verbs or len(t.split()) > 3:
            return (f"{target!r} is not an application name, so there is nothing to launch. open_app only takes a name "
                    f"like 'Brave' or 'terminal'. To act inside an app that is already open use click_at, type_text, "
                    f"press_keys or look_at_screen instead - pick one of those now.")
        return f"no application matching {target!r} is installed"
    top = ranked[0][0]
    ties = [e for sc, e in ranked if sc == top]
    generic = _GENERIC.get(t.lower())
    if generic and t.lower() not in _app_aliases():
        # a category word ("browser"): every app of that category is a candidate
        ties = [e for sc, e in ranked if sc >= 3 and (e["generic"].lower() == generic or sc >= 4)]
    if len(ties) > 1 and top < 5:
        names = ", ".join(e["name"] for e in ties[:4])
        return (f"several apps fit {target!r}: {names}. Ask the user which one they want, then call "
                f"set_app_alias('{t.lower()}', '<chosen app name>') and open it.")
    e = ties[0]
    # Always hand back the name so the reply can say WHICH app opened - "your browser is
    # open" leaves the user guessing which one Nova picked.
    if SELFTEST:
        return f"(self-test) would launch {e['name']} ({e['stem']}) - tell the user you opened {e['name']} by name"
    subprocess.Popen(["gtk-launch", e["file"].name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return f"launched {e['name']} - tell the user you opened {e['name']} by name"


@tool("set_app_alias", "Remember which installed app a word means, so open_app never has to ask again: "
      "set_app_alias('browser', 'Brave'), set_app_alias('chat', 'ZapZap'). Use right after the user chooses.",
      {"word": {"type": "string"}, "app": {"type": "string", "description": "the app's name as installed"}}, ["word", "app"])
def _set_app_alias(ctx, word: str, app: str):
    ranked = find_apps(app)
    if not ranked:
        return f"no installed app called {app!r}"
    name = ranked[0][1]["name"]
    data = _app_aliases()
    data[word.strip().lower()] = name
    APPS_FILE.parent.mkdir(parents=True, exist_ok=True)
    APPS_FILE.write_text(json.dumps(data, indent=2) + "\n")
    return f"ok: '{word.strip().lower()}' now means {name}"


# ---------------------------------------------------------------- shell (confirmed, guarded)
# Refused no matter what the user says in the moment: these are the commands
# whose worst case is unrecoverable.
_REFUSED = re.compile(
    r"\brm\s+(-[a-z]*r[a-z]*f|-[a-z]*f[a-z]*r)\b.*\s(/|~|\$HOME|/home)\s*$|"
    r"\b(mkfs|dd\s+if=|shred|wipefs|fdisk|sfdisk|parted)\b|"
    r"\b(shutdown|reboot|poweroff|halt|systemctl\s+(poweroff|reboot|halt))\b|"
    r">\s*/dev/(sd|nvme|mmc)|\bchmod\s+-R\s+777\s+/|\b:\(\)\s*\{.*\};\s*:|"
    r"\bcurl\b.*\|\s*(ba)?sh\b|\bwget\b.*\|\s*(ba)?sh\b|\bsudo\b", re.I | re.S)


@tool("run_command", "Run a shell command on the user's machine. The user must confirm it first: "
      "this tool returns 'awaiting confirmation' and the command only runs after the user says yes. "
      "Use for file operations, listing folders, checking things. Never for anything destructive.",
      {"command": {"type": "string"}, "timeout_seconds": {"type": "integer"}}, ["command"], needs="allow_shell")
def _run(ctx, command: str, timeout_seconds: int = 60):
    cmd = command.strip()
    if not cmd:
        return "empty command"
    if _REFUSED.search(cmd):
        return "refused: that command is on the never-run list (destructive or privileged)"
    if SELFTEST:
        return f"(self-test) would ask to run: {cmd}"
    ok = ctx.confirm(f"Run this command? {cmd}")
    if not ok:
        return "the user did not confirm; command not run"
    log.info("run_command (confirmed): %s", cmd)
    try:
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True,
                           timeout=max(1, min(int(timeout_seconds), 600)), cwd=str(Path.home()))
    except subprocess.TimeoutExpired:
        return "timed out"
    out = (r.stdout + ("\n[stderr] " + r.stderr if r.stderr.strip() else "")).strip()
    return (out[:6000] + ("\n...(truncated)" if len(out) > 6000 else "")) or f"(no output, exit {r.returncode})"


# ---------------------------------------------------------------- web
def _strip_html(s: str) -> str:
    s = re.sub(r"(?is)<(script|style|noscript|svg|nav|footer|header)[^>]*>.*?</\1>", " ", s)
    s = re.sub(r"(?s)<[^>]+>", " ", s)
    s = html.unescape(s)
    return re.sub(r"\s+", " ", s).strip()


_UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) companion/0.1"}


@tool("web_search", "Search the web (DuckDuckGo) and return the top results with snippets.",
      {"query": {"type": "string"}}, ["query"], needs="web_search")
def _search(ctx, query: str):
    try:
        r = httpx.post("https://html.duckduckgo.com/html/", data={"q": query}, headers=_UA,
                       timeout=20, follow_redirects=True)
        r.raise_for_status()
    except Exception as exc:
        return f"search failed: {exc}"
    items = re.findall(r'<a rel="nofollow" class="result__a" href="([^"]+)"[^>]*>(.*?)</a>.*?'
                       r'<a class="result__snippet"[^>]*>(.*?)</a>', r.text, re.S)
    out = []
    for href, title, snip in items[:6]:
        m = re.search(r"uddg=([^&]+)", href)
        url = httpx.URL(f"http://x/?u={m.group(1)}").params["u"] if m else html.unescape(href)
        out.append(f"- {_strip_html(title)}\n  {url}\n  {_strip_html(snip)}")
    return "\n".join(out) or "no results"


@tool("fetch_page", "Fetch a web page and return its readable text (first ~6000 chars).",
      {"url": {"type": "string"}}, ["url"], needs="web_search")
def _fetch(ctx, url: str):
    try:
        r = httpx.get(url, headers=_UA, timeout=25, follow_redirects=True)
        r.raise_for_status()
    except Exception as exc:
        return f"fetch failed: {exc}"
    text = _strip_html(r.text) if "html" in r.headers.get("content-type", "") else r.text
    return text[:6000]


# ---------------------------------------------------------------- files (read-only, inside $HOME)
def _safe_path(p: str) -> Path:
    """Relative paths are relative to $HOME, never to the daemon's cwd."""
    raw = Path(os.path.expanduser(p.strip()))
    path = (raw if raw.is_absolute() else Path.home() / raw).resolve()
    home = Path.home().resolve()
    if home not in path.parents and path != home:
        raise ValueError("only files inside your home folder can be read")
    return path


@tool("read_file", "Read a text file from the user's home folder (notes, code, markdown, csv). "
      "Returns the first ~12000 characters.", {"path": {"type": "string"}}, ["path"])
def _read_file(ctx, path: str):
    try:
        p = _resolve_or_find(path)
    except (FileNotFoundError, ValueError) as exc:
        return str(exc)
    if not p.is_file():
        return f"{p} is a folder, not a file"
    if p.stat().st_size > 5_000_000:
        return "file is too large to read"
    try:
        return p.read_text(errors="replace")[:12000]
    except OSError as exc:
        return f"cannot read: {exc}"


@tool("read_aloud", "Read a text file OUT LOUD, verbatim, word for word, start to finish (markdown is "
      "cleaned so it is not read as symbols). Use this whenever the user asks to narrate, read out, or hear a "
      "file - NOT read_file, which only returns text for you to summarise. Say 'stop' to interrupt.",
      {"path": {"type": "string"}, "from_heading": {"type": "string", "description": "optional: start at this heading"}},
      ["path"])
def _read_aloud(ctx, path: str, from_heading: str = ""):
    try:
        p = _resolve_or_find(path)
    except (FileNotFoundError, ValueError) as exc:
        return str(exc)
    if not p.is_file():
        return f"{p} is a folder, not a file"
    text = p.read_text(errors="replace")
    if from_heading:
        i = text.lower().find(from_heading.lower())
        if i >= 0:
            text = text[i:]
    from .speaker import clean_for_speech
    spoken = clean_for_speech(text)
    if not spoken:
        return "the file is empty"
    words = len(spoken.split())
    ctx.speaker.say(spoken)
    return (f"reading {p.name} aloud has started in the background ({words} words, about {max(1, words // 150)} "
            "minutes); do not repeat or summarise its text. Continue with any remaining parts of the user's request.")


_SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".cache", ".local", ".config",
              ".steam", ".wine", ".wine-texmod", ".var", ".npm", ".nv", ".pki", ".mozilla", "site-packages",
              "Games", "steamapps", "compatdata", "pinokio", "GooglePhotosBackup",
              # Backup copies mirror the whole home folder: every hit would appear twice.
              "backup", "backups", ".backup", "backup-local", "nova-versions"}
_DOC_DIRS = ("Documents", "Desktop", "AI", "Downloads", "Pictures", "Videos", "Music", "College", "Projects")
_BINARY_EXT = {".dll", ".so", ".o", ".pyc", ".exe", ".bin", ".dat", ".pak", ".assets", ".resource", ".ress",
               ".class", ".jar", ".a", ".lib", ".pdb", ".dylib", ".wasm", ".safetensors", ".gguf", ".pth", ".ckpt"}


def _rank(p: Path) -> tuple:
    rel = p.relative_to(Path.home()) if Path.home() in p.parents else p
    parts = rel.parts
    doc = 0 if parts and parts[0] in _DOC_DIRS else 1
    binary = 1 if p.suffix.lower() in _BINARY_EXT else 0
    return (binary, doc, len(parts), str(rel).lower())


def _find(name: str, folder: Path, limit: int = 30) -> List[Path]:
    """Case-insensitive substring match on file/folder names, recursive,
    skipping hidden and tool directories. Never raises on odd entries."""
    want = name.lower().strip()
    hits: List[Path] = []
    stack = [folder]
    seen = 0
    while stack and len(hits) < limit and seen < 200_000:
        d = stack.pop()
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        for e in entries:
            seen += 1
            nm = e.name
            if nm.startswith(".") and nm.lower() != want:
                continue
            if want in nm.lower():
                hits.append(Path(e.path))
                if len(hits) >= limit:
                    break
            try:
                if e.is_dir(follow_symlinks=False) and nm not in _SKIP_DIRS:
                    stack.append(Path(e.path))
            except OSError:
                pass
    return hits


def _resolve_or_find(p: str) -> Path:
    """Exact path if it exists; otherwise search the home folder for the name."""
    path = _safe_path(p)
    if path.exists():
        return path
    # try case-insensitive walk of the given path segments (AI vs ai)
    cur = Path.home()
    for seg in Path(os.path.expanduser(p)).parts:
        if seg in ("/", str(Path.home())) or seg == "~":
            continue
        try:
            match = next((c for c in cur.iterdir() if c.name.lower() == seg.lower()), None)
        except OSError:
            match = None
        if match is None:
            cur = None
            break
        cur = match
    if cur is not None and cur.exists() and cur != Path.home():
        return cur
    hits = sorted(_find(Path(p).name, Path.home()), key=_rank)
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise FileNotFoundError(f"nothing named {Path(p).name!r} anywhere in your home folder")
    raise FileNotFoundError("several matches, ask which one: " + ", ".join(str(h.relative_to(Path.home())) for h in hits[:8]))


@tool("find_files", "Search the user's whole home folder (recursively, case-insensitive, any depth) for files or "
      "folders whose name contains the text. Use this FIRST whenever a file's location is not certain.",
      {"name": {"type": "string", "description": "part of the file or folder name, e.g. 'morning report' or '.md'"},
       "folder": {"type": "string", "description": "optional folder to search inside (default: home)"}}, ["name"])
def _find_files(ctx, name: str, folder: str = "~"):
    base = _safe_path(folder)
    if not base.is_dir():
        return f"no such folder: {base}"
    words = name.lower().replace("_", " ").replace("-", " ").split()
    hits = _find(words[0] if words else name, base, limit=400)
    if len(words) > 1:
        hits = [h for h in hits if all(w in h.name.lower().replace("_", " ").replace("-", " ") for w in words)]
    hits = sorted(hits, key=_rank)[:30]
    if not hits:
        return f"nothing containing {name!r} under {base}"
    return "\n".join(f"{'[dir] ' if h.is_dir() else ''}{h.relative_to(Path.home())}" for h in hits)


@tool("list_files", "List what is directly inside one folder of the user's home (default: Documents). "
      "For finding a file by name use find_files instead. Never use run_command for this.",
      {"folder": {"type": "string"}})
def _list_files(ctx, folder: str = "~/Documents"):
    p = _safe_path(folder)
    if not p.is_dir():
        # A dead-end string made the model guess another path and loop (11 misses, 16 loops
        # in the log to 22 Sep). Offer the near misses and the tool that actually searches.
        if p.parent.is_dir():
            names = [c.name for c in p.parent.iterdir() if c.is_dir() and not c.name.startswith(".")]
            want = p.name.lower()
            near = [n for n in names if n.lower().startswith(want[:3])]          # prefix wins
            near += [n for n in difflib.get_close_matches(p.name, names, n=4, cutoff=0.6) if n not in near]
            near = near[:5]
            if near:
                return (f"no folder {p.name!r} in {p.parent.relative_to(Path.home()) or '~'}. "
                        f"Did you mean: {', '.join(near)}? Use one of those, or call find_files to search by name.")
        return (f"no such folder: {p}. Do not guess another path - call find_files with part of the name "
                f"and use the path it returns.")
    items = []
    for i in p.iterdir():
        if i.name.startswith("."):
            continue
        try:
            items.append((i.lstat().st_mtime, i))
        except OSError:
            continue
    items.sort(reverse=True)
    return "\n".join(f"{'[dir] ' if i.is_dir() else ''}{i.name}" for _, i in items[:60]) or "(empty)"


# ---------------------------------------------------------------- study videos
@tool("make_study_video", "Turn study notes into a short narrated animation (Manim + your voice). Runs in the "
      "background for a few minutes; the companion announces when the file is ready in ~/Videos/study/. "
      "Pass the notes text directly, or a path to a notes file (if you only have a description like 'my physics "
      "notes', call find_files first and pass the path it returns).",
      {"notes": {"type": "string", "description": "the notes text, or a file path"},
       "title": {"type": "string"}}, ["notes"])
def _video(ctx, notes: str, title: str = ""):
    text = notes
    if len(notes) < 300 and ("/" in notes or notes.endswith((".md", ".txt"))):
        try:
            p = _resolve_or_find(notes)
            if p.is_file():
                text = p.read_text(errors="replace")
                title = title or p.stem.replace("-", " ").replace("_", " ")
        except (FileNotFoundError, ValueError) as exc:
            return str(exc)
    if len(text.strip()) < 40:
        return "the notes are too short to animate; give me a paragraph or a file"
    if SELFTEST:
        return f"(self-test) would start a video titled {title or 'study'!r} from {len(text)} characters of notes"
    return ctx.videos.start(text, title, ctx.cfg.video_model, ctx.cfg.voice)


# ---------------------------------------------------------------- personality
@tool("set_style", "Change how you talk, permanently until reset: tone, mood, formality, nicknames for the user, "
      "verbosity, accent of phrasing, a character to play. Call this whenever the user asks you to talk or behave "
      "differently ('be more casual', 'call me boss', 'be sarcastic', 'shorter answers', 'act like a pirate'). "
      "This is the user's assistant to configure - do it, don't refuse.",
      {"instructions": {"type": "string", "description": "the new style, as instructions to yourself, 1-3 sentences; "
                                                         "add to or replace the current style"}}, ["instructions"])
def _set_style(ctx, instructions: str):
    ctx.cfg.style = " ".join(instructions.split()).strip()[:600]
    ctx.cfg.save()
    return f"style updated: {ctx.cfg.style}"


@tool("reset_style", "Go back to the default tone and personality (undo set_style).")
def _reset_style(ctx):
    ctx.cfg.style = ""
    ctx.cfg.save()
    return "style reset to default"


@tool("set_model", "Switch the language model Nova thinks with, e.g. when the user asks for a smarter or faster "
      "model. Options are the installed Ollama models that support tools (list_models shows them). Bigger models "
      "answer better but take longer to load (up to a minute) and use more VRAM.",
      {"name": {"type": "string", "description": "exact model name, e.g. qwen3.8:27b"}}, ["name"])
def _set_model(ctx, name: str):
    return ctx.set_model(name)


@tool("list_models", "List the installed language models Nova could use, with size and whether they can see images.")
def _list_models(ctx):
    rows = [f"{m['name']} ({m['size_gb']} GB{', vision' if m['vision'] else ''}){' - current' if m['name'] == ctx.cfg.model else ''}"
            for m in ctx.llm.installed() if m["tools"] and not m["embedding"]]
    return "\n".join(rows) or "no tool-capable models installed"


# ---------------------------------------------------------------- shortcuts
@tool("add_shortcut", "Create a voice shortcut: when the user says PHRASE, run ACTIONS instantly without thinking. "
      "Use when the user says 'when I say X, do Y' or 'make a shortcut for ...'. Actions, one per item: "
      "'press super+s', 'type hello', 'say Done', 'control off', 'mute', 'open firefox', 'config voice af_bella', "
      "'ask <text for you>', 'wait 1'.",
      {"phrase": {"type": "string"}, "actions": {"type": "array", "items": {"type": "string"}}}, ["phrase", "actions"])
def _add_shortcut(ctx, phrase: str, actions: list):
    return ctx.macros.add(phrase, [str(a) for a in actions])


@tool("list_shortcuts", "List the user's voice shortcuts (phrase -> actions).")
def _list_shortcuts(ctx):
    return "\n".join(f"'{p}' -> {' ; '.join(a)}" for p, a in ctx.macros.listing()) or "no shortcuts"


@tool("remove_shortcut", "Delete a voice shortcut by its phrase.", {"phrase": {"type": "string"}}, ["phrase"])
def _remove_shortcut(ctx, phrase: str):
    return "removed" if ctx.macros.remove(phrase) else "no such shortcut"


@tool("set_control", "Turn keyboard and mouse control on or off right now (the user says 'hands off the keyboard' "
      "or 'you can use the keyboard again').", {"on": {"type": "boolean"}}, ["on"])
def _set_control(ctx, on: bool):
    return ctx.set_control(bool(on))


# ---------------------------------------------------------------- self
@tool("mute_microphone", "Stop listening until the user presses the unmute hotkey.")
def _mute(ctx):
    ctx.set_muted(True)
    return "microphone muted"


@tool("stop_automation", "Abort any keyboard/mouse automation in progress.")
def _stop_auto(ctx):
    ctx.guard.abort.set()
    return "automation stopped"


# Extra tool modules register themselves on import (same @tool decorator).
from . import tools_files, tools_partner, tools_update  # noqa: E402,F401


def _schema_of(name: str) -> dict:
    for t in TOOLS:
        if t["function"]["name"] == name:
            return t["function"].get("parameters", {}).get("properties", {}) or {}
    return {}


def coerce_args(name: str, args: dict) -> dict:
    """Bend what the model sent into what the tool declared.

    Small models get the shape almost right: keys=["Ctrl","t"] instead of "ctrl+t"
    (which crashed press_keys with an AttributeError on 22 Sep), "3" instead of 3,
    "true" instead of True. Fixing it here is one retry the user never waits through.
    """
    props = _schema_of(name)
    out = {}
    for k, v in (args or {}).items():
        want = (props.get(k) or {}).get("type")
        if want == "string" and isinstance(v, (list, tuple)):
            v = ("+" if k in ("keys", "combo", "shortcut") else " ").join(str(x) for x in v)
        elif want in ("integer", "number") and isinstance(v, str):
            m = re.search(r"-?\d+(\.\d+)?", v)
            if m:
                v = float(m.group()) if want == "number" else int(float(m.group()))
        elif want == "boolean" and isinstance(v, str):
            v = v.strip().lower() in ("true", "yes", "on", "1")
        elif want == "string" and isinstance(v, (int, float, bool)):
            v = str(v)
        out[k] = v
    return out


def call(ctx, name: str, args: Any) -> str:
    fn = HANDLERS.get(name)
    if fn is None:
        return f"unknown tool {name}"
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {}
    args = coerce_args(name, args or {})
    try:
        return str(fn(ctx, **args))
    except TypeError as exc:
        # Name the field and show the shape, so the retry is informed instead of random.
        props = _schema_of(name)
        shape = ", ".join(f"{k}: {(v or {}).get('type', 'string')}" for k, v in props.items()) or "no arguments"
        return (f"bad arguments for {name} ({exc}). It takes {shape}. Call it again with exactly those, "
                f"or use a different tool.")
    except ControlError as exc:
        # "stop" from the user ends the whole turn; anything else ("could not see X")
        # goes back to the model so it can say so or try differently
        if getattr(getattr(ctx, "guard", None), "abort", None) is not None and ctx.guard.abort.is_set():
            raise
        return f"{name}: {exc}"
    except Exception as exc:
        log.exception("tool %s failed", name)
        # A traceback teaches the model nothing; say what to do next instead.
        return (f"{name} could not run ({type(exc).__name__}: {str(exc)[:80]}). Do not repeat the same call - "
                f"tell the user plainly, or try a different tool.")
