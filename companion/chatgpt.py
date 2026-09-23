"""ChatGPT bridge: talk to the ChatGPT web app in a Brave window that Nova
owns, through the Chrome DevTools Protocol. Structured, not screenshots.

    Nova starts its own Brave (dedicated profile, maximised, debugging port)
    when none is reachable, so the user's everyday Brave is never touched.

Everything is read from the page's structure, never from pixels:
  - the conversation map: every message with its role (user / assistant)
    and a stable id; each reply is paired with the prompt before it
  - whether GPT is done: the reply's own complete marker, no stop button,
    and the text unchanged for `stable_s` (the text still grows for a moment
    after the marker appears - measured 24 Sep)
  - the reply text: ChatGPT's own "Copy response" payload for THAT message,
    captured inside the page (on Wayland a clipboard write from an injected
    click silently never reaches the system clipboard, and innerText carries
    UI noise like "ChatGPT said:" / "Response copied")
  - scrolling: the message is brought into view by its id, then checked to
    be on screen above the fixed composer
  - login state, and logging in (password from the GNOME keyring, filled by
    code on OpenAI/Google login pages only - it never reaches a model)

The page-reading JavaScript only collects facts; the decisions (pairing,
done, login state) are plain functions below so tests can run them on data
recorded from the live page (tests/test_chatgpt.py).

Page layouts seen: `li[data-message-role][id=<uuid>]` (Sep 2026) and
`[data-message-author-role][data-message-id]` (older). Both are read.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional
from urllib.parse import urlparse

log = logging.getLogger("companion.chatgpt")

CDP_PORT = 9222
CDP_URL = f"http://127.0.0.1:{CDP_PORT}"
CHAT_HOSTS = ("chatgpt.com", "chat.openai.com")
PROFILE = Path.home() / ".var" / "app" / "com.brave.Browser" / "nova-profile"
# The password is only ever typed into pages on these hosts.
LOGIN_HOSTS = ("auth.openai.com", "auth0.openai.com", "accounts.google.com", "chatgpt.com", "chat.openai.com")

SEL = {
    "composer": ["#prompt-textarea", "textarea#mobile-composer-prompt", "textarea[placeholder*='Ask']",
                 "div.ProseMirror[contenteditable='true']", "div[contenteditable='true'][data-virtualkeyboard]"],
    "send": ["button[data-testid='send-button']", "button[aria-label='Send message']", "button[aria-label='Send prompt']"],
    "stop": ["button[data-testid='stop-button']", "button[aria-label='Stop generating']", "button[aria-label='Stop streaming']"],
}
_MSG = "[data-message-role], [data-message-author-role]"

# ---------------------------------------------------------------- page-side fact collectors
_JS_MESSAGES = r"""
() => {
  const role = m => m.getAttribute('data-message-role') || m.getAttribute('data-message-author-role');
  const id = m => m.getAttribute('data-message-id') || m.id || '';
  const stopSel = %s;
  return {
    stop: stopSel.some(s => document.querySelector(s)),
    messages: [...document.querySelectorAll('%s')].map((m, i) => ({
      i, role: role(m), id: id(m), text: m.innerText || '',
      streaming: m.hasAttribute('data-message-streaming'),
      complete: m.hasAttribute('data-message-complete'),
      copy: !!m.querySelector('button[aria-label="Copy response"], button[data-testid="copy-turn-action-button"]'),
    })),
  };
}
""" % (json.dumps(SEL["stop"]), _MSG)

_JS_PAGE = r"""
() => {
  const vis = e => { if (!e) return false; const r = e.getBoundingClientRect(); const s = getComputedStyle(e);
                     return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none'; };
  const txt = e => (e.innerText || e.getAttribute('aria-label') || '').trim().replace(/\s+/g, ' ');
  const buttons = [...document.querySelectorAll('button, a[role=button], [role=button], [role=link], a')]
      .filter(vis).map(txt).filter(Boolean).slice(0, 80);
  const inputs = [...document.querySelectorAll('input')].filter(i => i.type !== 'hidden' && vis(i))
      .map(i => ({type: i.type, name: i.name, id: i.id, ac: i.autocomplete}));
  const frames = [...document.querySelectorAll('iframe')].map(f => f.src || '');
  const composer = %s.some(s => vis(document.querySelector(s)));
  return {host: location.host, path: location.pathname, buttons, inputs, frames, composer,
          dialog: [...document.querySelectorAll('[role=dialog]')].filter(vis).map(txt).map(t => t.slice(0, 80)),
          accounts: [...document.querySelectorAll('[data-identifier], [data-email]')].map(e => e.getAttribute('data-identifier') || e.getAttribute('data-email')),
          body: (document.body && document.body.innerText || '').slice(0, 1500)};
}
""" % json.dumps(SEL["composer"])

# Wrap navigator.clipboard.write so ChatGPT's own copy payload can be captured for one armed
# click without touching the user's clipboard; when not armed it behaves exactly as before.
_JS_HOOK = r"""
() => {
  if (window.__novaCopy) return 'present';
  const cb = navigator.clipboard; if (!cb) return 'no clipboard api';
  const st = window.__novaCopy = {armed: false, got: []};
  const read = async items => { for (const it of items) if (it.types.includes('text/plain')) return await (await it.getType('text/plain')).text(); return null; };
  const w = cb.write && cb.write.bind(cb), wt = cb.writeText && cb.writeText.bind(cb);
  if (w) cb.write = async items => { if (st.armed) { st.armed = false; st.got.push(await read(items)); return; } return w(items); };
  if (wt) cb.writeText = async s => { if (st.armed) { st.armed = false; st.got.push(s); return; } return wt(s); };
  return 'installed';
}
"""

_COPY_BTN = ('button[data-copy-message], button[aria-label="Copy response"], '
             'button[data-testid="copy-turn-action-button"]')
_JS_COPY = r"""
async ([mid, sel]) => {
  const m = document.querySelector(`[data-message-id="${mid}"]`) || document.getElementById(mid);
  if (!m) return {error: 'message not on the page'};
  // After a copy the button is relabelled ("Copied") for a moment; find it by its stable attribute
  // and wait for it to be idle again before clicking.
  let b = null;
  for (let i = 0; i < 60; i++) {
    b = [...m.querySelectorAll(sel)].find(x => !x.closest('pre'));        // not a code block's own button
    if (b && (b.getAttribute('data-copy-state') || 'idle') === 'idle') break;
    await new Promise(r => setTimeout(r, 100));
  }
  if (!b) return {error: 'no copy button in that message'};
  const st = window.__novaCopy; st.got = []; st.armed = true;
  b.click();                                   // in-page click: works even under the fixed composer
  for (let i = 0; i < 60 && !st.got.length; i++) await new Promise(r => setTimeout(r, 50));
  st.armed = false;
  return st.got.length ? {text: st.got[0]} : {error: 'copy produced nothing'};
}
"""

# Where a message is relative to the visible band (below the header, above the floating composer).
# The page only measures; moving is done with wheel input (see _scroll_to).
_JS_WHERE = r"""
([mid, block]) => {
  const m = document.querySelector(`[data-message-id="${mid}"]`) || document.getElementById(mid);
  if (!m) return {error: 'message not on the page'};
  const scroller = (() => { for (let e = m.parentElement; e; e = e.parentElement) {
      const s = getComputedStyle(e); if (/(auto|scroll)/.test(s.overflowY) && e.scrollHeight > e.clientHeight + 5) return e; }
      return document.scrollingElement; })();
  const target = block === 'end' ? (m.querySelector('[aria-label="Response actions"]') || m) : m;
  const ce = document.querySelector('#prompt-textarea, textarea#mobile-composer-prompt, textarea[placeholder*="Ask"]');
  const comp = ce ? (ce.closest('form') || ce) : null;
  const sr = scroller === document.scrollingElement ? {top: 0, left: 0, width: innerWidth} : scroller.getBoundingClientRect();
  const top = sr.top + 64, bottom = (comp ? comp.getBoundingClientRect().top : innerHeight) - 12;
  const r = target.getBoundingClientRect();
  const st = scroller.scrollTop, max = scroller.scrollHeight - scroller.clientHeight;
  return {st: Math.round(st), max: Math.round(max), top: Math.round(r.top), bottom: Math.round(r.bottom),
          view_top: Math.round(top), view_bottom: Math.round(bottom),
          x: Math.round(sr.left + sr.width / 2), y: Math.round((top + bottom) / 2),
          delta: Math.round(block === 'end' ? r.bottom - bottom : r.top - top),
          on_screen: r.bottom > top && r.top < bottom, fully: r.top >= top - 1 && r.bottom <= bottom + 1};
}
"""


# ---------------------------------------------------------------- decisions (pure, tested)
_UI_PREFIX = re.compile(r"^\s*(ChatGPT said:|You said:)\s*", re.I)
_UI_SUFFIX = re.compile(r"\s*(Response copied|Copied!?|Message copied)\s*$", re.I)


def clean_text(text: str) -> str:
    """innerText of a message minus the labels ChatGPT adds for screen readers."""
    t = _UI_PREFIX.sub("", text or "")
    return _UI_SUFFIX.sub("", t).strip()


def pair_turns(messages: List[dict]) -> List[dict]:
    """[{n, prompt_id, prompt, reply_id, reply, done}] - each reply belongs to the user
    message before it. A prompt still waiting for its reply has reply_id ''."""
    turns: List[dict] = []
    for m in messages:
        if m.get("role") == "user":
            turns.append({"n": len(turns) + 1, "prompt_id": m.get("id", ""), "prompt": clean_text(m.get("text", "")),
                          "reply_id": "", "reply": "", "done": False, "streaming": False})
        elif m.get("role") == "assistant":
            if not turns or turns[-1]["reply_id"]:
                # a reply with no prompt of its own (greeting, or a second reply): its own turn
                turns.append({"n": len(turns) + 1, "prompt_id": "", "prompt": "", "reply_id": "", "reply": "",
                              "done": False, "streaming": False})
            t = turns[-1]
            t.update(reply_id=m.get("id", ""), reply=clean_text(m.get("text", "")),
                     streaming=bool(m.get("streaming")), done=bool(m.get("complete")) and not m.get("streaming"))
    return turns


def reply_settled(samples: List[dict], stable_s: float) -> bool:
    """Is GPT done? samples: [{t, stop, streaming, complete, copy, len}] for the reply being
    watched, oldest first. Done = no stop button, not streaming, a complete marker (or, on the
    older layout without one, a copy button), and the text length unchanged for stable_s."""
    if not samples:
        return False
    last = samples[-1]
    if last["stop"] or last["streaming"] or last["len"] == 0:
        return False
    if not (last["complete"] or last["copy"]):
        return False
    same_since = last["t"]
    for s in reversed(samples):
        if s["len"] != last["len"] or s["stop"] or s["streaming"]:
            break
        same_since = s["t"]
    return last["t"] - same_since >= stable_s


def login_state(page: dict) -> str:
    """Classify a page snapshot (from _JS_PAGE) into one login state:
    logged_in | logged_out | login_dialog | email | password | code | choose_account | google_blocked |
    captcha | unknown. On chatgpt.com only the page's controls count - the conversation itself may
    contain any words ("verification code", "choose an account") and must never be read as a login step."""
    host = page.get("host", "")
    btns = [b.lower() for b in page.get("buttons", [])]
    inputs = page.get("inputs", [])
    types = {i.get("type") for i in inputs}
    names = " ".join(f"{i.get('name', '')} {i.get('id', '')} {i.get('ac', '')}" for i in inputs).lower()
    if any(("challenges.cloudflare.com" in f or "hcaptcha" in f or "recaptcha" in f or "arkoselabs" in f)
           for f in page.get("frames", [])):
        return "captcha"
    if host in CHAT_HOSTS:
        dialog = " ".join(page.get("dialog", [])).lower()
        if "password" in types:
            return "password"
        if "log in or sign up" in dialog or "welcome back" in dialog:
            return "login_dialog"
        logged_out = any(b in ("log in", "sign up for free", "sign up") for b in btns)
        if page.get("composer") and not logged_out:
            return "logged_in"
        return "logged_out" if logged_out else "unknown"
    body = page.get("body", "").lower()
    if "verify you are human" in body:
        return "captcha"
    if "this browser or app may not be secure" in body or "couldn't sign you in" in body:
        return "google_blocked"
    if "password" in types:
        return "password"
    if "one-time-code" in names or re.search(r"\b(code|otp)\b", names) or "check your inbox" in body \
            or "enter the code" in body or "verification code" in body:
        return "code"
    if page.get("accounts") or "choose an account" in body:
        return "choose_account"
    if "email" in types or "identifier" in names or "username" in names:
        return "email"
    return "unknown"


def _same_text(a: str, b: str) -> bool:
    """The page re-flows whitespace and drops code-fence markers; compare loosely."""
    na = re.sub(r"[^a-z0-9]+", "", a.lower())[:400]
    nb = re.sub(r"[^a-z0-9]+", "", b.lower())[:400]
    return bool(na) and na == nb


def _mark_profile_clean(profile: Path) -> None:
    """A profile whose last run did not end cleanly opens with 'Restore pages?' on top."""
    pref = profile / "Default" / "Preferences"
    try:
        d = json.loads(pref.read_text())
        prof = d.setdefault("profile", {})
        if prof.get("exit_type") not in (None, "Normal") or prof.get("exited_cleanly") is False:
            prof["exit_type"], prof["exited_cleanly"] = "Normal", True
            pref.write_text(json.dumps(d))
            log.info("marked %s as cleanly closed", profile.name)
    except (OSError, ValueError):
        pass


# ---------------------------------------------------------------- secrets
def keyring_password(name: str = "chatgpt") -> str:
    """Read from the GNOME keyring (`ai secret set chatgpt`). Never logged."""
    if not shutil.which("secret-tool"):
        return ""
    try:
        return subprocess.run(["secret-tool", "lookup", "service", "nova", "account", name],
                              capture_output=True, text=True, timeout=10).stdout.rstrip("\n")
    except Exception:
        return ""


@dataclass
class Reply:
    id: str
    text: str
    started: float
    finished: float
    turns_before: int
    prompt_id: str = ""
    prompt: str = ""
    source: str = "copy"            # copy = ChatGPT's own copy payload; text = cleaned innerText fallback
    saved_to: str = ""
    digest: str = field(default="")

    def __post_init__(self):
        self.digest = hashlib.sha256((self.id + "\n" + self.text).encode()).hexdigest()[:16]


class ChatGPTError(Exception):
    pass


class NeedsUser(ChatGPTError):
    """A step only the human can do (captcha, emailed code, no stored password)."""


class _Worker:
    """Playwright's sync API must be used from the thread that created it.
    All bridge calls are executed on this one thread, in order."""

    def __init__(self) -> None:
        import queue
        self._q: "queue.Queue" = queue.Queue()
        self._t = threading.Thread(target=self._loop, name="chatgpt-bridge", daemon=True)
        self._t.start()

    def _loop(self) -> None:
        while True:
            fn, args, kw, done, box = self._q.get()
            try:
                box["result"] = fn(*args, **kw)
            except BaseException as exc:      # noqa: BLE001 - re-raised on the caller's thread
                box["error"] = exc
            done.set()

    def call(self, fn, *args, timeout: Optional[float] = None, **kw):
        if threading.current_thread() is self._t:
            return fn(*args, **kw)
        done = threading.Event(); box: dict = {}
        self._q.put((fn, args, kw, done, box))
        if not done.wait(timeout):
            raise ChatGPTError("the ChatGPT bridge is busy (timed out waiting for it)")
        if "error" in box:
            raise box["error"]
        return box.get("result")


class ChatGPT:
    def __init__(self, cdp_url: str = CDP_URL, stable_s: float = 1.5, on_event: Optional[Callable[[str], None]] = None,
                 email: str = "", profile: Optional[Path] = None, launch: bool = True,
                 replies_dir: Optional[Path] = None) -> None:
        self.cdp_url = cdp_url
        self.stable_s = stable_s
        self.on_event = on_event or (lambda s: None)
        self.email = email
        self.profile = profile or PROFILE
        self.launch = launch
        self.replies_dir = replies_dir
        self.state = "IDLE"
        self.note = ""                 # e.g. why the last ask went out without logging in
        self._pw = self._browser = self._page = None
        self._lock = threading.RLock()
        self.seen_ids: set = set()
        self._w = _Worker()

    # Public entry points run on the bridge thread; the underscored versions do the work.
    def connect(self) -> None:
        return self._w.call(self._connect, timeout=120)

    def open_conversation(self, url: str) -> None:
        return self._w.call(self._open_conversation, url, timeout=120)

    def messages(self) -> List[dict]:
        return self._w.call(self._messages, timeout=30)

    def conversation(self) -> List[dict]:
        return self._w.call(self._conversation, timeout=30)

    def generating(self) -> bool:
        return self._w.call(self._generating, timeout=30)

    def page_state(self) -> str:
        return self._w.call(self._page_state, timeout=60)

    def ensure_logged_in(self, timeout: float = 180.0) -> str:
        return self._w.call(self._ensure_logged_in, timeout, timeout=timeout + 60)

    def send(self, text: str) -> str:
        return self._w.call(self._send, text, timeout=180)

    def wait_reply(self, prompt_id: str = "", timeout: float = 600.0) -> Reply:
        return self._w.call(self._wait_reply, prompt_id, timeout, timeout=timeout + 30)

    def reply_text(self, message_id: str) -> tuple:
        return self._w.call(self._reply_text, message_id, timeout=60)

    def scroll_to(self, message_id: str, block: str = "end") -> dict:
        return self._w.call(self._scroll_to, message_id, block, timeout=60)

    def show_turn(self, n: int = 0) -> dict:
        return self._w.call(self._show_turn, n, timeout=60)

    def ask(self, text: str, timeout: float = 600.0) -> Reply:
        return self._w.call(self._ask, text, timeout, timeout=timeout + 300)

    def close(self) -> None:
        return self._w.call(self._close, timeout=30)

    # ------------------------------------------------------------ connection
    def _event(self, name: str, detail: str = "") -> None:
        self.state = name if name.isupper() else self.state
        log.info("chatgpt %s %s", name, detail)
        self.on_event(f"{name} {detail}".strip())

    def _port_open(self) -> bool:
        try:
            urllib.request.urlopen(self.cdp_url + "/json/version", timeout=2).read()
            return True
        except Exception:
            return False

    def _launch_browser(self) -> None:
        """Nova's own Brave: dedicated profile (the user's Brave is never touched - and Chromium
        ignores the debugging port on a browser's default profile), maximised so layouts match.

        Brave's own window-level dialogs ("Restore pages?", "Profile error occurred") block the
        browser and cannot be seen or dismissed through the page (24 Sep: overlapping launches and
        killed shutdowns stacked six of them). So: one launch at a time, a profile left marked as
        crashed is marked clean first, and the restore bubble is switched off."""
        import fcntl
        port = urlparse(self.cdp_url).port or CDP_PORT
        self.profile.mkdir(parents=True, exist_ok=True)
        with open(self.profile / ".nova-launch.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            if self._port_open():                     # someone else launched it while we waited
                return
            _mark_profile_clean(self.profile)
            args = [f"--user-data-dir={self.profile}", f"--remote-debugging-port={port}", "--start-maximized",
                    "--new-window", "--hide-crash-restore-bubble", "--no-first-run", "--no-default-browser-check",
                    "https://chatgpt.com/"]
            cmd = (["flatpak", "run", "com.brave.Browser"] if shutil.which("flatpak") else ["brave-browser"]) + args
            self._event("LAUNCHING", f"Brave (profile {self.profile.name}, port {port})")
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                             start_new_session=True)
            for _ in range(60):
                if self._port_open():
                    time.sleep(2.0)
                    return
                time.sleep(0.5)
        raise ChatGPTError("started Brave but its debugging port never opened")

    def quit_browser(self) -> str:
        return self._w.call(self._quit_browser, timeout=60)

    def _quit_browser(self) -> str:
        """Close Nova's browser the proper way (a killed browser comes back with dialogs)."""
        if not self._port_open():
            return "Nova's browser is not running"
        try:
            self._connect()
            s = self._browser.new_browser_cdp_session()
            s.send("Browser.close")
        except Exception as exc:
            return f"could not close it cleanly: {exc}"
        self._pw and self._pw.stop()
        self._pw = self._browser = self._page = None
        for _ in range(30):
            if not self._port_open():
                return "Nova's browser closed"
            time.sleep(0.5)
        return "asked Nova's browser to close; it is still shutting down"

    def _connect(self) -> None:
        with self._lock:
            if self._page is not None:
                try:
                    self._page.title()
                    return
                except Exception:
                    self._page = None
            if not self._port_open():
                if not self.launch:
                    raise ChatGPTError("Nova's browser is not running. Start it with:  ai chatgpt browser")
                self._launch_browser()
            from playwright.sync_api import sync_playwright
            if self._pw is None:
                self._pw = sync_playwright().start()
            try:
                self._browser = self._pw.chromium.connect_over_cdp(self.cdp_url, timeout=20000)
            except Exception as exc:
                raise ChatGPTError("Nova's browser is running but not answering - usually a Brave dialog on top of "
                                   "it (like 'Profile error occurred'). Close that dialog, or run: ai chatgpt restart"
                                   ) from exc
            page = None
            for ctx in self._browser.contexts:
                for p in ctx.pages:
                    if any(h in (p.url or "") for h in CHAT_HOSTS):
                        page = p
                        break
                if page:
                    break
            if page is None:
                ctx = self._browser.contexts[0] if self._browser.contexts else self._browser.new_context()
                page = ctx.pages[0] if ctx.pages else ctx.new_page()
                page.goto("https://chatgpt.com/", wait_until="domcontentloaded", timeout=60000)
            self._page = page
            self._maximise()
            self._event("CONNECTED", page.url)

    def _maximise(self) -> None:
        try:
            s = self._page.context.new_cdp_session(self._page)
            win = s.send("Browser.getWindowForTarget")
            if win.get("bounds", {}).get("windowState") != "maximized":
                s.send("Browser.setWindowBounds", {"windowId": win["windowId"], "bounds": {"windowState": "maximized"}})
            s.detach()
        except Exception as exc:
            log.info("maximise skipped: %s", exc)

    @property
    def url(self) -> str:
        try:
            return self._w.call(lambda: self._page.url if self._page else "", timeout=10)
        except Exception:
            return ""

    def _open_conversation(self, url: str) -> None:
        self._connect()
        if url and url not in self._page.url:
            self._page.goto(url, wait_until="domcontentloaded", timeout=60000)
            time.sleep(1.0)

    # ------------------------------------------------------------ reading the page
    def _first(self, key: str):
        for sel in SEL[key]:
            loc = self._page.locator(sel)
            try:
                if loc.count() > 0 and loc.first.is_visible():
                    return loc.first
            except Exception:
                continue
        return None

    _NAVIGATING = ("Execution context was destroyed", "navigation", "Cannot find context", "Target closed",
                   "frame was detached")

    def _eval(self, js: str, arg=None):
        """page.evaluate that survives ChatGPT changing its address mid-read (a new chat moves
        / -> /uc/<id>; 24 Sep a read landing on that moment killed the whole exchange)."""
        last = None
        for attempt in range(6):
            try:
                return self._page.evaluate(js) if arg is None else self._page.evaluate(js, arg)
            except Exception as exc:
                last = exc
                if not any(k in str(exc) for k in self._NAVIGATING):
                    raise
                log.info("page was navigating (%s); retrying", str(exc).splitlines()[0][:80])
                try:
                    self._page.wait_for_load_state("domcontentloaded", timeout=10000)
                except Exception:
                    pass
                time.sleep(0.5 + attempt * 0.5)
        raise ChatGPTError(f"the page kept navigating: {last}")

    def _raw(self) -> dict:
        try:
            return self._eval(_JS_MESSAGES)
        except ChatGPTError:
            raise
        except Exception as exc:
            raise ChatGPTError(f"cannot read messages: {exc}")

    def _messages(self) -> List[dict]:
        return self._raw()["messages"]

    def _conversation(self) -> List[dict]:
        self._connect()
        return pair_turns(self._messages())

    def _generating(self) -> bool:
        return bool(self._raw()["stop"])

    def logged_in(self) -> bool:
        return self._w.call(lambda: self._page_state() == "logged_in", timeout=60)

    def _page_state(self) -> str:
        self._connect()
        for p in self._page.context.pages:            # a login popup may be its own tab
            try:
                if p is not self._page and any(h in (p.url or "") for h in LOGIN_HOSTS[:3]):
                    self._page = p
            except Exception:
                pass
        try:
            snap = self._eval(_JS_PAGE)
        except Exception as exc:
            raise ChatGPTError(f"cannot read the page: {exc}")
        return login_state(snap)

    # ------------------------------------------------------------ login
    def _click_text(self, *names: str) -> bool:
        for n in names:
            for role in ("button", "link"):
                loc = self._page.get_by_role(role, name=re.compile(rf"^\s*{n}\s*$", re.I))
                try:
                    for i in range(loc.count()):
                        if loc.nth(i).is_visible():
                            loc.nth(i).click(timeout=5000)
                            return True
                except Exception:
                    continue
        return False

    def _fill(self, selectors: List[str], value: str) -> bool:
        for s in selectors:
            loc = self._page.locator(s)
            try:
                for i in range(loc.count()):
                    if loc.nth(i).is_visible():
                        loc.nth(i).fill(value, timeout=5000)
                        return True
            except Exception:
                continue
        return False

    def _ensure_logged_in(self, timeout: float = 180.0) -> str:
        """Walk the login screens until the chat is logged in. Remembered accounts first;
        otherwise email, then the keyring password. Stops (NeedsUser) at anything only the
        human can do. Returns a short account of what it did."""
        self._connect()
        steps: List[str] = []
        t0 = time.time()
        last, repeats = "", 0
        while time.time() - t0 < timeout:
            st = self._page_state()
            host = urlparse(self._page.url).hostname or ""
            repeats = repeats + 1 if st == last else 0
            last = st
            if repeats >= 6:
                raise NeedsUser(f"stuck on the login step '{st}' at {host}; please finish it in Nova's browser")
            if st == "logged_in":
                if steps:
                    self._event("LOGGED_IN", " > ".join(steps))
                return "logged in" + (f" ({' > '.join(steps)})" if steps else " already")
            if st in ("captcha", "code", "google_blocked"):
                msg = {"captcha": "ChatGPT wants a human check (captcha)",
                       "code": "ChatGPT sent a verification code (check your email)",
                       "google_blocked": "Google refused to sign in from an automated browser"}[st]
                raise NeedsUser(f"{msg}; please finish the login in Nova's browser window")
            if st == "logged_out":
                self._click_text("Log in"); steps.append("clicked Log in")
            elif st == "choose_account":
                picked = False
                if self.email:
                    loc = self._page.locator(f'[data-identifier="{self.email}"], [data-email="{self.email}"]')
                    if loc.count():
                        loc.first.click(); picked = True; steps.append("picked the remembered account")
                if not picked:
                    if self._click_text("Use another account", "Add another account"):
                        steps.append("chose another account")
                    else:
                        raise NeedsUser("an account chooser is showing and your account is not on it")
            elif st in ("login_dialog", "email"):
                # a remembered account offered as a button ("Continue as ...")
                if self.email and self._click_text(f"Continue as {re.escape(self.email)}"):
                    steps.append("continued as the remembered account")
                elif self.email and not keyring_password("chatgpt"):
                    # nothing to finish the login with: stop before typing the email, which can
                    # trigger a login email and leave the window on OpenAI's login page
                    raise NeedsUser("no ChatGPT password is stored; run:  ai secret set chatgpt")
                elif self.email and self._fill(['input[type=email]', 'input#identifierId', 'input[name=identifier]',
                                               'input[name=username]', 'input[name=email]'], self.email):
                    steps.append("typed the email")
                    if not self._click_text("Continue", "Next"):
                        self._page.keyboard.press("Enter")
                else:
                    raise NeedsUser("no ChatGPT email is set; run:  ai config chatgpt_email you@example.com")
            elif st == "password":
                if host not in LOGIN_HOSTS:
                    raise NeedsUser(f"a password box appeared on {host}, which is not an OpenAI/Google login page - not filling it")
                pw = keyring_password("chatgpt")
                if not pw:
                    raise NeedsUser("no ChatGPT password is stored; run:  ai secret set chatgpt")
                if not self._fill(['input[type=password]'], pw):
                    raise NeedsUser("could not type into the password box")
                pw = ""
                steps.append("typed the password")
                if not self._click_text("Continue", "Next", "Log in", "Sign in"):
                    self._page.keyboard.press("Enter")
            else:
                steps.append(f"waited ({st})")
            time.sleep(2.5)
            try:
                self._page.wait_for_load_state("domcontentloaded", timeout=15000)
            except Exception:
                pass
        raise NeedsUser("logging in took too long; please finish it in Nova's browser window")

    # ------------------------------------------------------------ the exchange
    def _dismiss_dialogs(self) -> None:
        """A leftover login/upsell dialog would swallow the typing."""
        try:
            snap = self._eval(_JS_PAGE)
            if snap.get("dialog"):
                self._page.keyboard.press("Escape"); time.sleep(0.4)
        except Exception:
            pass

    def _send(self, text: str) -> str:
        """Type into the composer and submit. Returns the id of the user message now on the
        page (the prompt this exchange's reply will be paired with)."""
        self._connect()
        with self._lock:
            before = self._messages()
            users = [m for m in before if m["role"] == "user"]
            # Idempotent: this exact text already the last prompt (a previous send whose
            # confirmation timed out) is not sent twice.
            if users and _same_text(users[-1]["text"], clean_text(text) or text):
                after_it = before[before.index(users[-1]) + 1:]
                if not any(m["role"] == "user" for m in after_it):
                    self.seen_ids |= {m["id"] for m in before[:before.index(users[-1])] if m["role"] == "assistant"}
                    self._event("SENT", "(already sent earlier)")
                    return users[-1]["id"]
            self.seen_ids |= {m["id"] for m in before if m["role"] == "assistant" and m["id"]}
            old_ids = {m["id"] for m in users}
            self._dismiss_dialogs()
            box = self._first("composer")
            if box is None:
                raise ChatGPTError("no message box on the ChatGPT page")
            self._event("SENDING", f"{len(text)} chars")
            box.click()
            if (box.evaluate("e => e.tagName") or "").upper() == "TEXTAREA":
                box.fill(text)
            else:
                box.fill("")
                self._page.keyboard.insert_text(text)     # contenteditable: fill() can drop newlines
            time.sleep(0.2)
            btn = self._first("send")
            if btn is not None:
                btn.click()
            else:
                self._page.keyboard.press("Enter")
            # Sent = a NEW user message (id not seen before) carrying this text.
            for _ in range(150):                       # up to 30 s
                time.sleep(0.2)
                for m in reversed(self._messages()):
                    if m["role"] == "user" and m["id"] not in old_ids and _same_text(clean_text(m["text"]), text):
                        self._event("SENT", m["id"][:8])
                        return m["id"]
            raise ChatGPTError("the message did not appear as sent")

    def _wait_reply(self, prompt_id: str = "", timeout: float = 600.0,
                    on_progress: Optional[Callable[[int], None]] = None) -> Reply:
        """Block until the reply to `prompt_id` (or the newest unseen reply) is done; return it
        whole, paired with its prompt."""
        t0 = time.time()
        started = None
        samples: List[dict] = []
        self._event("WAITING")
        while time.time() - t0 < timeout:
            raw = self._raw()
            turns = pair_turns(raw["messages"])
            turn = None
            if prompt_id:
                turn = next((t for t in turns if t["prompt_id"] == prompt_id), None)
            else:
                turn = next((t for t in reversed(turns) if t["reply_id"] and t["reply_id"] not in self.seen_ids), None)
            if turn and turn["reply_id"]:
                m = next(x for x in raw["messages"] if x["id"] == turn["reply_id"])
                if started is None:
                    started = time.time(); self._event("GENERATING", turn["reply_id"][:8])
                samples.append({"t": time.time(), "stop": raw["stop"], "streaming": m["streaming"],
                                "complete": m["complete"], "copy": m["copy"], "len": len(m["text"])})
                del samples[:-40]
                if on_progress:
                    on_progress(samples[-1]["len"])
                if reply_settled(samples, self.stable_s):
                    text, source = self._reply_text(turn["reply_id"])
                    rep = Reply(id=turn["reply_id"], text=text, started=started, finished=time.time(),
                                turns_before=turn["n"] - 1, prompt_id=turn["prompt_id"], prompt=turn["prompt"],
                                source=source)
                    self.seen_ids.add(rep.id)
                    self._event("COMPLETE", f"{len(rep.text)} chars, id {rep.id[:8]}, via {source}")
                    return rep
            time.sleep(0.3)
        raise ChatGPTError("timed out waiting for ChatGPT's reply")

    def _reply_text(self, message_id: str) -> tuple:
        """(text, source). ChatGPT's own copy payload for that message, captured in the page;
        cleaned innerText only if the copy button gave nothing."""
        try:
            for attempt in range(3):
                self._eval(_JS_HOOK)
                r = self._eval(_JS_COPY, [message_id, _COPY_BTN])
                if r.get("text"):
                    return r["text"], "copy"
                log.info("copy capture attempt %d failed for %s: %s", attempt + 1, message_id[:8], r.get("error"))
                if r.get("error") == "message not on the page":
                    break
                time.sleep(1.0)
        except Exception as exc:
            log.info("copy capture failed for %s: %s", message_id[:8], exc)
        m = next((x for x in self._messages() if x["id"] == message_id), None)
        if m is None:
            raise ChatGPTError("that message is no longer on the page")
        return clean_text(m["text"]), "text"

    def _scroll_to(self, message_id: str, block: str = "end") -> dict:
        """Bring one message into view by its id and CHECK it is on screen (above the composer).

        ChatGPT's app owns its scroll position: setting scrollTop or scrollIntoView() is put back
        (24 Sep, measured), but wheel input is honoured. So: measure how far the target is from the
        visible band, send exactly that as wheel input over the conversation (page-level input -
        the user's real pointer does not move), measure again, repeat. A target that cannot move
        further (top/bottom of the conversation) stops the loop."""
        self._connect()
        w0 = w = self._eval(_JS_WHERE, [message_id, block])
        if w.get("error"):
            raise ChatGPTError(w["error"])
        for _ in range(8):
            if w["fully"] or (w["on_screen"] and abs(w["delta"]) < 4):
                break
            if (w["delta"] > 0 and w["st"] >= w["max"] - 1) or (w["delta"] < 0 and w["st"] <= 0):
                break                                   # already at the end it would have to go past
            self._page.mouse.move(w["x"], w["y"])
            self._page.mouse.wheel(0, w["delta"])
            time.sleep(0.35)
            w = self._eval(_JS_WHERE, [message_id, block])
        r = {**w, "before": w0["st"], "after": w["st"], "moved": w["st"] != w0["st"]}
        log.info("chatgpt scroll to %s (%s): %s -> %s, on screen %s", message_id[:8], block, r["before"], r["after"],
                 r["on_screen"])
        return r

    def _show_turn(self, n: int = 0) -> dict:
        """Scroll to turn n (1-based; 0 = the latest) and report which prompt/reply it is."""
        turns = self._conversation()
        if not turns:
            raise ChatGPTError("the conversation is empty")
        t = turns[n - 1] if 0 < n <= len(turns) else turns[-1]
        mid = t["reply_id"] or t["prompt_id"]
        r = self._scroll_to(mid, "end" if t["reply_id"] else "start")
        return {**r, "turn": t["n"], "of": len(turns), "prompt": t["prompt"][:120], "reply_start": t["reply"][:120],
                "done": t["done"]}

    def _save(self, rep: Reply) -> str:
        if not self.replies_dir:
            return ""
        self.replies_dir.mkdir(parents=True, exist_ok=True)
        stem = time.strftime("%Y%m%d-%H%M%S") + "-" + rep.id[:8]
        (self.replies_dir / f"{stem}.md").write_text(rep.text)
        (self.replies_dir / f"{stem}.json").write_text(json.dumps(
            {"reply_id": rep.id, "prompt_id": rep.prompt_id, "prompt": rep.prompt, "source": rep.source,
             "chars": len(rep.text), "sha256": hashlib.sha256(rep.text.encode()).hexdigest(),
             "url": self._page.url if self._page else "", "started": rep.started, "finished": rep.finished}, indent=1))
        return str(self.replies_dir / f"{stem}.md")

    def _ask(self, text: str, timeout: float = 600.0) -> Reply:
        self._connect()
        self.note = ""
        st = self._page_state()
        if st != "logged_in":
            try:
                self._ensure_logged_in()
            except NeedsUser as exc:
                if (urlparse(self._page.url).hostname or "") not in CHAT_HOSTS:
                    self._page.goto("https://chatgpt.com/", wait_until="domcontentloaded", timeout=60000)
                    time.sleep(2)
                self._dismiss_dialogs()
                if self._page_state() == "logged_out" and self._first("composer") is not None:
                    self.note = f"not logged in ({exc}); asked in logged-out chat"
                    log.info("chatgpt: %s", self.note)
                else:
                    raise
        pid = self._send(text)
        rep = self._wait_reply(pid, timeout)
        try:
            self._scroll_to(rep.id, "end")          # leave the finished answer on screen
        except ChatGPTError as exc:
            log.info("scroll after reply: %s", exc)
        rep.saved_to = self._save(rep)
        return rep

    def _close(self) -> None:
        with self._lock:
            try:
                if self._browser:
                    self._browser.close()     # detaches; Brave keeps running
            except Exception:
                pass
            try:
                if self._pw:
                    self._pw.stop()
            except Exception:
                pass
            self._pw = self._browser = self._page = None
            self.state = "IDLE"
