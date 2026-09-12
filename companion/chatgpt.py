"""ChatGPT bridge: talk to the ChatGPT web app in the user's own Brave
through the Chrome DevTools Protocol. Structured, not screenshots.

    Brave must be running with  --remote-debugging-port=9222
    (`ai partner browser` starts it that way). Log in to ChatGPT there once.

What the DOM gives us that a screenshot cannot:
  - every message with its role and a stable data-message-id
  - the COMPLETE text of a reply, however long, no scrolling involved
  - whether a reply is still being generated (the stop button exists)

State machine for one exchange:
    IDLE -> SENDING -> SENT -> GENERATING -> COMPLETE (-> CAPTURED)
Completion = stop button gone AND send control back AND the last assistant
text unchanged for `stable_s`. Timeouts are fallbacks, never the mechanism.

If the CDP path is unavailable the caller can fall back to the screen feed
(look_at_screen) - see partner.py.
"""
from __future__ import annotations

import hashlib
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

log = logging.getLogger("companion.chatgpt")

CDP_URL = "http://127.0.0.1:9222"
CHAT_HOSTS = ("chatgpt.com", "chat.openai.com")

# Selectors in one place; each has fallbacks because the site changes.
SEL = {
    "composer": ["#prompt-textarea", "div[contenteditable='true'][data-virtualkeyboard]", "textarea[data-id]",
                 "div.ProseMirror[contenteditable='true']"],
    "send": ["button[data-testid='send-button']", "button[aria-label='Send prompt']", "button[aria-label*='Send']"],
    "stop": ["button[data-testid='stop-button']", "button[aria-label='Stop streaming']", "button[aria-label*='Stop']"],
    "messages": ["[data-message-author-role]"],
}

_JS_MESSAGES = """
() => Array.from(document.querySelectorAll('[data-message-author-role]')).map(el => ({
    role: el.getAttribute('data-message-author-role'),
    id: el.getAttribute('data-message-id') || '',
    text: el.innerText || ''
}))
"""


@dataclass
class Reply:
    id: str
    text: str
    started: float
    finished: float
    turns_before: int
    digest: str = field(default="")

    def __post_init__(self):
        self.digest = hashlib.sha256((self.id + "\n" + self.text).encode()).hexdigest()[:16]


class ChatGPTError(Exception):
    pass


def _same_text(a: str, b: str) -> bool:
    """The page re-flows whitespace and drops code-fence markers; compare loosely."""
    import re
    na = re.sub(r"[^a-z0-9]+", "", a.lower())[:400]
    nb = re.sub(r"[^a-z0-9]+", "", b.lower())[:400]
    return bool(na) and na == nb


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
    def __init__(self, cdp_url: str = CDP_URL, stable_s: float = 1.5, on_event: Optional[Callable[[str], None]] = None) -> None:
        self.cdp_url = cdp_url
        self.stable_s = stable_s
        self.on_event = on_event or (lambda s: None)
        self.state = "IDLE"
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

    def generating(self) -> bool:
        return self._w.call(self._generating, timeout=30)

    def send(self, text: str) -> int:
        return self._w.call(self._send, text, timeout=180)

    def wait_reply(self, timeout: float = 600.0, on_progress: Optional[Callable[[int], None]] = None) -> Reply:
        return self._w.call(self._wait_reply, timeout, on_progress, timeout=timeout + 30)

    def ask(self, text: str, timeout: float = 600.0) -> Reply:
        return self._w.call(self._ask, text, timeout, timeout=timeout + 240)

    def close(self) -> None:
        return self._w.call(self._close, timeout=30)

    # ------------------------------------------------------------ connection
    def _event(self, name: str, detail: str = "") -> None:
        self.state = name if name.isupper() else self.state
        log.info("chatgpt %s %s", name, detail)
        self.on_event(f"{name} {detail}".strip())

    def _connect(self) -> None:
        with self._lock:
            if self._page is not None:
                try:
                    self._page.title()
                    return
                except Exception:
                    self._page = None
            from playwright.sync_api import sync_playwright
            if self._pw is None:
                self._pw = sync_playwright().start()
            try:
                self._browser = self._pw.chromium.connect_over_cdp(self.cdp_url, timeout=5000)
            except Exception as exc:
                raise ChatGPTError("Brave is not exposing a debugging port. Start it with:  ai partner browser") from exc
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
                page = ctx.new_page()
                page.goto("https://chatgpt.com/", wait_until="domcontentloaded", timeout=60000)
            self._page = page
            self._event("CONNECTED", page.url)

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

    # ------------------------------------------------------------ DOM helpers
    def _first(self, key: str):
        for sel in SEL[key]:
            loc = self._page.locator(sel)
            try:
                if loc.count() > 0:
                    return loc.first
            except Exception:
                continue
        return None

    def _messages(self) -> List[dict]:
        try:
            return self._page.evaluate(_JS_MESSAGES)
        except Exception as exc:
            raise ChatGPTError(f"cannot read messages: {exc}")

    def _generating(self) -> bool:
        return self._first("stop") is not None

    def logged_in(self) -> bool:
        return self._first("composer") is not None

    # ------------------------------------------------------------ the exchange
    def _send(self, text: str) -> int:
        """Type into the composer and submit. Returns the number of user
        messages after sending (used to confirm submission)."""
        self._connect()
        with self._lock:
            before = self._messages()
            n_user = sum(1 for m in before if m["role"] == "user")
            # Idempotent: if this exact text is already the last user message (a previous
            # send whose confirmation timed out), do not send it twice.
            users = [m for m in before if m["role"] == "user"]
            users_before = users
            if users and _same_text(users[-1]["text"], text):
                self.seen_ids |= {m["id"] for m in before[:before.index(users[-1])] if m["role"] == "assistant" and m["id"]}
                self._event("SENT", "(already sent earlier)")
                return n_user
            self.seen_ids |= {m["id"] for m in before if m["role"] == "assistant" and m["id"]}
            box = self._first("composer")
            if box is None:
                raise ChatGPTError("no message box on the page - are you logged in to ChatGPT in Brave?")
            self._event("SENDING", f"{len(text)} chars")
            box.click()
            box.fill("")
            # type in chunks: fill() on contenteditable can drop newlines
            self._page.keyboard.insert_text(text)
            time.sleep(0.2)
            btn = self._first("send")
            if btn is not None:
                btn.click()
            else:
                self._page.keyboard.press("Enter")
            # The page virtualises long conversations (old messages leave the DOM), so
            # counting is unreliable: the message is sent when it IS the last user message.
            for _ in range(150):                       # up to 30 s
                time.sleep(0.2)
                msgs = self._messages()
                users = [m for m in msgs if m["role"] == "user"]
                if users and _same_text(users[-1]["text"], text) and users[-1] is not (users_before[-1] if users_before else None) \
                        and (not users_before or users[-1]["id"] != users_before[-1]["id"] or not users[-1]["id"]):
                    self._event("SENT")
                    return len(users)
            raise ChatGPTError("the message did not appear as sent")

    def _wait_reply(self, timeout: float = 600.0, on_progress: Optional[Callable[[int], None]] = None) -> Reply:
        """Block until a NEW assistant reply is complete; return it whole."""
        t0 = time.time()
        started = None
        last_text, last_change = "", time.time()
        self._event("WAITING")
        while time.time() - t0 < timeout:
            msgs = self._messages()
            asst = [m for m in msgs if m["role"] == "assistant"]
            new = [m for m in asst if m["id"] and m["id"] not in self.seen_ids] or ([asst[-1]] if asst and not asst[-1]["id"] else [])
            gen = self._generating()
            if new:
                cur = new[-1]
                if started is None:
                    started = time.time()
                    self._event("GENERATING")
                if cur["text"] != last_text:
                    last_text, last_change = cur["text"], time.time()
                    if on_progress:
                        on_progress(len(last_text))
                stable = time.time() - last_change >= self.stable_s
                if not gen and stable and last_text.strip():
                    rep = Reply(id=cur["id"] or hashlib.sha256(last_text.encode()).hexdigest()[:12], text=last_text,
                                started=started, finished=time.time(), turns_before=len(asst) - 1)
                    self.seen_ids.add(rep.id)
                    self._event("COMPLETE", f"{len(rep.text)} chars, id {rep.id[:8]}")
                    return rep
            time.sleep(0.4)
        raise ChatGPTError("timed out waiting for ChatGPT's reply")

    def _ask(self, text: str, timeout: float = 600.0) -> Reply:
        self._send(text)
        return self._wait_reply(timeout)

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
