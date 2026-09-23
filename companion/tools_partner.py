"""Tools that let the user drive ChatGPT (in Nova's own Brave window) by voice or text.

ChatGPT is advisory only: its replies come back through Nova's own model and
tools (partner.py -> daemon.partner_act), so every existing gate applies.
Every reply is also saved verbatim (~/.local/share/companion/chatgpt/), so
nothing depends on how much of it fits in the model's context.
"""
from __future__ import annotations

import re
import time

from .tools import SELFTEST, tool

# What the model sees of one reply. The whole reply is always saved to a file; past this length
# the tool says so explicitly (with the file) instead of silently cutting.
SHOW_CHARS = 20000


def _reply_for_model(r, note: str = "") -> str:
    head = f"ChatGPT replied ({len(r.text)} characters, turn {r.turns_before + 1}"
    head += f", saved verbatim to {r.saved_to})" if r.saved_to else ")"
    if note:
        head += f"\n(note: {note})"
    if len(r.text) <= SHOW_CHARS:
        return f"{head}:\n{r.text}"
    return (f"{head}. Showing the first {SHOW_CHARS} characters - the rest is in the file:\n"
            f"{r.text[:SHOW_CHARS]}\n[... {len(r.text) - SHOW_CHARS} more characters in {r.saved_to}]")


_ASK_PREFIX = re.compile(r"^\s*(please\s+)?(can you\s+|could you\s+)?ask\s+(chat\s?gpt|gpt)\s*(to\s+|for\s+|about\s+|:|,)?\s*", re.I)
_ASK_SUFFIX = re.compile(r"[\s,]*(and|then)\s+(tell|show|read)\s+me\s+what\s+(it|he|she)\s+(says|said|replies)\s*[.!?]?\s*$", re.I)
_recent: dict = {}          # normalised question -> (time, reply) : the model must not re-send the same question


def _clean_question(q: str) -> str:
    """'Ask ChatGPT for three tips and tell me what it says' -> 'three tips' (the model often passes
    the user's whole sentence through)."""
    c = _ASK_SUFFIX.sub("", _ASK_PREFIX.sub("", q)).strip()
    if c and c != q.strip():
        c = c[0].upper() + c[1:]
        if not c.endswith(("?", ".", "!")):
            c += "."
    return c or q


@tool("ask_chatgpt", "Ask ChatGPT one question in Nova's own ChatGPT window and get its complete reply. Nova logs "
      "in if needed, sends the question, waits until ChatGPT has FINISHED answering, scrolls to the answer and "
      "returns it whole. To find something from earlier in the chat, ask again about it here rather than "
      "searching the page. For a multi-step job use start_partner_loop instead.",
      {"question": {"type": "string"}}, ["question"])
def _ask_chatgpt(ctx, question: str):
    if SELFTEST:
        return "(self-test) would ask ChatGPT"
    q = _clean_question(question)
    key = re.sub(r"\W+", " ", q.lower()).strip()
    hit = _recent.get(key)
    if hit and time.time() - hit[0] < 120:
        return ("You already asked ChatGPT exactly this a moment ago - not sending it again. Its answer was:\n"
                + _reply_for_model(hit[1]))
    try:
        r = ctx.partner.gpt.ask(q, timeout=600)
    except Exception as exc:
        return f"ChatGPT unavailable: {exc}"
    _recent[key] = (time.time(), r)
    return _reply_for_model(r, ctx.partner.gpt.note)


@tool("chatgpt_window", "Nova's ChatGPT window. action 'status': is it logged in, is ChatGPT still writing, and every "
      "exchange (which reply answers which prompt). 'show': scroll to one exchange and confirm it is on screen - "
      "which='first' (the very first exchange of this chat), 'latest', 'previous' (the one before the latest), or "
      "'number' with turn=N. 'login': log in.",
      {"action": {"type": "string", "enum": ["status", "login", "show"]},
       "which": {"type": "string", "enum": ["first", "latest", "previous", "number"]},
       "turn": {"type": "integer", "description": "only with which='number': 1 = first exchange"}},
      ["action"])
def _chatgpt_window(ctx, action: str, which: str = "latest", turn: int = 0):
    if SELFTEST:
        return f"(self-test) would {action} the ChatGPT window" + (f" ({which})" if action == "show" else "")
    g = ctx.partner.gpt
    try:
        if action == "login":
            return g.ensure_logged_in()
        if action == "show":
            turns = g.conversation()
            if not turns:
                return "the ChatGPT conversation is empty"
            n = {"first": 1, "latest": len(turns), "previous": max(1, len(turns) - 1)}.get(which, int(turn or 0))
            if not 1 <= n <= len(turns):
                return f"there is no exchange {n}: this chat has {len(turns)} (1 to {len(turns)})"
            r = g.show_turn(n)
            where = "on screen" if r["on_screen"] else "NOT on screen (scrolling did not bring it into view)"
            return (f"exchange {r['turn']} of {r['of']} is {where}. You asked: {r['prompt']!r}. "
                    f"ChatGPT's reply starts: {r['reply_start']!r}" + ("" if r["done"] else " (still being written)"))
        state = g.page_state()
        turns = g.conversation()
        writing = any(t["reply_id"] and not t["done"] for t in turns)
        lines = [f"ChatGPT window: {state.replace('_', ' ')}; {len(turns)} exchange(s); "
                 + ("ChatGPT is STILL WRITING" if writing else "ChatGPT is not writing (all replies finished)")]
        shown = turns if len(turns) <= 8 else turns[:1] + turns[-7:]
        for t in shown:
            status = "done" if t["done"] else ("writing" if t["reply_id"] else "waiting for a reply")
            lines.append(f"  {t['n']}. you: {t['prompt'][:70]!r} -> ChatGPT ({status}, {len(t['reply'])} chars): {t['reply'][:70]!r}")
            if len(turns) > 8 and t["n"] == 1:
                lines.append(f"  ... ({len(turns) - 8} more) ...")
        return "\n".join(lines)
    except Exception as exc:
        return f"ChatGPT window: {exc}"


@tool("start_partner_loop", "Work on a goal together with ChatGPT automatically: Nova sends the goal, carries "
      "out each instruction with its own tools (safe steps run by themselves; deletes, shell commands and version "
      "switches still ask the user), reports back, and continues until ChatGPT says NOVA-DONE. Use when the user "
      "says 'work with ChatGPT on ...' or 'ask ChatGPT to help you ...'.",
      {"goal": {"type": "string"}, "conversation_url": {"type": "string", "description": "optional existing chat URL"}},
      ["goal"])
def _start_partner(ctx, goal: str, conversation_url: str = ""):
    if SELFTEST:
        return f"(self-test) would start the partner loop for {goal!r}"
    return ctx.partner.start(goal, conversation_url)


@tool("stop_partner_loop", "Stop the ChatGPT partner loop now.")
def _stop_partner(ctx):
    return ctx.partner.stop()


@tool("resume_partner_loop", "Resume the paused ChatGPT partner loop.")
def _resume_partner(ctx):
    return ctx.partner.resume()


@tool("partner_status", "Where the ChatGPT partner loop is: goal, turn, state, last events.")
def _partner_status(ctx):
    st = ctx.partner.status()
    ev = ctx.partner.state.get("events", [])[-5:]
    return (f"status {st.get('status')} · turn {st.get('turn')} · chatgpt {st.get('chatgpt_state')} · "
            f"goal: {str(st.get('goal', ''))[:120]}" + ("\n" + "\n".join(ev) if ev else ""))
