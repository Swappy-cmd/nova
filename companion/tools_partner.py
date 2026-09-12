"""Tools that let the user drive the ChatGPT partner loop by voice or text.

ChatGPT is advisory only: its replies come back through Nova's own model and
tools (partner.py -> daemon.partner_act), so every existing gate applies.
"""
from __future__ import annotations

from .tools import SELFTEST, tool


@tool("ask_chatgpt", "Ask ChatGPT (in the user's Brave browser) one question and return its complete reply. "
      "For a multi-step job use start_partner_loop instead.",
      {"question": {"type": "string"}}, ["question"])
def _ask_chatgpt(ctx, question: str):
    if SELFTEST:
        return "(self-test) would ask ChatGPT"
    try:
        r = ctx.partner.gpt.ask(question, timeout=600)
    except Exception as exc:
        return f"ChatGPT unavailable: {exc}"
    return r.text[:6000]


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
