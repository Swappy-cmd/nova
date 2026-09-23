"""`ai chatgpt check` - live self-check of the ChatGPT bridge against the REAL page.

Not a dry run: it sends real prompts in Nova's ChatGPT window and checks, from the page itself,
that every claim the bridge makes is true. Each line is PASS/FAIL with the evidence.

  pairing      each reply is paired with the prompt that asked for it (markers match)
  done         a reply is only called done when it has stopped changing (re-read 3 s later: same)
  text         the reply comes from ChatGPT's own copy payload, whole (start + end markers, hash stable)
  scroll       show turn 1 / latest: the scroll position moves and the message is on screen
  stale        after the page is scrolled away, targeting by id still finds the same reply
  window       Nova's browser is maximised
"""
from __future__ import annotations

import hashlib
import json
import sys
import time

from .chatgpt import ChatGPT, ChatGPTError, NeedsUser, clean_text
from .config import Config, DATA_DIR

_VIEW = r"""(mid) => { const m = document.querySelector(`[data-message-id="${mid}"]`) || document.getElementById(mid);
  const r = m.getBoundingClientRect(); return {top: r.top, bottom: r.bottom, vh: innerHeight}; }"""


def main(args=None) -> int:
    cfg = Config.load()
    g = ChatGPT(cdp_url=f"http://127.0.0.1:{cfg.chatgpt_port}", email=cfg.chatgpt_email, replies_dir=DATA_DIR / "chatgpt",
                on_event=lambda e: None)
    results = []

    def check(name, ok, evidence):
        results.append((name, bool(ok)))
        print(f"{'PASS' if ok else 'FAIL'}  {name:10} {evidence}")

    try:
        g.connect()
        win = g._w.call(lambda: g._page.context.new_cdp_session(g._page).send("Browser.getWindowForTarget"), timeout=20)
        check("window", win["bounds"].get("windowState") == "maximized", f"windowState={win['bounds'].get('windowState')}")
        state = g.page_state()
        try:
            state = g.ensure_logged_in(timeout=120).replace(" ", "_") and g.page_state()
        except NeedsUser as exc:
            print(f"note  login      {exc}")
        check("login", state in ("logged_in", "logged_out"), f"state={state}")
        tag = time.strftime("%H%M%S")
        asks = [(f"K{tag}A", "Reply with the line {m}, then two sentences about rivers, then the line END-{m}. Nothing else."),
                (f"K{tag}B", "Reply with the line {m}, then a numbered list of 25 one-sentence facts about the moon, "
                             "then a short python code block that prints hello, then the line END-{m}. Nothing else."),
                (f"K{tag}C", "Reply with the line {m}, then one sentence about tea, then the line END-{m}. Nothing else.")]
        replies = []
        for m, q in asks:
            t0 = time.time()
            r = g.ask(q.format(m=m), timeout=300)
            replies.append((m, r))
            text_ok = r.text.lstrip().startswith(m) and r.text.rstrip().endswith(f"END-{m}")
            check("text", text_ok and r.source == "copy",
                  f"{m}: {len(r.text)} chars via {r.source}, starts {r.text[:len(m)]!r}, ends {r.text.rstrip()[-len(m)-4:]!r}, {time.time()-t0:.0f}s")
            check("pairing", m in r.prompt and r.prompt_id, f"{m}: reply {r.id[:8]} <- prompt {r.prompt_id[:8]} {r.prompt[:40]!r}")
            # done: nothing changes after we called it done
            time.sleep(3)
            again, src = g.reply_text(r.id)
            h1, h2 = (hashlib.sha256(x.encode()).hexdigest()[:12] for x in (r.text, again))
            check("done", h1 == h2, f"{m}: hash at done {h1}, 3 s later {h2}")
        turns = g.conversation()
        ours = [t for t in turns if any(m in t["prompt"] for m, _ in asks)]
        check("pairing", all(next(m for m, _ in asks if m in t["prompt"]) in t["reply"][:40] for t in ours) and len(ours) == 3,
              "map: " + "; ".join(f"{t['n']}:{t['prompt_id'][:6]}->{t['reply_id'][:6]} done={t['done']}" for t in ours))
        # scroll: first exchange, then latest
        first = turns[0]["n"]
        r1 = g.show_turn(first)
        v1 = g._w.call(lambda: g._page.evaluate(_VIEW, turns[0]["reply_id"] or turns[0]["prompt_id"]), timeout=20)
        check("scroll", r1["on_screen"] and r1["moved"], f"turn {first}: {r1['before']} -> {r1['after']}, rect {v1['top']:.0f}..{v1['bottom']:.0f} of {v1['vh']}")
        r2 = g.show_turn(0)
        check("scroll", r2["on_screen"] and r2["moved"], f"latest: {r2['before']} -> {r2['after']}, on screen {r2['on_screen']}")
        # stale: scroll far away with real wheel input, then target the middle reply by id
        mid_m, mid_r = replies[1]
        g._w.call(lambda: [g._page.mouse.wheel(0, -1200) or time.sleep(0.05) for _ in range(8)], timeout=30)
        s3 = g.scroll_to(mid_r.id, "end")
        t3, _ = g.reply_text(mid_r.id)
        check("stale", s3["on_screen"] and t3 == mid_r.text, f"{mid_m}: after scrolling away, {s3['before']} -> {s3['after']}, same text {t3 == mid_r.text}")
    except (ChatGPTError, NeedsUser) as exc:
        check("bridge", False, str(exc))
    finally:
        g.close()
    failed = [n for n, ok in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} passed" + (f" - failed: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
