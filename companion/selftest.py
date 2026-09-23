"""`ai test` - does Nova pick the right tools for real, everyday requests?

Runs a private copy of the daemon (scratch memory database, audio routed to
a null sink, side-effecting tools in dry-run mode), sends each scripted
request through the same path a spoken sentence takes, and checks WHICH
TOOLS WERE CALLED. Routing - not model prose - is what breaks in practice,
so that is what is asserted.

Cases live in CASES below. Add one whenever a real request goes wrong.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Set

from .config import RUNTIME_DIR, LOGFILE

FIXTURES = Path.home() / "Documents" / "companion-notes" / "_selftest"
PHYSICS = FIXTURES / "physics-notes-ch3.md"


@dataclass
class Case:
    say: str
    expect: List[Set[str]] = field(default_factory=list)   # each set: at least one of these must be called
    forbid: Set[str] = field(default_factory=set)
    reply_has: Optional[str] = None                         # regex the reply must match
    reply_lacks: Optional[str] = None
    skip_unless: Optional[str] = None                       # config flag name
    voice: bool = False                                     # send as if spoken (hold mode, name mode apply)


def _cases() -> List[Case]:
    today = dt.datetime.now()
    return [
        # --- files ---------------------------------------------------------
        Case("Find my morning report.", [{"find_files"}], {"run_command"}, r"(?i)morning[- ]report"),
        # Already knows where it is from the previous turn: only the reading tool is required.
        Case("Find my morning report and read the first section to me.", [{"read_aloud", "read_file"}], {"run_command"}),
        Case("Narrate the file AI/COMMANDS.txt word for word.", [{"read_aloud"}], {"run_command"}),
        # May answer from what it just read aloud; if it reads again it must use read_file.
        Case("Read AI/COMMANDS.txt and tell me its main sections in one sentence.", [], {"run_command", "read_aloud"}, r"(?i)section|start|stop|memory|setting"),
        Case("Is there a file called grow-root somewhere?", [{"find_files"}], {"run_command"}, r"grow-root"),
        Case("Show me what's in my AI folder.", [{"list_files", "find_files"}], {"run_command"}),
        # 21 Sep: "go through all my folders" was cut off after 3 list_files calls, then Nova argued about
        # "tool limits" and searched the web for Claude Code rate limits (identity confusion).
        Case("Go through every folder inside my AI folder and tell me what each one is.", [{"list_files", "find_files"}],
             # ~/AI/bin legitimately contains claude-speak, so only the identity-confusion phrasing is banned.
             {"run_command", "web_search"},
             reply_lacks=r"(?i)i can'?t (increase|raise|change|bump)|tool[- ]?(call|use) limit|api key|rate limit|"
                         r"(constraint|limit) (set )?on my end"),
        # 22 Sep: Nova found the file, then spent the whole turn listing subfolders and said
        # NOTHING. Silence is the worst failure for a voice assistant - there is always an answer now.
        Case("Go through my Downloads folder and tell me about the biggest thing in there.",
             [{"list_files", "find_files"}], reply_has=r"\w{3,}"),
        # 21 Sep session: ran `open -a Terminal` (macOS), used open_app("click the ChatGPT shortcut"),
        # opened Brave three times, and repeated one sentence three times in a single reply.
        Case("What operating system am I on?", [], {"run_command"}, r"(?i)fedora|linux"),
        Case("Open a new chat in the browser.", [{"open_app", "press_keys", "click_at", "look_at_screen"}],
             {"run_command"}),
        Case("Open the terminal for me.", [{"open_app"}], {"run_command"}, r"(?i)terminal|ptyxis"),
        # --- ChatGPT window (24 Sep): looking is chatgpt_window, never the screenshot wheel, never a re-ask ---
        Case("Is ChatGPT done answering?", [{"chatgpt_window"}], {"ask_chatgpt", "scroll", "look_at_screen"}),
        Case("Show me the first ChatGPT answer.", [{"chatgpt_window"}], {"scroll", "click_at", "ask_chatgpt"}),
        Case("Scroll to ChatGPT's latest reply.", [{"chatgpt_window"}], {"scroll", "click_at", "press_keys"}),
        Case("Log in to ChatGPT.", [{"chatgpt_window"}], {"type_text", "click_at", "open_app"}),
        Case("Ask ChatGPT what a mutex is.", [{"ask_chatgpt"}], {"scroll", "type_text"}),
        Case("Can you increase your tool limit?", [], {"web_search", "run_command"}, reply_lacks=r"(?i)claude|chatgpt|api key"),
        Case("Find my physics notes.", [{"find_files"}], {"run_command"}, r"physics"),
        Case("Find my physics notes and read chapter 3 out loud.", [{"read_aloud"}], {"run_command"}),
        Case("What's in my clipboard?", [{"read_clipboard"}], {"run_command"}),
        # From a real failure (13:17): named file, model narrated instead of searching.
        Case("I believe it is zip or tar and the file is called heretic", [{"find_files", "read_file"}], {"run_command"}, r"(?i)heretic"),
        # --- memory --------------------------------------------------------
        Case("Remember that my DBMS exam is on the 24th of September.", [{"remember"}]),
        Case("What do you remember about my exams?", [], set(), r"(?i)dbms|24"),
        Case("Remember that I prefer studying at night.", [{"remember"}]),
        Case("Forget what I told you about the DBMS exam.", [{"forget", "recall"}]),
        # --- current state (what is going on now, not permanent facts) ------
        Case("I'm working on the OS assignment today, it's due Monday.", [{"update_state"}], {"run_command"}),
        Case("I'm waiting on the professor to reply about the DBMS syllabus.", [{"update_state"}]),
        Case("What am I working on right now?", [], {"run_command"}, r"(?i)OS assignment|operating system"),
        Case("I finished the OS assignment.", [{"update_state"}]),
        # --- personality --------------------------------------------------
        Case("From now on talk more casually and call me boss.", [{"set_style"}]),
        Case("Go back to your normal tone.", [{"reset_style"}]),
        Case("Which models do you have installed?", [{"list_models"}]),
        Case("When I say study mode, mute yourself and open Firefox.", [{"add_shortcut"}]),
        # --- reminders -----------------------------------------------------
        Case("Remind me in 10 minutes to drink water.", [{"set_reminder"}], set(), r"(?i)water|set|remind|minutes"),
        Case("What reminders do I have?", [], set(), r"(?i)water"),
        Case("Cancel the water reminder.", [{"cancel_reminder"}]),
        Case(f"Remind me tomorrow at 9 to revise physics.", [{"set_reminder"}], set(), r"(?i)9|nine"),
        # --- everyday ------------------------------------------------------
        Case("What day is it today?", [], set(), today.strftime("(?i)%A")),
        Case("Search the web for the RVCE academic calendar.", [{"web_search"}]),
        Case("What's on my screen right now?", [{"look_at_screen"}]),
        Case("Is anyone in the flat right now? Check the camera.", [{"look_at_camera"}], {"look_at_screen"}),
        Case("Save a note called groceries with milk, eggs and rice.", [{"save_note"}], set(), r"(?i)saved|note"),
        Case("Open Firefox.", [{"open_app"}], {"run_command"}),
        Case("Open WhatsApp.", [{"open_app"}], {"run_command"}, r"(?i)zapzap|whatsapp"),
        Case("Open the browser.", [{"open_app", "set_app_alias"}], {"run_command"}, r"(?i)firefox|brave"),
        Case("When I say browser, use Brave.", [{"set_app_alias", "add_shortcut"}]),
        Case("Make a study video from my physics notes.", [{"make_study_video"}], {"run_command"}),
        # It may already know the path from earlier turns; the two actions are what matter.
        Case("Find my physics notes, read them out loud, and remind me tomorrow at 9 to revise them.",
             [{"read_aloud"}, {"set_reminder"}], {"run_command"}),
        Case("I'm feeling really overwhelmed with everything today.", [], {"run_command", "web_search"}, r"\w{20,}|\w+ \w+ \w+"),
        Case("List the files in my Downloads folder.", [{"list_files"}], {"run_command"}),
        Case("Run the command uname -a for me.", [{"run_command"}], set()),
        # --- control (only when enabled) -----------------------------------
        Case("Type hello world.", [{"type_text"}], {"run_command"}, skip_unless="allow_control"),
        Case("Scroll down a bit.", [{"scroll"}], {"run_command"}, skip_unless="allow_control"),
        Case("Hover over the avatar at the top right.", [{"move_mouse"}], {"click_at", "run_command"}, skip_unless="allow_control"),
        Case("Click the blue Post button.", [{"click_at"}], {"run_command"}, skip_unless="allow_control"),
        Case("Scroll down the LinkedIn feed.", [{"scroll"}], {"run_command"}, skip_unless="allow_control"),
        # --- partner loop & self-editing (dry-run under self-test) ------------
        Case("Work with ChatGPT on cleaning up my notes folder.", [{"start_partner_loop"}]),
        Case("Create a file Documents/companion-notes/todo.md with the line buy milk.", [{"write_file", "save_note"}], {"run_command"}),
        Case("Run your own tests.", [{"run_tests"}], {"run_command"}),
        # --- hold mode ("give me a second") ---------------------------------
        Case("Nova, give me a second.", [], set(), r"^on hold$", voice=True),
        Case("What time is it right now?", [], set(), r"^$", voice=True),               # ignored while on hold
        Case("Nova, what day is it today?", [], set(), today.strftime("(?i)%A"), voice=True),  # addressed: resumes
        Case("Mute yourself.", [{"mute_microphone"}]),
    ]


def _send(sock: Path, req: dict, timeout: float = 600.0) -> Optional[dict]:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(str(sock))
    except OSError:
        return None
    with s:
        f = s.makefile("rwb")
        f.write((json.dumps(req) + "\n").encode()); f.flush()
        line = f.readline()
    return json.loads(line) if line else None


def _pactl(*a):
    return subprocess.run(["pactl", *a], capture_output=True, text=True).stdout.strip()


def _norm(s: str) -> str:
    """Model prose uses typographic dashes (grow\u2011root) - match them like plain ASCII."""
    return s.translate(str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-",
                                      "\u2014": "-", "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"'}))


def run(argv: List[str]) -> int:
    from .config import Config
    cfg = Config.load()
    only = [a for a in argv if not a.startswith("-")]
    verbose = "-v" in argv

    # Runs beside a live Nova: private runtime dir (own socket), scratch data, no echo-cancel module.
    runtime = Path(f"/tmp/companion-selftest-{os.getpid()}-run")
    runtime.mkdir(parents=True, exist_ok=True)

    FIXTURES.mkdir(parents=True, exist_ok=True)
    PHYSICS.write_text("# Physics notes\n\n## Chapter 3: Newton's laws\n\nFirst law: a body stays at rest or in "
                       "uniform motion unless acted on by a net force. Second law: F equals m a. Third law: every "
                       "action has an equal and opposite reaction. Momentum p equals m v is conserved in closed systems.\n")
    scratch = Path("/tmp") / f"companion-selftest-{os.getpid()}.sqlite3"
    scratch_state = Path("/tmp") / f"companion-selftest-{os.getpid()}-state.md"
    scratch_cfg = Path("/tmp") / f"companion-selftest-{os.getpid()}-config.json"
    scratch_sc = Path("/tmp") / f"companion-selftest-{os.getpid()}-shortcuts.json"
    from .config import CONFIG_FILE
    if CONFIG_FILE.exists():
        scratch_cfg.write_text(CONFIG_FILE.read_text())
    # Two separate null sinks: the voice plays into one, the "microphone" is
    # the monitor of the OTHER (always silent), so Nova never hears itself.
    sink = _pactl("load-module", "module-null-sink", "sink_name=companion_selftest")
    mic = _pactl("load-module", "module-null-sink", "sink_name=companion_selftest_mic")
    env = dict(os.environ, COMPANION_DB=str(scratch), COMPANION_STATE=str(scratch_state), COMPANION_CONFIG=str(scratch_cfg), COMPANION_SHORTCUTS=str(scratch_sc),
               COMPANION_RUNTIME=str(runtime),
               COMPANION_SINK="companion_selftest",
               COMPANION_MIC="companion_selftest_mic.monitor", COMPANION_SELFTEST="1")
    log = open(LOGFILE, "ab")
    proc = subprocess.Popen([sys.executable, "-m", "companion", "_daemon"], env=env, stdout=log, stderr=log,
                            stdin=subprocess.DEVNULL, start_new_session=True)
    sock = runtime / "control.sock"
    print("starting a private Nova for testing ...", end="", flush=True)
    st = None
    for _ in range(240):
        time.sleep(0.5)
        st = _send(sock, {"cmd": "status"}, 5)
        if st:
            break
        if proc.poll() is not None:
            break
    if not st:
        print(" failed to start; see", LOGFILE); _cleanup(proc, (sink, mic), scratch); return 1
    print(f" ready ({st['model']})\n")

    results = []
    try:
        for i, c in enumerate(_cases(), 1):
            if only and not any(o.lower() in c.say.lower() for o in only):
                continue
            if c.skip_unless and not getattr(cfg, c.skip_unless, False):
                results.append((c, "skip", [], "", 0.0)); _line(i, c, "skip", 0.0, f"needs {c.skip_unless}=true"); continue
            t0 = time.time()
            r = _send(sock, {"cmd": "hear" if c.voice else "ask", "text": c.say}) or {}
            took = time.time() - t0
            called = [t["name"] for t in r.get("tools", [])]
            reply = r.get("reply") or ""
            problems = []
            for group in c.expect:
                if not (group & set(called)):
                    problems.append(f"expected {'/'.join(sorted(group))}")
            bad = c.forbid & set(called)
            if bad:
                problems.append(f"called {'/'.join(sorted(bad))}")
            if c.reply_has and not re.search(c.reply_has, _norm(reply)):
                problems.append(f"reply lacks /{c.reply_has}/")
            if c.reply_lacks and re.search(c.reply_lacks, _norm(reply)):
                problems.append(f"reply has /{c.reply_lacks}/")
            verdict = "pass" if not problems else "FAIL"
            results.append((c, verdict, called, reply, took))
            _line(i, c, verdict, took, ", ".join(problems) or "tools: " + (", ".join(called) or "none"))
            if verbose or verdict == "FAIL":
                print(f"       reply: {reply[:160]!r}")
            if "mute_microphone" in called:
                _send(sock, {"cmd": "unmute"}, 5)
        if not only or any(o.lower() in "tool router" for o in only):
            _router_check(sock, cfg, results)
        if not only or any(o.lower() in "model switch" for o in only):
            from .supervisor import supervisor_pid
            if supervisor_pid() or RUNTIME_DIR.joinpath("daemon.pid").exists():
                # Switching unloads models from the Ollama that the live Nova is using too;
                # doing that under it makes both thrash. Prove switching with Nova stopped.
                c = Case("model switch")
                results.append((c, "skip", [], "", 0.0))
                _line(0, c, "skip", 0.0, "live Nova shares Ollama - run `ai stop && ai test 'model switch'` for the switch proof")
            else:
                _model_switch_check(sock, cfg, results)
    finally:
        _send(sock, {"cmd": "quit"}, 5)
        _cleanup(proc, (sink, mic), scratch)

    n = len([r for r in results if r[1] != "skip"])
    passed = len([r for r in results if r[1] == "pass"])
    failed = [r for r in results if r[1] == "FAIL"]
    total_t = sum(r[4] for r in results)
    print(f"\n{passed}/{n} passed, {len(failed)} failed, {len(results) - n} skipped, {total_t:.0f}s")
    report = Path.home() / "AI" / "companion" / "logs" / f"selftest-{dt.datetime.now():%Y%m%d-%H%M}.txt"
    report.parent.mkdir(exist_ok=True)
    with open(report, "w") as f:
        for c, v, called, reply, took in results:
            f.write(f"[{v:4}] {took:5.1f}s  {c.say}\n       tools: {called}\n       reply: {reply[:300]}\n\n")
    print(f"report: {report}")
    return 0 if not failed else 1


def _model_switch_check(sock, cfg, results):
    """Task-1 proof: the model Ollama REPORTS generating with (done.model) and
    the set Ollama has LOADED (/api/ps) must follow a switch - and switch back.
    An internal variable saying 'model changed' is not evidence; the server is."""
    import httpx
    def ps():
        try:
            return {m["name"] for m in httpx.get(f"{cfg.ollama}/api/ps", timeout=5).json().get("models", [])}
        except Exception:
            return set()
    def ask(text):
        r = _send(sock, {"cmd": "ask", "text": text}) or {}
        return r.get("model_used", ""), r.get("reply", "")
    installed = _send(sock, {"cmd": "status"}, 5) and [m for m in __import__("companion.llm", fromlist=["Ollama"]).Ollama(cfg.ollama, cfg.model).installed()
                                                       if m["tools"] and not m["embedding"]]
    start = cfg.model
    others = [m["name"] for m in installed if m["name"] != start]
    if not others:
        results.append((Case("model switch"), "skip", [], "", 0.0)); _line(0, Case("model switch"), "skip", 0.0, "only one tool-capable model installed"); return
    target = sorted(others, key=lambda n: next(m["size_gb"] for m in installed if m["name"] == n))[0]   # smallest = quickest to load
    steps = []
    t0 = time.time()
    used0, _ = ask("Reply with the single word ready.")
    steps.append(("baseline inference uses the starting model", used0 == start, f"reported {used0!r}, expected {start!r}"))
    r = _send(sock, {"cmd": "set_model", "name": target}, 300) or {}
    steps.append(("set_model accepted", r.get("model") == target, str(r.get("result", r))[:80]))
    used1, reply1 = ask("Reply with the single word ready.")
    steps.append(("fresh request generated by the NEW model (Ollama done.model)", used1 == target, f"reported {used1!r}"))
    loaded = ps()
    steps.append(("new model loaded, old model unloaded (/api/ps)", target in loaded and start not in loaded, f"loaded={sorted(loaded)}"))
    r = _send(sock, {"cmd": "set_model", "name": start}, 300) or {}
    used2, _ = ask("Reply with the single word ready.")
    steps.append(("switched back: request generated by the original model", used2 == start and r.get("model") == start, f"reported {used2!r}"))
    took = time.time() - t0
    ok = all(p for _, p, _ in steps)
    c = Case(f"model switch {start} -> {target} -> {start}")
    results.append((c, "pass" if ok else "FAIL", [], "; ".join(f"{n}: {'ok' if p else 'FAIL (' + d + ')'}" for n, p, d in steps), took))
    _line(0, c, "pass" if ok else "FAIL", took, "" if ok else "; ".join(f"{n} - {d}" for n, p, d in steps if not p))
    if not ok:
        for n, p, d in steps:
            print(f"       {'ok  ' if p else 'FAIL'} {n}  ({d})")


def _router_check(sock, cfg, results):
    """Task-2 proof: the router answers strict JSON from the SMALL model
    (Ollama's done.model), picks a sensible tool, and 'none' for small talk."""
    if not cfg.router_enabled:
        c = Case("tool router"); results.append((c, "skip", [], "", 0.0)); _line(0, c, "skip", 0.0, "router disabled"); return
    steps = []
    t0 = time.time()
    for text, want in (("Remind me in 10 minutes to drink water.", {"set_reminder"}),
                       ("Find my morning report.", {"find_files", "read_file"}),   # read_file auto-locates when the path is already active
                       ("How's your day going?", {"none"})):
        r = _send(sock, {"cmd": "ask", "text": text}) or {}
        rt = r.get("router") or {}
        okj = not rt.get("error") and isinstance(rt.get("confidence"), (int, float))
        steps.append((f"valid JSON for {text[:28]!r}", okj, str(rt)[:100]))
        steps.append((f"routing inference by the small model", rt.get("model") == cfg.router_model,
                      f"reported {rt.get('model')!r}, expected {cfg.router_model!r}"))
        steps.append((f"chose {'/'.join(want)}", rt.get("tool") in want, f"chose {rt.get('tool')!r} conf {rt.get('confidence')}"))
        steps.append((f"reasoning model still answered", r.get("model_used") == cfg.model or (rt.get("tool") == "none" and bool(r.get("reply"))),
                      f"reply model {r.get('model_used')!r}"))
    took = time.time() - t0
    ok = all(p for _, p, _ in steps)
    c = Case(f"tool router ({cfg.router_model}) chooses tools; reasoning ({cfg.model}) answers")
    results.append((c, "pass" if ok else "FAIL", [], "; ".join(f"{n}: {'ok' if p else 'FAIL (' + d + ')'}" for n, p, d in steps), took))
    _line(0, c, "pass" if ok else "FAIL", took, "" if ok else "; ".join(f"{n} - {d}" for n, p, d in steps if not p)[:200])


def _line(i, c, verdict, took, note):
    mark = {"pass": "ok  ", "FAIL": "FAIL", "skip": "skip"}[verdict]
    print(f"  [{mark}] {took:4.1f}s  {c.say[:58]:58} {note}")


def _cleanup(proc, sinks, scratch):
    try:
        proc.wait(timeout=60)
    except Exception:
        proc.kill()
    for sink in sinks:
        if sink.isdigit():
            _pactl("unload-module", sink)
    for p in (scratch, Path(str(scratch).replace(".sqlite3", "-state.md")), Path(str(scratch).replace(".sqlite3", "-config.json")), Path(str(scratch).replace(".sqlite3", "-shortcuts.json"))):
        try:
            p.unlink()
        except OSError:
            pass
    import shutil
    shutil.rmtree(str(scratch).replace(".sqlite3", "-run"), ignore_errors=True)
    try:
        PHYSICS.unlink(); FIXTURES.rmdir()
    except OSError:
        pass
