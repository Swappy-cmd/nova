"""companion - command line.

  companion start            load everything and start listening (background)
  companion stop             stop and unload everything
  companion status
  companion talk             run in the foreground with logs (Ctrl-C to stop)
  companion mute | unmute | toggle
  companion say "text"       speak
  companion ask "text"       text conversation (prints the reply; the reply is also spoken)
  companion chat [-c]        live transcript of what Nova hears/says, and type to talk (-c: show previous conversation)
  companion model [NAME]     list installed models / switch Nova's brain
  companion shortcut [add|remove|run]   voice shortcuts: phrase -> actions, no model involved
  companion partner browser|start "goal"|status|stop|resume|ask "q"   work with ChatGPT automatically
  companion chatgpt [status|browser|login|ask "q"|show [N]|check]   Nova's own ChatGPT window (logged in, verified)
  companion secret set|clear|status chatgpt   store the ChatGPT password in the GNOME keyring (never in files)
  companion remember "fact"
  companion recall "query"
  companion facts            list memory
  companion forget ID
  companion state [add|remove SECTION text | clear]   current state (what you're working on)
  companion flag ["note"]    record the last exchange as a failure (-> logs/flagged.md, becomes a test)
  companion reminders
  companion remind "when" "text"
  companion test [-v] [words]   routing self-test: 30 real requests, checks which tools ran
  companion mic [N | test]   list / choose microphones, or hear yourself through Nova's ears
  companion settings         interactive settings menu
  companion hotkeys install|remove|show
  companion config [key value]
  companion config save-default | reset     snapshot your settings / go back to them
"""
from __future__ import annotations

import datetime as dt
import json
import os
import socket
import re
import subprocess
import sys
import time
from pathlib import Path

from . import __version__
from .config import Config, CONFIG_FILE, DB, LOGFILE, PIDFILE, SOCKET, ensure_dirs


def _send(req: dict, timeout: float = 600.0):
    if not SOCKET.exists():
        return None
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(str(SOCKET))
    except OSError:
        return None
    with s:
        f = s.makefile("rwb")
        f.write((json.dumps(req) + "\n").encode()); f.flush()
        line = f.readline()
    return json.loads(line) if line else None


def _running_pid() -> int:
    try:
        pid = int(PIDFILE.read_text().strip())
    except (OSError, ValueError):
        return 0
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            if b"companion" in f.read():
                return pid
    except OSError:
        pass
    return 0


def cmd_start(args):
    from .supervisor import supervisor_pid, worker_root, version_of
    if _running_pid() and _send({"cmd": "status"}, 5):
        print("already running"); return 0
    ensure_dirs()
    env = dict(os.environ)
    log = open(LOGFILE, "ab")
    if "--no-supervisor" in args:
        p = subprocess.Popen([sys.executable, "-m", "companion", "_daemon"], stdout=log, stderr=log,
                             stdin=subprocess.DEVNULL, start_new_session=True, env=env)
    else:
        if supervisor_pid():
            print("supervisor already running; asking it to restart the worker"); 
            from .supervisor import send_command; send_command("restart")
        else:
            p = subprocess.Popen([sys.executable, "-m", "companion", "_supervisor"], stdout=log, stderr=log,
                                 stdin=subprocess.DEVNULL, start_new_session=True, env=env)
    print(f"starting Nova {version_of(worker_root())} - loading speech models...")
    for _ in range(600):
        time.sleep(0.5)
        st = _send({"cmd": "status"}, 5)
        if st:
            print(f"ready: {'muted' if st['muted'] else 'listening'} · model {st['model']} · voice {st['voice']}")
            print(f"log: {LOGFILE}")
            return 0
        if p.poll() is not None:
            print("daemon exited during start; last log lines:")
            os.system(f"tail -n 20 {LOGFILE}")
            return 1
    print("timed out waiting for the daemon"); return 1


def cmd_stop(args):
    from .supervisor import supervisor_pid, send_command
    sp = supervisor_pid()
    pid = _running_pid()
    if sp:
        send_command("stop")
        for _ in range(120):
            if not Path(f"/proc/{sp}").exists():
                print("stopped; models unloaded"); return 0
            time.sleep(0.5)
        print("supervisor did not stop in time; killing"); os.kill(sp, 9)
        if pid: os.kill(pid, 9)
        return 1
    if not pid:
        print("not running"); return 0
    _send({"cmd": "quit"}, 5)
    for _ in range(120):
        if not Path(f"/proc/{pid}").exists():
            print("stopped; models unloaded"); return 0
        time.sleep(0.5)
    print("did not stop in time; killing"); os.kill(pid, 9); return 1


def cmd_status(args):
    st = _send({"cmd": "status"}, 5)
    if not st:
        print("not running"); return 1
    for k in ("state", "muted", "speaking", "resting", "hold", "idle_s", "model", "model_used", "voice", "listen_mode", "echo_cancel", "control",
              "uptime_s", "history_turns"):
        print(f"{k:14} {st.get(k)}")
    print(f"{'memory':14} {st.get('memory')}")
    return 0


def cmd_daemon(args):
    from .daemon import Daemon, setup_logging
    setup_logging(to_stdout=("--fg" in args))
    Daemon().run_forever(); return 0


def cmd_talk(args):
    if _running_pid():
        print("already running in the background; use `companion stop` first"); return 1
    return cmd_daemon(["--fg"])


def _simple(cmd):
    def run(args):
        r = _send({"cmd": cmd, "text": " ".join(args)})
        if r is None:
            print("not running (companion start)"); return 1
        if cmd == "ask":
            print(r.get("reply") or r.get("error") or "")
        else:
            print(json.dumps({k: v for k, v in r.items() if k != "ok"}) if len(r) > 1 else "ok")
        return 0 if r.get("ok") else 1
    return run


def _memory():
    cfg = Config.load()
    from .memory import Memory
    return Memory(DB, cfg.ollama, cfg.embed_model)


def cmd_remember(args):
    r = _send({"cmd": "remember", "text": " ".join(args)}, 60)
    if r is None:
        fid, new = _memory().remember(" ".join(args)); r = {"id": fid, "new": new}
    print(f"{'saved' if r.get('new') else 'already known'} (id {r.get('id')})"); return 0


def cmd_recall(args):
    for h in _memory().recall(" ".join(args), 8):
        print(f"[{h['id']}] {h['score']:.2f}  {h['text']}")
    return 0


def cmd_facts(args):
    for r in _memory().all_facts():
        print(f"[{r['id']}] {dt.datetime.fromtimestamp(r['created']):%d %b} {r['kind']:10} {r['text']}")
    return 0


def cmd_forget(args):
    print("forgotten" if _memory().forget(int(args[0])) else "no such fact"); return 0


def cmd_reminders(args):
    for r in _memory().pending_reminders():
        print(f"[{r['id']}] {dt.datetime.fromtimestamp(r['due']):%a %d %b %H:%M}  {r['text']}")
    return 0


def cmd_remind(args):
    from .tools import parse_when
    when, text = args[0], " ".join(args[1:])
    due = parse_when(when)
    rid = _memory().add_reminder(due.timestamp(), text)
    print(f"reminder {rid} at {due:%a %d %b %H:%M}: {text}"); return 0


_CHAT_RX = None


def _chat_format(line: str):
    """One daemon log line -> a transcript line, or None."""
    import re, json
    global _CHAT_RX
    if _CHAT_RX is None:
        _CHAT_RX = re.compile(r"^(\S+ \S+?),\d+ companion\.(\w+) \w+ (.*)$")
    m = _CHAT_RX.match(line.rstrip())
    if not m:
        return None
    ts, mod, msg = m.group(1)[11:16], m.group(2), m.group(3)
    C, G, Y, D, R, B, X = "\033[1;36m", "\033[1;32m", "\033[1;33m", "\033[2m", "\033[1;31m", "\033[1;34m", "\033[0m"
    if msg.startswith("heard ("):
        return f"{C}{ts} You  {X} {msg.split('): ', 1)[-1]}"
    if msg.startswith("typed: "):
        return f"{C}{ts} You  {X} {msg[7:]}  {D}(typed){X}"
    if msg.startswith("said: "):
        return f"{G}{ts} Nova {X} {msg[6:]}"
    if msg.startswith("announce: "):
        return f"{G}{ts} Nova {X} {msg[10:]}"
    if msg.startswith("reminder: "):
        return f"{Y}{ts} Reminder{X} {msg[10:]}"
    if msg == "phase: thinking":
        return f"{D}{ts}      ⋯ thinking{X}"
    if msg == "phase: speaking":
        return f"{D}{ts}      ▶ speaking{X}"
    if msg.startswith("phase: done"):
        return f"{D}{ts}      ✓ {msg[7:]}{X}"
    if msg.startswith("phase: chatgpt") or msg.startswith("phase: partner"):
        return f"{B}{ts}      ⇄ {msg[7:]}{X}"
    if msg.startswith("tool ") and " -> " in msg:
        name, result = msg[5:].split(" -> ", 1)
        return f"{D}{ts}        ↳ {result[:120]}{X}"
    if msg.startswith("tool "):
        call = msg[5:]
        name, _, args = call.partition("(")
        args = args.rstrip(")")
        try:
            a = json.loads(args) if args else {}
            args = ", ".join(f"{k}={json.dumps(v)[:60]}" for k, v in a.items())
        except Exception:
            args = args[:100]
        return f"{B}{ts}      ⚙ {name}{X}{D}({args}){X}"
    if msg.startswith("request implies"):
        return f"{Y}{ts}      ⚠ {msg}{X}"
    if msg.startswith("dropped low-confidence"):
        return f"{D}{ts}      · ignored (probably noise): {msg.split(': ', 1)[-1][:60]}{X}"
    if msg.startswith("ignored noise while speaking"):
        return f"{D}{ts}      · ignored noise while speaking{X}"
    if msg.startswith("barge-in"):
        return f"{Y}{ts}      ⏹ interrupted by you{X}"
    if msg.startswith("stop word"):
        return f"{Y}{ts}      ⏹ stop{X}"
    if msg.startswith("on hold until"):
        return f"{Y}{ts}      ⏸ on hold - say 'Nova, ...' to continue{X}"
    if msg.startswith("on hold, ignored"):
        return f"{D}{ts}      · (on hold) {msg.split(': ', 1)[-1][:70]}{X}"
    if msg.startswith("hold released"):
        return f"{Y}{ts}      ▶ listening again{X}"
    if msg.startswith("flagged"):
        return f"{R}{ts}      ⚑ flagged for the test suite{X}"
    if msg.startswith(("microphone ", "idle for", "awake", "waking", "ready in", "shutting down", "screen feed", "learned:")):
        return f"{D}{ts}      · {msg[:100]}{X}"
    if mod == "tools" and "failed" in msg:
        return f"{R}{ts}      ✗ {msg[:120]}{X}"
    return None


def cmd_chat(args):
    """Live transcript of what Nova hears and says; type to talk to it."""
    import threading
    print("Nova chat - live transcript. Type a message and press Enter to talk; Ctrl-C to leave.")
    print("(Nova keeps running when you leave; this is only a window onto it.  ai chat -c  shows the previous conversation first.)\n")
    if not _send({"cmd": "status"}, 5):
        print("Nova is not running - start it with: ai start"); return 1
    if "-c" in args or "--continue" in args:
        # the previous conversation: everything since the last "ready in" line before the current run
        try:
            with open(LOGFILE, "r", errors="replace") as f:
                lines = f.readlines()[-3000:]
            starts = [i for i, l in enumerate(lines) if " ready in " in l]
            prev = lines[starts[-2]:starts[-1]] if len(starts) >= 2 else lines[:starts[-1]] if starts else lines
            shown = [x for x in (_chat_format(l) for l in prev) if x and ("You" in x or "Nova" in x or "Reminder" in x)]
            for l in shown[-40:]:
                print(l)
            print("\033[2m---- previous conversation above · live below ----\033[0m")
        except OSError:
            pass

    def follow():
        with open(LOGFILE, "r", errors="replace") as f:
            f.seek(0, 2)
            while True:
                line = f.readline()
                if not line:
                    time.sleep(0.25); continue
                out = _chat_format(line)
                if out:
                    print("\r" + out + "\n> ", end="", flush=True)

    threading.Thread(target=follow, daemon=True).start()
    try:
        while True:
            text = input("> ").strip()
            if not text:
                continue
            r = _send({"cmd": "ask", "text": text})
            if r is None:
                print("Nova is not running"); return 1
    except (KeyboardInterrupt, EOFError):
        print("\nbye (Nova still running)"); return 0


def cmd_estop(args):
    """Emergency stop: graceful request to the worker (1 s), then the supervisor kills it regardless."""
    import threading
    from .supervisor import supervisor_pid, send_command
    t = threading.Thread(target=lambda: _send({"cmd": "stop_automation"}, 1), daemon=True); t.start(); t.join(1.2)
    if supervisor_pid():
        send_command("estop"); print("emergency stop sent to the supervisor (worker killed, restarting idle)")
    else:
        pid = _running_pid()
        if pid:
            os.kill(pid, 9); print("worker killed (no supervisor running)")
        else:
            print("nothing running")
    subprocess.Popen(["notify-send", "-a", "Nova", "-u", "critical", "EMERGENCY STOP"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return 0


def cmd_mic(args):
    """ai mic            list microphones
       ai mic 2          use microphone 2 (also sets the system default)
       ai mic test [s]   record s seconds through Nova's processed chain, play it back, show level + transcript"""
    from .audio import list_mics, set_default_mic, set_mic_volume
    mics = list_mics()
    if args and args[0] == "test":
        secs = float(args[1]) if len(args) > 1 else 5.0
        if not _send({"cmd": "status"}, 5):
            print("Nova must be running for the mic test (ai start)"); return 1
        print(f"Recording {secs:.0f} s from Nova's processed mic - say a sentence ...", flush=True)
        r = _send({"cmd": "mictest", "seconds": secs}, 120) or {}
        if not r.get("ok"):
            print("test failed:", r.get("error")); return 1
        peak, rms = r["peak"], r["rms"]
        level = "too quiet - raise the mic volume" if peak < 0.05 else "quiet" if peak < 0.15 else "good" if peak < 0.9 else "clipping - lower the mic volume"
        print(f"level: peak {peak:.2f}, rms {rms:.3f}  -> {level}")
        print(f"heard: {r['text']!r}  (no-speech {r['no_speech']}, logprob {r['logprob']})")
        print("playing it back now ...")
        return 0
    if args and args[0].isdigit():
        i = int(args[0]) - 1
        if not 0 <= i < len(mics):
            print("no such microphone"); return 1
        m = mics[i]
        set_default_mic(m["name"])
        cfg = Config.load(); cfg.mic = m["name"]; cfg.save()
        if m["volume"] < 50:
            set_mic_volume(m["name"], 75); print(f"raised its volume from {m['volume']}% to 75%")
        print(f"using: {m['friendly']}   (restart Nova to apply:  ai stop && ai start)"); return 0
    cfg = Config.load()
    for i, m in enumerate(mics, 1):
        flags = []
        if m.get("default"): flags.append("system default")
        if cfg.mic == m["name"]: flags.append("Nova's choice")
        if m.get("muted"): flags.append("MUTED")
        if not m.get("available", True): flags.append("nothing plugged in")
        print(f"  {i}. {m['friendly']:32} vol {m['volume']:3}%  {'· ' + ', '.join(flags) if flags else ''}")
    print(f"\nNova uses: {'the system default' if cfg.mic in ('', 'auto') else cfg.mic}")
    print("pick one:  ai mic 1      hear yourself:  ai mic test")
    return 0


def cmd_shortcut(args):
    """ai shortcut                      list
       ai shortcut add "phrase" "action; action"
       ai shortcut remove "phrase"
       ai shortcut run "phrase"         run one now"""
    from .macros import Macros
    m = Macros()
    if not args or args[0] == "list":
        for p, a in m.listing():
            print(f"  '{p}'  ->  {' ; '.join(a)}")
        print("\nadd:  ai shortcut add \"hands off keyboard\" \"control off; say Hands off.\"")
        print("actions: press KEYS · type TEXT · say TEXT · control on|off · mute · unmute · open APP · config KEY VALUE · ask TEXT · wait S")
        return 0
    if args[0] == "add" and len(args) >= 3:
        print(m.add(args[1], [a.strip() for a in args[2].split(";") if a.strip()])); return 0
    if args[0] == "remove" and len(args) >= 2:
        print("removed" if m.remove(args[1]) else "no such shortcut"); return 0
    if args[0] == "run" and len(args) >= 2:
        hit = m.match(args[1])
        if not hit:
            print("no such shortcut"); return 1
        r = _send({"cmd": "shortcut", "actions": hit[1]}, 60)
        print(r.get("result") if r else "Nova is not running"); return 0
    print(cmd_shortcut.__doc__); return 2


def cmd_partner(args):
    """ai partner browser            (re)start Brave with the debugging port Nova needs
       ai partner start "goal"       work on a goal with ChatGPT until it says NOVA-DONE
       ai partner status | stop | resume
       ai partner ask "question"     one question, prints the full reply"""
    sub = args[0] if args else "status"
    if sub == "browser":
        return cmd_chatgpt(["browser"])
    if sub == "start" and len(args) >= 2:
        r = _send({"cmd": "partner", "sub": "start", "goal": " ".join(args[1:])}, 30)
    elif sub == "ask" and len(args) >= 2:
        print("asking ChatGPT ...", flush=True)
        r = _send({"cmd": "partner", "sub": "ask", "text": " ".join(args[1:])}, 900)
        if r and r.get("ok"):
            print(r["reply"]); return 0
    elif sub in ("stop", "resume", "status"):
        r = _send({"cmd": "partner", "sub": sub}, 30)
    else:
        print(cmd_partner.__doc__); return 2
    if r is None:
        print("Nova is not running (ai start)"); return 1
    if sub == "status":
        for k in ("status", "running", "turn", "max_turns", "chatgpt_state", "goal", "conversation_url", "pause_reason", "error", "processed_count"):
            if k in r:
                print(f"  {k:16} {r[k]}")
        return 0
    print(r.get("result") or r.get("error")); return 0 if r.get("ok") else 1


def cmd_discord(args):
    """ai discord setup | pair | status"""
    from .config import Config
    sub = args[0] if args else "status"
    if sub == "setup":
        print("Nova on your phone through a private Discord bot.\n"
              "  1. https://discord.com/developers/applications -> New Application -> name it Nova\n"
              "  2. Bot tab -> Reset Token -> copy it. Turn ON 'Message Content Intent' (Privileged Gateway Intents).\n"
              "  3. OAuth2 tab -> URL Generator: scopes 'bot'; permissions: Send Messages, Read Message History,\n"
              "     Connect, Speak, Use Voice Activity -> open the URL -> add it to a private server of yours.\n")
        tok = input("Paste the bot token: ").strip()
        if not tok:
            print("nothing saved"); return 1
        cfg = Config.load(); cfg.discord_token = tok; cfg.save()
        print("saved. Now:  ai stop && ai start   then  ai discord pair")
        return 0
    if sub == "pair":
        r = _send({"cmd": "discord_pair"}, 30)
        if not r or not r.get("ok"):
            print((r or {}).get("error") or "Nova is not running (ai start)"); return 1
        print(f"Open Discord, DM the bot this code within 10 minutes:   {r['code']}\n"
              "After that only your account can talk to Nova. Join any voice channel in that server and Nova joins you.")
        return 0
    if sub == "unpair":
        cfg = Config.load(); cfg.discord_owner_id = ""; cfg.save(); print("unpaired (restart Nova)"); return 0
    r = _send({"cmd": "discord_status"}, 10) or {}
    if not r.get("ok"):
        cfg = Config.load()
        print("Nova not running. token: " + ("set" if cfg.discord_token else "not set (ai discord setup)")
              + f"   paired: {cfg.discord_owner_id or 'no'}"); return 0
    print(f"enabled: {r['enabled']}   connected: {r['connected']}   bot: {r.get('user')}\n"
          f"paired owner: {r['owner'] or 'no (ai discord pair)'}   in voice channel: {r['voice']}")
    return 0


def cmd_video(args):
    """ai video NOTES.md | - (paste, Ctrl-D to finish) | --clipboard   [--title "..."]"""
    import time as _t
    title = ""
    if "--title" in args:
        i = args.index("--title"); title = args[i + 1] if i + 1 < len(args) else ""; args = args[:i] + args[i + 2:]
    src = args[0] if args else "-"
    if src == "--clipboard":
        r = subprocess.run(["wl-paste", "-n"], capture_output=True, text=True)
        notes = r.stdout
    elif src == "-":
        print("Paste your notes, then press Ctrl-D on an empty line:")
        notes = sys.stdin.read()
    else:
        p = Path(src).expanduser()
        if not p.is_file():
            # a name, not a path: look where notes live, then the usual folders, newest first
            key = re.sub(r"\.(md|txt)$", "", src).lower().replace(" ", "-")
            roots = [Path.home() / "Documents" / "companion-notes", Path.home() / "Documents",
                     Path.home() / "Downloads", Path.home() / "Desktop", Path.home()]
            hits = []
            for root in roots:
                if root.is_dir():
                    hits += [f for f in root.rglob("*") if f.suffix.lower() in (".md", ".txt")
                             and key in f.stem.lower().replace(" ", "-") and "/." not in str(f) and "/AI/" not in str(f)]
                if hits:
                    break
            hits = sorted(set(hits), key=lambda f: f.stat().st_mtime, reverse=True)
            if not hits:
                print(f"no file called {src!r} and nothing matching it in Documents, Downloads or Desktop"); return 1
            if len(hits) > 1:
                print(f"{len(hits)} matches - using the newest:")
                for f in hits[:6]:
                    print(f"  {f}")
            p = hits[0]
            print(f"using {p}")
        notes = p.read_text(errors="replace")
        title = title or re.sub(r"^\d{4}-\d{2}-\d{2}-", "", p.stem).replace("-", " ").replace("_", " ")
    if len(notes.strip()) < 40:
        print("the notes are too short to animate (give at least a paragraph)"); return 1
    print(f"{len(notes)} characters" + (f", title: {title}" if title else ""))
    r = _send({"cmd": "video", "notes": notes, "title": title}, 30)
    if r is not None:
        # Nova is running: it parks its models, renders, and speaks when done; we follow along here
        if not r.get("ok"):
            print(r.get("error", r)); return 1
        print(r["result"]); last = ""
        while True:
            _t.sleep(4)
            st = _send({"cmd": "video_status"}, 10) or {}
            if st.get("stage") and st["stage"] != last:
                last = st["stage"]; print(f"  [{st.get('seconds', 0):4d} s] {last}")
            if not st.get("busy"):
                out = st.get("last") or ""
                print(out if out.startswith("/") else f"failed: {out}"); return 0 if out.startswith("/") else 1
    # Nova is not running: drive the pipeline directly
    from . import videos
    cfg = Config.load(); t0 = _t.time()
    try:
        out = videos.make(notes, title, cfg.video_model, cfg.voice,
                          progress=lambda s: print(f"  [{int(_t.time() - t0):4d} s] {s}"))
    except Exception as exc:
        print(f"failed: {exc}"); return 1
    print(out); return 0


def cmd_camera(args):
    """ai camera list | add NAME URL | remove NAME | test NAME [question] | login | name OLD NEW |
       move [NAME] left|right|up|down [steps] | night-vision NAME on|off | sleep|privacy|audio|auto-track|motion-alerts NAME on|off |
       siren NAME [stop] | events NAME | status NAME"""
    cfg = Config.load()
    sub = args[0] if args else "list"
    cams = dict(cfg.cameras or {})
    if sub == "add" and len(args) >= 3:
        cams[args[1].lower()] = args[2]; cfg.cameras = cams; cfg.save()
        print(f"camera '{args[1].lower()}' saved ({CONFIG_FILE}). Restart Nova to use it:  ai stop && ai start"); return 0
    if sub == "remove" and len(args) >= 2:
        if cams.pop(args[1].lower(), None) is None:
            print("no such camera"); return 1
        cfg.cameras = cams; cfg.save(); print("removed (restart Nova)"); return 0
    if sub == "login":
        from . import cameras
        import getpass
        print("EZVIZ account (the app login) - for pan/tilt, night vision, siren, motion events. Stored in "
              f"{CONFIG_FILE} only.")
        acct = input("EZVIZ email or phone: ").strip()
        pw = getpass.getpass("EZVIZ password: ")
        if not (acct and pw):
            print("nothing saved"); return 1
        try:
            api, found = cameras.discover(acct, pw, cfg.ezviz_region or "apiieu.ezvizlife.com")
        except Exception as exc:
            print(f"login failed: {exc}"); return 1
        cfg.ezviz_account, cfg.ezviz_password, cfg.ezviz_region = acct, pw, api
        serials = dict(cfg.camera_serials or {})
        for serial, (name, model, online) in found.items():
            key = (name or serial).strip().lower().replace(" ", "-")
            serials.setdefault(key, serial)
            print(f"  {key:14s} {model:10s} {serial}  {'online' if online else 'offline'}")
        cfg.camera_serials = serials; cfg.save()
        print("saved. Names above are what you say ('move the room camera left'). Rename: ai camera name OLD NEW. "
              "Restart Nova:  ai stop && ai start")
        return 0
    if sub == "name" and len(args) >= 3:
        old_, new_ = args[1].lower(), args[2].lower()
        cams, serials = dict(cfg.cameras or {}), dict(cfg.camera_serials or {})
        moved = False
        if old_ in cams: cams[new_] = cams.pop(old_); moved = True
        if old_ in serials: serials[new_] = serials.pop(old_); moved = True
        if not moved:
            print("no such camera"); return 1
        cfg.cameras, cfg.camera_serials = cams, serials; cfg.save(); print(f"renamed {old_} -> {new_} (restart Nova)"); return 0
    if sub in ("scan", "point", "point-at", "tidy", "tidy-check", "home", "set-home"):
        # these need the vision model: go through the running daemon
        arg = " ".join(args[1:])
        text = {"scan": f"Scan the room with the camera{' and save it as the tidy baseline' if 'baseline' in arg else ''}.",
                "point": f"Point the camera at {arg}.", "point-at": f"Point the camera at {arg}.",
                "tidy": "Check the camera: is the room tidy or messy, what is out of place?", "tidy-check": "Check the camera: is the room tidy or messy, what is out of place?",
                "home": "Move the camera to its home position.", "set-home": "Set the camera's current position as home."}[sub]
        r = _send({"cmd": "ask", "text": text}, 600)
        if not r:
            print("Nova is not running (ai start)"); return 1
        print(r.get("reply", r)); return 0
    if sub in ("move", "night-vision", "night_vision", "sleep", "privacy", "audio", "auto-track", "auto_track",
               "motion-alerts", "motion_alerts", "siren", "events", "status") and len(args) >= 1:
        from .cameras import Ezviz
        action = sub.replace("-", "_")
        cam = args[1] if len(args) >= 2 and action != "move" else ""
        value = args[2] if len(args) >= 3 else ""
        if action == "move":            # ai camera move [NAME] left|right|up|down [steps]
            rest = args[1:]
            if rest and rest[0].lower() in ("left", "right", "up", "down"):
                cam, value, steps = "", rest[0], int(rest[1]) if len(rest) > 1 else 1
            else:
                cam, value, steps = (rest[0] if rest else ""), (rest[1] if len(rest) > 1 else ""), int(rest[2]) if len(rest) > 2 else 1
            print(Ezviz(cfg).control("move", cam, value, steps)); return 0
        print(Ezviz(cfg).control(action, cam, value)); return 0
    if sub == "test" and len(args) >= 2:
        q = " ".join(args[2:]) or "Describe what you see. Is anyone there?"
        r = _send({"cmd": "ask", "text": f"Look at the {args[1]} camera and answer: {q}"}, 300)
        if not r:
            print("Nova is not running (ai start)"); return 1
        print(r.get("reply", r)); print("tools:", ", ".join(t["name"] for t in r.get("tools", []))); return 0
    if not cams:
        print("no cameras.  ai camera add flat 'rtsp://admin:CODE@192.168.1.2:554/h264/ch1/main/av_stream'"); return 0
    for k, v in cams.items():
        host = v.split("@")[-1].split("/")[0]
        print(f"  {k:12s} {host}")
    return 0


def cmd_update(args):
    """ai update begin | test | apply | rollback | list"""
    from . import update
    sub = args[0] if args else "list"
    try:
        if sub == "begin":
            print(update.begin())
        elif sub == "test":
            print(update.test())
        elif sub == "apply":
            print(update.listing())
            if input("Create a new version and switch Nova to it? Type YES: ").strip() != "YES":
                print("not applied"); return 1
            print(update.apply(" ".join(args[1:])))
        elif sub == "rollback":
            if input("Roll back to the previous version? Type YES: ").strip() != "YES":
                print("not rolled back"); return 1
            print(update.rollback())
        else:
            print(update.listing())
    except Exception as exc:
        print("error:", exc); return 1
    return 0


def cmd_model(args):
    """ai model            list installed models (tools/vision, size, current)
       ai model NAME       switch Nova to NAME (restart if running)"""
    from .llm import Ollama
    cfg = Config.load()
    models = [m for m in Ollama(cfg.ollama, cfg.model).installed() if not m["embedding"]]
    if args:
        want = args[0]
        match = next((m for m in models if m["name"] == want), None) or next((m for m in models if want.lower() in m["name"].lower()), None)
        if not match:
            print("no such model. installed:", ", ".join(m["name"] for m in models)); return 1
        if not match["tools"]:
            print(f"{match['name']} cannot use tools - Nova needs that"); return 1
        cfg.model = match["name"]
        if not match["vision"]:
            cfg.vision_model = "qwen3.5:9b"; print("(no vision in that model - screen looks will use qwen3.5:9b)")
        else:
            cfg.vision_model = ""
        cfg.save(); print(f"model = {cfg.model}")
        r = _send({"cmd": "set_model", "name": cfg.model}, 120)
        print(r.get("result") if r else "Nova is not running; it will use this model at the next start")
        return 0
    for m in sorted(models, key=lambda m: m["size_gb"]):
        cur = "  <- current" if m["name"] == cfg.model else ""
        print(f"  {m['name']:38} {m['size_gb']:5.1f} GB  {'tools' if m['tools'] else '     '}  {'vision' if m['vision'] else '      '}{cur}")
    print("\nswitch:  ai model qwen3.8:27b     (or say: 'switch to the smarter model')")
    return 0


VOICES = [
    ("af_heart",   "American female, warm, clear (default)"),
    ("af_bella",   "American female, bright, expressive"),
    ("af_nicole",  "American female, soft, whispery"),
    ("af_sarah",   "American female, calm, even"),
    ("af_sky",     "American female, light, youthful"),
    ("af_alloy",   "American female, neutral"),
    ("af_aoede",   "American female, smooth"),
    ("af_jessica", "American female, energetic"),
    ("af_kore",    "American female, low, steady"),
    ("af_nova",    "American female, crisp"),
    ("af_river",   "American female, relaxed"),
    ("am_adam",    "American male, deep, calm"),
    ("am_michael", "American male, friendly"),
    ("am_echo",    "American male, clear, neutral"),
    ("am_eric",    "American male, mature"),
    ("am_fenrir",  "American male, strong"),
    ("am_liam",    "American male, young"),
    ("am_onyx",    "American male, deep, smooth"),
    ("am_puck",    "American male, playful"),
    ("bf_emma",    "British female, warm"),
    ("bf_isabella","British female, polished"),
    ("bf_alice",   "British female, soft"),
    ("bf_lily",    "British female, light"),
    ("bm_george",  "British male, mature"),
    ("bm_lewis",   "British male, clear"),
    ("bm_daniel",  "British male, calm"),
    ("bm_fable",   "British male, storyteller"),
]


def _pick(title, options, current=None, allow_custom=False, preview=None):
    """Show numbered options (value, description); return the chosen value or None.
    options may also contain ("__custom__", "type a value")."""
    print(f"\n  {title}")
    for i, (val, desc) in enumerate(options, 1):
        mark = "  <- current" if current is not None and str(val) == str(current) else ""
        print(f"    {i:2}. {str(val):22} {desc}{mark}")
    hint = "   number" + (", or a value" if allow_custom else "") + (", p<number> to preview" if preview else "") + ", Enter to keep> "
    while True:
        c = input(hint).strip()
        if not c:
            return None
        if preview and c.lower().startswith("p") and c[1:].isdigit() and 1 <= int(c[1:]) <= len(options):
            preview(options[int(c[1:]) - 1][0]); continue
        if c.isdigit() and 1 <= int(c) <= len(options):
            v = options[int(c) - 1][0]
            if v == "__custom__":
                c = input("   value> ").strip()
                return c or None
            return v
        if allow_custom:
            return c
        print("   pick a number")


def _preview_voice(voice):
    wav = Path.home() / "Music" / "companion-voices" / f"{voice}.wav"
    if not wav.exists():
        print("   (no sample rendered yet - run: ai voices)"); return
    print(f"   playing {voice} ...")
    subprocess.run(["paplay", str(wav)])


def _bool_opts(current):
    return [(True, "on"), (False, "off")], current


def cmd_settings(args):
    """Interactive settings menu: every choice shows its options."""
    from .audio import list_mics, set_default_mic, set_mic_volume
    from .llm import Ollama
    cfg = Config.load()
    changed = False
    section = None
    while True:
        mics = list_mics()
        mic_label = next((m["friendly"] for m in mics if m["name"] == cfg.mic), "system default" if cfg.mic in ("", "auto") else cfg.mic)
        vdesc = dict(VOICES).get(cfg.voice, "")
        items = [
            ("VOICE & SPEECH", None),
            ("Voice", f"{cfg.voice}  ({vdesc})"),
            ("Talking speed", f"{cfg.speed:g}"),
            ("Greeting on start", "on" if cfg.greet else "off"),
            ("HEARING", None),
            ("Microphone", mic_label),
            ("Noise suppression", "on" if cfg.noise_suppression else "off"),
            ("Auto gain (mic level)", "on" if cfg.auto_gain else "off"),
            ("Echo cancellation (hear you while talking)", "on" if cfg.echo_cancel else "off"),
            ("Listen mode", "always" if cfg.listen_mode == "always" else "only after 'Nova, ...'"),
            ("Mic sensitivity", f"{cfg.vad_threshold:g}"),
            ("Pause that ends a finished sentence", f"{cfg.silence_ms} ms"),
            ("Pause that ends an unfinished sentence", f"{cfg.max_pause_ms} ms"),
            ("Interrupt Nova by talking over it", ("on, after " + str(cfg.barge_in_ms) + " ms") if cfg.barge_in else "off"),
            ("Hear yourself (mic test)", ""),
            ("BRAIN", None),
            ("Model", cfg.model),
            ("Vision model (screen looks)", cfg.vision_model or "same as model"),
            ("Video-scene model", cfg.video_model or "Local AI default (27B)"),
            ("Reasoning mode (think)", "on" if cfg.think else "off"),
            ("Style / personality", cfg.style or "default"),
            ("Name", cfg.name),
            ("ABILITIES", None),
            ("Keyboard & mouse control", "on" if cfg.allow_control else "off"),
            ("Shell commands (confirmed)", "on" if cfg.allow_shell else "off"),
            ("Web search", "on" if cfg.web_search else "off"),
            ("RESOURCES", None),
            ("Unload GPU models after idle", f"{cfg.idle_unload_minutes:g} min"),
            ("Close screen feed after idle", f"{cfg.screen_feed_idle_s / 60:g} min"),
            ("Ollama keep-alive", cfg.keep_alive),
            ("Desktop notifications", "on" if cfg.notify else "off"),
            ("Keep screen awake while running", "on" if cfg.keep_awake else "off"),
            ("OTHER", None),
            ("Save these as my default", ""),
            ("Reset to my saved default", ""),
        ]
        # Two levels: categories first, then the items of one category with
        # their current values, then the options for one item.
        cats = []
        for label, val in items:
            if val is None:
                cats.append((label, []))
            else:
                cats[-1][1].append((label, val))
        if section is None:
            print("\nNova settings   (number to open · q to save & exit)")
            for i, (name, its) in enumerate(cats, 1):
                print(f"   {i}. {name.title():16} {', '.join(l.split(' (')[0].lower() for l, _ in its[:4])}{', ...' if len(its) > 4 else ''}")
            c = input("\n> ").strip().lower()
            if c in ("q", ""):
                break
            if c.isdigit() and 1 <= int(c) <= len(cats):
                section = int(c) - 1
            continue
        name, its = cats[section]
        print(f"\n  {name.title()}   (number to change · b back · q save & exit)")
        for i, (label, val) in enumerate(its, 1):
            v = str(val)
            if len(v) > 48:
                v = v[:45] + "..."
            print(f"   {i:2}. {label:44} {v}")
        c = input("\n> ").strip().lower()
        if c == "q":
            break
        if c in ("b", ""):
            section = None; continue
        if not c.isdigit() or not 1 <= int(c) <= len(its):
            continue
        label = its[int(c) - 1][0]
        v = None
        if label == "Voice":
            v = _pick("Voice  (p3 = play sample 3)", VOICES, cfg.voice, preview=_preview_voice)
            if v: cfg.voice = v; changed = True
        elif label == "Talking speed":
            v = _pick("Talking speed", [(0.85, "slow"), (0.95, "relaxed"), (1.0, "normal"), (1.05, "slightly brisk (default)"),
                                        (1.15, "brisk"), (1.3, "fast"), ("__custom__", "type a value 0.5-2.0")], cfg.speed)
            if v is not None:
                try: cfg.speed = max(0.5, min(2.0, float(v))); changed = True
                except ValueError: pass
        elif label == "Greeting on start":
            v = _pick("Greeting", [(True, "say 'Nova here' when started"), (False, "silent start")], cfg.greet)
            if v is not None: cfg.greet = v; changed = True
        elif label == "Microphone":
            opts = [(m["name"], f"{m['friendly']}  vol {m['volume']}%{' MUTED' if m.get('muted') else ''}") for m in mics] + [("auto", "system default (whatever GNOME uses)")]
            v = _pick("Microphone", opts, cfg.mic)
            if v:
                cfg.mic = v; changed = True
                if v != "auto":
                    set_default_mic(v)
                    m = next((m for m in mics if m["name"] == v), None)
                    if m and m["volume"] < 50: set_mic_volume(v, 75); print("   raised its volume to 75%")
        elif label == "Noise suppression":
            v = _pick("Noise suppression (WebRTC, in the processed mic chain)", [(True, "on - fans, keyboard, hum reduced"), (False, "off - raw mic")], cfg.noise_suppression)
            if v is not None: cfg.noise_suppression = v; changed = True
        elif label == "Auto gain (mic level)":
            v = _pick("Auto gain", [(True, "on - evens out your level"), (False, "off")], cfg.auto_gain)
            if v is not None: cfg.auto_gain = v; changed = True
        elif label.startswith("Echo cancellation"):
            v = _pick("Echo cancellation", [(True, "on - Nova can hear you over its own voice (needed to interrupt it)"), (False, "off - mic ignored while Nova speaks")], cfg.echo_cancel)
            if v is not None: cfg.echo_cancel = v; changed = True
        elif label == "Listen mode":
            v = _pick("Listen mode", [("always", "answer everything it hears while unmuted"), ("name", "only when you start with 'Nova, ...' (good with videos playing)")], cfg.listen_mode)
            if v: cfg.listen_mode = v; changed = True
        elif label == "Mic sensitivity":
            v = _pick("Mic sensitivity (voice detection threshold)", [(0.35, "sensitive - picks up quiet speech, more false triggers"), (0.45, "slightly sensitive"),
                                                                     (0.55, "balanced (default)"), (0.65, "strict"), (0.75, "very strict - only clear, close speech"), ("__custom__", "type 0.1-0.95")], cfg.vad_threshold)
            if v is not None:
                try: cfg.vad_threshold = max(0.1, min(0.95, float(v))); changed = True
                except ValueError: pass
        elif label.startswith("Pause that ends a finished"):
            v = _pick("Pause after a finished-sounding sentence", [(600, "snappy"), (900, "default"), (1200, "patient"), (1500, "very patient"), ("__custom__", "type ms")], cfg.silence_ms)
            if v is not None and str(v).isdigit(): cfg.silence_ms = int(v); changed = True
        elif label.startswith("Pause that ends an unfinished"):
            v = _pick("Pause after an unfinished-sounding sentence ('...and')", [(1500, "quick"), (2000, "default"), (3000, "patient"), (4000, "very patient"), ("__custom__", "type ms")], cfg.max_pause_ms)
            if v is not None and str(v).isdigit(): cfg.max_pause_ms = int(v); changed = True
        elif label.startswith("Interrupt Nova"):
            v = _pick("Interrupting", [("on", "on - talking over Nova stops it (real words only)"), ("off", "off - Nova always finishes; your words are handled after")], "on" if cfg.barge_in else "off")
            if v: cfg.barge_in = (v == "on"); changed = True
            if cfg.barge_in:
                d = _pick("How long you must be talking before it stops", [(500, "quick"), (800, "default"), (1200, "patient"), ("__custom__", "type ms")], cfg.barge_in_ms)
                if d is not None and str(d).isdigit(): cfg.barge_in_ms = int(d); changed = True
        elif label.startswith("Hear yourself"):
            cmd_mic(["test"])
        elif label == "Model":
            models = [m for m in Ollama(cfg.ollama, cfg.model).installed() if m["tools"] and not m["embedding"]]
            opts = [(m["name"], f"{m['size_gb']:.1f} GB{', vision' if m['vision'] else ''}{'  - fast' if m['size_gb'] < 8 else '  - smarter, slower to load' if m['size_gb'] > 15 else ''}") for m in sorted(models, key=lambda m: m["size_gb"])]
            v = _pick("Model (Nova's brain)", opts, cfg.model)
            if v:
                cfg.model = v; changed = True
                chosen = next(m for m in models if m["name"] == v)
                cfg.vision_model = "" if chosen["vision"] else "qwen3.5:9b"
        elif label.startswith("Vision model"):
            models = [m for m in Ollama(cfg.ollama, cfg.model).installed() if m["vision"]]
            v = _pick("Vision model (used for screen looks)", [("", "same as the main model")] + [(m["name"], f"{m['size_gb']:.1f} GB") for m in models], cfg.vision_model)
            if v is not None: cfg.vision_model = v; changed = True
        elif label.startswith("Video-scene model"):
            models = [m for m in Ollama(cfg.ollama, cfg.model).installed() if m["tools"] and not m["embedding"]]
            v = _pick("Model that writes study-video scenes", [("", "Local AI default (27B - best code)")] + [(m["name"], f"{m['size_gb']:.1f} GB") for m in models], cfg.video_model)
            if v is not None: cfg.video_model = v; changed = True
        elif label.startswith("Reasoning mode"):
            v = _pick("Reasoning mode", [(False, "off - fast replies (default)"), (True, "on - thinks before answering; slower, better on hard questions")], cfg.think)
            if v is not None: cfg.think = v; changed = True
        elif label.startswith("Style"):
            print(f"\n  current style: {cfg.style or '(default)'}")
            v = _pick("Style", [("", "default tone"), ("__custom__", "type instructions, e.g. 'casual, call me boss, short answers'")], cfg.style)
            if v is not None: cfg.style = v; changed = True
        elif label == "Name":
            v = input("   name> ").strip()
            if v: cfg.name = v; changed = True
        elif label.startswith("Keyboard & mouse"):
            v = _pick("Keyboard & mouse control", [(True, "on - Nova can click, type, scroll (freezes when you touch anything; Super+X stops)"), (False, "off")], cfg.allow_control)
            if v is not None: cfg.allow_control = v; changed = True
        elif label.startswith("Shell commands"):
            v = _pick("Shell commands", [(True, "on - each command is read back and needs your 'yes'"), (False, "off")], cfg.allow_shell)
            if v is not None: cfg.allow_shell = v; changed = True
        elif label == "Web search":
            v = _pick("Web search", [(True, "on (DuckDuckGo)"), (False, "off - fully offline")], cfg.web_search)
            if v is not None: cfg.web_search = v; changed = True
        elif label.startswith("Unload GPU models"):
            v = _pick("Unload GPU models after idle", [(0, "never"), (10, "10 min"), (20, "20 min (default)"), (45, "45 min"), (120, "2 hours"), ("__custom__", "type minutes")], cfg.idle_unload_minutes)
            if v is not None:
                try: cfg.idle_unload_minutes = float(v); changed = True
                except ValueError: pass
        elif label.startswith("Close screen feed"):
            v = _pick("Close the live screen feed after idle", [(5, "5 min"), (10, "10 min (default)"), (30, "30 min"), (0, "never")], cfg.screen_feed_idle_s / 60)
            if v is not None: cfg.screen_feed_idle_s = float(v) * 60 if v else 10**9; changed = True
        elif label.startswith("Ollama keep-alive"):
            v = _pick("How long Ollama keeps the model loaded between replies", [("5m", "5 min"), ("30m", "30 min (default)"), ("2h", "2 hours"), ("-1", "forever while Nova runs")], cfg.keep_alive)
            if v: cfg.keep_alive = v; changed = True
        elif label.startswith("Keep screen awake"):
            v = _pick("Keep the session awake while Nova runs", [(True, "on - no screen blank / idle suspend while Nova is up"), (False, "off - normal GNOME idle behaviour")], cfg.keep_awake)
            if v is not None: cfg.keep_awake = v; changed = True
        elif label.startswith("Desktop notifications"):
            v = _pick("Notifications", [(True, "on"), (False, "off")], cfg.notify)
            if v is not None: cfg.notify = v; changed = True
        elif label.startswith("Save these"):
            cfg.save(); cmd_config(["save-default"]); changed = False
        elif label.startswith("Reset to"):
            cmd_config(["reset"]); cfg = Config.load(); changed = False
    if changed:
        cfg.save(); print("saved.")
        if _send({"cmd": "status"}, 5):
            if input("restart Nova now to apply? [Y/n] ").strip().lower() in ("", "y", "yes"):
                cmd_stop([]); cmd_start([])
    return 0


def cmd_state(args):
    from .state import State, STATE_FILE
    st = State()
    if args and args[0] in ("add", "remove") and len(args) >= 3:
        print(getattr(st, args[0])(args[1], " ".join(args[2:]))); return 0
    if args and args[0] == "clear":
        for s in list(st.sections):
            st.replace(s, [])
        print("cleared"); return 0
    print(st.as_text(), end=""); print(f"\n({STATE_FILE})"); return 0


def cmd_hotkeys(args):
    from . import shortcuts
    launcher = str(Path(__file__).resolve().parent.parent / "companion-cli")
    sub = args[0] if args else "show"
    if sub == "install":
        for line in shortcuts.install(launcher):
            print(line)
    elif sub == "remove":
        print(f"removed {shortcuts.remove()} shortcuts")
    else:
        for line in shortcuts.show():
            print(line)
    return 0


def cmd_config(args):
    from .config import BACKUP_FILE
    from dataclasses import asdict
    cfg = Config.load()
    if args and args[0] in ("save-default", "backup"):
        BACKUP_FILE.write_text(json.dumps(asdict(cfg), indent=2) + "\n")
        print(f"saved current settings as your default ({BACKUP_FILE})"); return 0
    if args and args[0] == "reset":
        if BACKUP_FILE.exists():
            CONFIG_FILE.write_text(BACKUP_FILE.read_text()); print("settings restored from your saved default")
        else:
            Config().save(); print("no saved default - restored factory settings")
        print("(restart to apply:  ai stop && ai start)"); return 0
    if not args:
        print(json.dumps(cfg.__dict__, indent=2)); print(f"\n({CONFIG_FILE})"); return 0
    key = args[0]
    if not hasattr(cfg, key):
        print(f"unknown key {key}"); return 1
    if len(args) == 1:
        print(getattr(cfg, key)); return 0
    raw = " ".join(args[1:])
    cur = getattr(cfg, key)
    val = (raw.lower() in ("1", "true", "yes", "on")) if isinstance(cur, bool) else \
          type(cur)(raw) if isinstance(cur, (int, float)) else raw
    setattr(cfg, key, val); cfg.save()
    print(f"{key} = {val!r}  (restart to apply)"); return 0



def _gpt(launch=True):
    from .chatgpt import ChatGPT
    from .config import DATA_DIR
    cfg = Config.load()
    return ChatGPT(cdp_url=f"http://127.0.0.1:{cfg.chatgpt_port}", email=cfg.chatgpt_email, launch=launch,
                   replies_dir=DATA_DIR / "chatgpt", on_event=lambda e: print("  ·", e))


def cmd_chatgpt(args):
    """ai chatgpt                  login state + the conversation (which reply answers which prompt)
       ai chatgpt browser          start Nova's own Brave (own profile, maximised) on ChatGPT
       ai chatgpt login            log in (remembered account, else email + keyring password)
       ai chatgpt quit | restart   close Nova's browser properly (never kill it: it comes back with dialogs)
       ai chatgpt ask "question"   send, wait until GPT is done, scroll to the answer, print it whole
       ai chatgpt show [N]         scroll to exchange N (default: latest) and confirm it is on screen
       ai chatgpt check            live self-check against the real page (see chatgpt_check.py)"""
    sub = args[0] if args else "status"
    if sub == "check":
        from .chatgpt_check import main as check
        return check(args[1:])
    from .chatgpt import ChatGPTError
    g = _gpt()
    try:
        if sub == "browser":
            g.connect(); print("Nova's ChatGPT window is up:", g.url, "-", g.page_state().replace("_", " ")); return 0
        if sub == "login":
            print(g.ensure_logged_in()); return 0
        if sub in ("quit", "close"):
            print(g.quit_browser()); return 0
        if sub == "restart":
            print(g.quit_browser()); g.connect(); print("restarted:", g.page_state().replace("_", " ")); return 0
        if sub == "ask" and len(args) >= 2:
            r = g.ask(" ".join(args[1:]))
            if g.note:
                print(f"(note: {g.note})")
            print(f"--- turn {r.turns_before + 1}, reply {r.id[:8]}, {len(r.text)} chars via {r.source}, saved {r.saved_to}\n")
            print(r.text); return 0
        if sub == "show":
            r = g.show_turn(int(args[1]) if len(args) > 1 else 0)
            print(f"turn {r['turn']}/{r['of']}: scrolled {r['before']} -> {r['after']}, on screen: {r['on_screen']}")
            print(f"  you: {r['prompt']!r}\n  GPT: {r['reply_start']!r}{'' if r['done'] else ' (still writing)'}")
            return 0 if r["on_screen"] else 1
        print("state:", g.page_state().replace("_", " "))
        for t in g.conversation():
            st = "done" if t["done"] else ("writing" if t["reply_id"] else "waiting")
            print(f"  {t['n']:>2}. you [{t['prompt_id'][:8]}]: {t['prompt'][:70]!r}")
            print(f"      GPT [{t['reply_id'][:8] or '-'}] {st}, {len(t['reply'])} chars: {t['reply'][:70]!r}")
        return 0
    except ChatGPTError as exc:
        print(f"ChatGPT: {exc}"); return 1
    finally:
        g.close()


def cmd_secret(args):
    """ai secret set chatgpt     asks for the password (not echoed) and stores it in the GNOME keyring
       ai secret clear chatgpt   removes it
       ai secret status chatgpt  says whether one is stored (never prints it)"""
    import getpass
    import shutil
    sub = args[0] if args else "status"
    name = args[1] if len(args) > 1 else "chatgpt"
    if not shutil.which("secret-tool"):
        print("secret-tool is not installed (package libsecret)"); return 1
    attrs = ["service", "nova", "account", name]
    if sub == "set":
        pw = getpass.getpass(f"password for {name} (not shown): ")
        if not pw:
            print("nothing stored"); return 1
        r = subprocess.run(["secret-tool", "store", f"--label=Nova: {name}"] + attrs, input=pw, text=True)
        pw = ""
        print("stored in the GNOME keyring" if r.returncode == 0 else "could not store it"); return r.returncode
    if sub == "clear":
        subprocess.run(["secret-tool", "clear"] + attrs); print("cleared"); return 0
    from .chatgpt import keyring_password
    print(f"{name}: " + ("a password is stored" if keyring_password(name) else "nothing stored")); return 0


COMMANDS = {
    "start": cmd_start, "stop": cmd_stop, "status": cmd_status, "talk": cmd_talk, "_daemon": cmd_daemon,
    "mute": _simple("mute"), "unmute": _simple("unmute"), "toggle": _simple("toggle"),
    "say": _simple("say"), "ask": _simple("ask"), "hear": _simple("hear"), "stop-speaking": _simple("stop_speaking"),
    "stop-automation": _simple("stop_automation"),
    "remember": cmd_remember, "recall": cmd_recall, "facts": cmd_facts, "forget": cmd_forget,
    "reminders": cmd_reminders, "remind": cmd_remind, "hotkeys": cmd_hotkeys, "config": cmd_config,
    "state": cmd_state, "flag": _simple("flag"), "estop": cmd_estop, "chat": cmd_chat, "mic": cmd_mic, "settings": cmd_settings,
    "model": cmd_model, "shortcut": cmd_shortcut, "shortcuts": cmd_shortcut, "partner": cmd_partner, "chatgpt": cmd_chatgpt, "secret": cmd_secret, "update": cmd_update, "discord": cmd_discord, "camera": cmd_camera, "cameras": cmd_camera, "video": cmd_video, "_supervisor": lambda a: __import__("companion.supervisor", fromlist=["main"]).main(),
    "test": lambda args: __import__("companion.selftest", fromlist=["run"]).run(args),
}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__.strip()); return 0
    if argv[0] in ("-V", "--version"):
        print(__version__); return 0
    fn = COMMANDS.get(argv[0])
    if fn is None:
        print(f"unknown command {argv[0]!r}\n"); print(__doc__.strip()); return 2
    return fn(argv[1:])


if __name__ == "__main__":
    sys.exit(main())
