"""The supervisor: a small, stable process that owns the Nova worker.

    ai start  ->  supervisor  ->  worker (the daemon) from VERSIONS/current

Responsibilities (and nothing else, so it rarely needs to change):
  - launch the worker from the `current` version worktree
  - health-check it (process alive + control socket answers)
  - restart it after a crash, with a limit (RESTART_LIMIT per WINDOW_S)
  - after repeated failures, roll back to `previous` and restart
  - on request, hand over to a new version: start it, health-check it,
    switch `current`, and only then retire the old one (never delete it)
  - keep its own state in state/supervisor.json (atomic writes)

Layout (git worktrees, no directory copies; models and venv are shared):
    ~/AI/companion                dev checkout (main) - where changes are made
    ~/AI/companion-next           worktree for Nova's own candidate changes
    ~/AI/nova-versions/vNNN       worktree at tag vNNN (the deployable revisions)
    ~/AI/nova-versions/current    symlink -> vNNN in use
    ~/AI/nova-versions/previous   symlink -> last known-good vNNN

Commands arrive through a file (RUNTIME_DIR/supervisor.cmd) written by the
CLI: `stop`, `restart`, `switch vNNN`, `rollback`. The worker never touches
this file; the worker cannot replace itself.
"""
from __future__ import annotations

import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from .config import DATA_DIR, LOGFILE, RUNTIME_DIR, ensure_dirs

log = logging.getLogger("companion.supervisor")

DEV_DIR = Path.home() / "AI" / "companion"
VERSIONS = Path.home() / "AI" / "nova-versions"
CURRENT = VERSIONS / "current"
PREVIOUS = VERSIONS / "previous"
STATE = DATA_DIR / "supervisor.json"
CMD_FILE = RUNTIME_DIR / "supervisor.cmd"
PIDFILE = RUNTIME_DIR / "supervisor.pid"
SOCKET = RUNTIME_DIR / "control.sock"

RESTART_LIMIT = 3          # crashes tolerated ...
WINDOW_S = 600             # ... within this window, before rolling back
HEALTH_EVERY_S = 20
HEALTH_TIMEOUT_S = 90      # a fresh worker must answer within this


def _atomic(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def worker_root() -> Path:
    """Where the worker code lives: the current version, else the dev tree."""
    if CURRENT.exists():
        return CURRENT.resolve()
    return DEV_DIR


def version_of(root: Path) -> str:
    try:
        return subprocess.run(["git", "-C", str(root), "describe", "--tags", "--always"],
                              capture_output=True, text=True, timeout=5).stdout.strip() or root.name
    except Exception:
        return root.name


def socket_alive(timeout: float = 5.0) -> bool:
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(timeout)
        s.connect(str(SOCKET))
        with s:
            f = s.makefile("rwb")
            f.write(b'{"cmd": "status"}\n'); f.flush()
            return bool(f.readline())
    except OSError:
        return False


class Supervisor:
    def __init__(self) -> None:
        ensure_dirs()
        self.state = self._load()
        self.proc: Optional[subprocess.Popen] = None
        self.crashes: list = []
        self._stopping = False

    def _load(self) -> dict:
        try:
            return json.loads(STATE.read_text()) if STATE.exists() else {}
        except (OSError, ValueError):
            return {}

    def _save(self, **kw) -> None:
        self.state.update(kw)
        self.state["updated"] = time.time()
        _atomic(STATE, self.state)

    # ------------------------------------------------------------ worker lifecycle
    def launch(self, root: Path, reason: str) -> None:
        env = dict(os.environ)
        site = DEV_DIR / ".venv" / "lib" / "python3.12" / "site-packages" / "nvidia"
        env["LD_LIBRARY_PATH"] = f"{site}/cublas/lib:{site}/cudnn/lib:{site}/cuda_nvrtc/lib"
        env.setdefault("HF_HOME", str(Path.home() / "AI" / "local-ai" / "cache" / "huggingface"))
        env["PYTHONPATH"] = str(root)
        env["NOVA_VERSION"] = version_of(root)
        env["NOVA_SUPERVISED"] = "1"
        logf = open(LOGFILE, "ab")
        self.proc = subprocess.Popen([str(DEV_DIR / ".venv" / "bin" / "python"), "-m", "companion", "_daemon"],
                                     cwd=str(root), env=env, stdout=logf, stderr=logf, stdin=subprocess.DEVNULL)
        log.info("worker launched: %s (%s) pid %d - %s", root, env["NOVA_VERSION"], self.proc.pid, reason)
        self._save(worker_root=str(root), worker_version=env["NOVA_VERSION"], worker_pid=self.proc.pid,
                   worker_started=time.time(), last_launch_reason=reason)

    def wait_healthy(self, timeout: float = HEALTH_TIMEOUT_S) -> bool:
        t0 = time.time()
        while time.time() - t0 < timeout:
            if self.proc.poll() is not None:
                return False
            if socket_alive(3):
                return True
            time.sleep(1.0)
        return False

    def stop_worker(self, grace: float = 30.0) -> None:
        if self.proc is None:
            return
        if self.proc.poll() is None:
            try:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.settimeout(3); s.connect(str(SOCKET))
                with s:
                    f = s.makefile("rwb"); f.write(b'{"cmd": "quit"}\n'); f.flush(); f.readline()
            except OSError:
                self.proc.terminate()
            try:
                self.proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        log.info("worker stopped (exit %s)", self.proc.returncode)
        self.proc = None

    # ------------------------------------------------------------ versions
    def _point(self, link: Path, target: Path) -> None:
        tmp = link.with_name(link.name + ".tmp")
        if tmp.is_symlink() or tmp.exists():
            tmp.unlink()
        os.symlink(target, tmp)
        os.replace(tmp, link)

    def switch(self, target: Path, reason: str) -> bool:
        """Hand over to `target`: start it, health-check it, then retire the
        old worker. On failure the old version is restarted. -> success"""
        old_root = worker_root()
        old_proc = self.proc
        # Only one worker can own the mic/socket: stop the old one first, but
        # keep its identity so it can come back if the new one is unhealthy.
        self.stop_worker()
        self.launch(target, f"switch: {reason}")
        if self.wait_healthy():
            if CURRENT.exists() and CURRENT.resolve() != target.resolve():
                self._point(PREVIOUS, CURRENT.resolve())
            self._point(CURRENT, target)
            self._save(previous_version=version_of(PREVIOUS.resolve()) if PREVIOUS.exists() else "",
                       switches=self.state.get("switches", 0) + 1)
            log.info("switched to %s", version_of(target))
            return True
        log.error("new worker %s is not healthy - restarting %s", target, old_root)
        self.stop_worker()
        self.launch(old_root, "revert after unhealthy candidate")
        self.wait_healthy()
        return False

    def rollback(self, reason: str) -> bool:
        if not PREVIOUS.exists():
            log.error("no previous version to roll back to")
            return False
        target = PREVIOUS.resolve()
        ok = self.switch(target, f"rollback: {reason}")
        if ok:
            self._save(rollbacks=self.state.get("rollbacks", 0) + 1)
        return ok

    # ------------------------------------------------------------ main loop
    def run(self) -> int:
        PIDFILE.write_text(str(os.getpid()))
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "_stopping", True))
        signal.signal(signal.SIGINT, lambda *_: setattr(self, "_stopping", True))
        self._save(status="running", supervisor_pid=os.getpid(), restarts=self.state.get("restarts", 0),
                   rollbacks=self.state.get("rollbacks", 0))
        self.launch(worker_root(), "start")
        if not self.wait_healthy():
            log.error("worker never became healthy at start")
        last_health = time.time()
        misses = 0
        try:
            while not self._stopping:
                time.sleep(1.0)
                # ---- commands from the CLI
                if CMD_FILE.exists():
                    try:
                        cmd = CMD_FILE.read_text().strip()
                    finally:
                        CMD_FILE.unlink()
                    log.info("command: %s", cmd)
                    if cmd == "stop":
                        break
                    if cmd == "restart":
                        self.stop_worker(); self.launch(worker_root(), "restart requested"); self.wait_healthy()
                    elif cmd == "estop":
                        # Emergency stop: kill the worker outright (portal session, partner loop and any
                        # in-flight action die with it), make sure nothing resumes, then bring Nova back idle.
                        log.error("EMERGENCY STOP requested")
                        try:
                            pj = DATA_DIR / "partner.json"
                            if pj.exists():
                                d = json.loads(pj.read_text()); d["status"] = "stopped"; d["pause_reason"] = "emergency stop"
                                _atomic(pj, d)
                        except Exception:
                            pass
                        if self.proc is not None and self.proc.poll() is None:
                            self.proc.kill()
                            try:
                                self.proc.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                pass
                        self.proc = None
                        self._notify("Nova: EMERGENCY STOP - all activity killed; restarting idle")
                        self._save(estops=self.state.get("estops", 0) + 1)
                        self.launch(worker_root(), "restart after emergency stop"); self.wait_healthy()
                    elif cmd.startswith("switch "):
                        self.switch(Path(cmd.split(" ", 1)[1]), "requested")
                    elif cmd == "rollback":
                        self.rollback("requested")
                    continue
                # ---- crash?
                if self.proc is not None and self.proc.poll() is not None:
                    rc = self.proc.returncode
                    now = time.time()
                    self.crashes = [t for t in self.crashes if now - t < WINDOW_S] + [now]
                    self._save(restarts=self.state.get("restarts", 0) + 1, last_crash=now, last_exit=rc)
                    log.error("worker exited unexpectedly (exit %s); %d crash(es) in the last %ds", rc, len(self.crashes), WINDOW_S)
                    self._notify("Nova restarted after a crash" if len(self.crashes) < RESTART_LIMIT else "Nova keeps crashing")
                    if len(self.crashes) >= RESTART_LIMIT:
                        if self.rollback(f"{len(self.crashes)} crashes"):
                            self.crashes = []
                            self._notify("Nova rolled back to the previous version")
                        else:
                            log.error("cannot recover; supervisor giving up")
                            self._save(status="failed")
                            self._notify("Nova stopped: repeated crashes and nothing to roll back to. Run: ai start")
                            return 1
                    else:
                        time.sleep(min(5 * len(self.crashes), 20))
                        self.launch(worker_root(), f"restart after crash #{len(self.crashes)}")
                        self.wait_healthy()
                    continue
                # ---- hung?
                if time.time() - last_health >= HEALTH_EVERY_S:
                    last_health = time.time()
                    if self.proc is not None and not socket_alive(5):
                        misses += 1
                        if misses >= 3:
                            log.error("worker is alive but not answering; killing it")
                            self.proc.kill(); misses = 0
                    else:
                        misses = 0
        finally:
            self.stop_worker()
            self._save(status="stopped", worker_pid=0)
            for p in (PIDFILE, CMD_FILE):
                try:
                    p.unlink()
                except OSError:
                    pass
            log.info("supervisor stopped")
        return 0

    def _notify(self, text: str) -> None:
        try:
            subprocess.Popen(["notify-send", "-a", "Nova", text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            pass


def send_command(cmd: str) -> None:
    ensure_dirs()
    CMD_FILE.write_text(cmd + "\n")


def supervisor_pid() -> int:
    try:
        pid = int(PIDFILE.read_text().strip())
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            if b"_supervisor" in f.read():
                return pid
    except (OSError, ValueError):
        pass
    return 0


def main() -> int:
    ensure_dirs()
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(LOGFILE), logging.StreamHandler()],
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    return Supervisor().run()


if __name__ == "__main__":
    sys.exit(main())
