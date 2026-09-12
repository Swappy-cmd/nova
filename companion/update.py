"""Nova versions: candidate worktree -> test -> tag -> version worktree ->
supervisor handoff -> rollback. Git only; no directory copies.

    ai update begin      create ~/AI/companion-next (branch `next`) from the dev tree
    ai update test       run the suite in companion-next
    ai update apply      commit next, merge into main, tag vNNN, worktree it, hand over (GATED)
    ai update rollback   supervisor switches back to `previous`
    ai update list       versions and which is current
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path
from typing import List, Optional

from .supervisor import CURRENT, DEV_DIR, PREVIOUS, VERSIONS, send_command, supervisor_pid, version_of

NEXT_DIR = Path.home() / "AI" / "companion-next"
KEEP_VERSIONS = 3


def _git(*args: str, cwd: Path = DEV_DIR, check: bool = True) -> str:
    r = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {(r.stderr or r.stdout).strip()[:300]}")
    return r.stdout.strip()


def tags() -> List[str]:
    return sorted(t for t in _git("tag", "--list", "v[0-9]*").splitlines() if re.match(r"^v\d+$", t))


def next_tag() -> str:
    n = max([int(t[1:]) for t in tags()] or [0]) + 1
    return f"v{n:03d}"


def begin() -> str:
    if NEXT_DIR.exists():
        return f"candidate workspace already exists: {NEXT_DIR}"
    _git("worktree", "prune")
    if "next" in _git("branch", "--list", "next"):
        _git("branch", "-D", "next")
    _git("worktree", "add", "-b", "next", str(NEXT_DIR), "HEAD")
    return f"candidate workspace ready at {NEXT_DIR} (branch next). Edit there, then: ai update test / ai update apply"


def test(root: Optional[Path] = None) -> str:
    root = root or (NEXT_DIR if NEXT_DIR.exists() else DEV_DIR)
    env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "PYTHONPATH", "VIRTUAL_ENV")}
    env["COMPANION_RUNTIME"] = f"/tmp/companion-test-{os.getpid()}"
    r = subprocess.run([str(root / "companion-cli"), "test"], capture_output=True, text=True, timeout=1800, env=env)
    lines = (r.stdout + r.stderr).strip().splitlines()
    summary = next((l for l in lines if "passed" in l), lines[-1] if lines else "no output")
    fails = [l for l in lines if "FAIL" in l]
    return summary + ("\n" + "\n".join(fails[:10]) if fails else "")


def passed(summary: str) -> bool:
    m = re.search(r"(\d+)/(\d+) passed, (\d+) failed", summary)
    return bool(m) and m.group(3) == "0"


def apply(message: str = "", require_tests: bool = True) -> str:
    """Commit the candidate, merge, tag, create the version worktree, ask the
    supervisor to hand over. The caller has already obtained the user's approval."""
    if NEXT_DIR.exists():
        if _git("status", "--porcelain", cwd=NEXT_DIR):
            _git("add", "-A", cwd=NEXT_DIR)
            _git("commit", "-q", "-m", message or f"Nova candidate {time.strftime('%Y-%m-%d %H:%M')}", cwd=NEXT_DIR)
        if require_tests:
            summary = test(NEXT_DIR)
            if not passed(summary):
                return "not applied - the candidate fails its tests:\n" + summary
        if _git("status", "--porcelain"):
            _git("add", "-A"); _git("commit", "-q", "-m", "dev tree changes before applying candidate")
        _git("merge", "--no-edit", "next")
    else:
        if _git("status", "--porcelain"):
            _git("add", "-A"); _git("commit", "-q", "-m", message or f"Nova {time.strftime('%Y-%m-%d %H:%M')}")
    tag = next_tag()
    _git("tag", tag)
    VERSIONS.mkdir(parents=True, exist_ok=True)
    target = VERSIONS / tag
    _git("worktree", "add", "--detach", str(target), tag)
    if NEXT_DIR.exists():
        _git("worktree", "remove", "--force", str(NEXT_DIR)); _git("branch", "-D", "next", check=False)
    if supervisor_pid():
        send_command(f"switch {target}")
        note = "supervisor is handing over (health check, then the old worker retires)"
    else:
        # not running under the supervisor: just point `current` for the next start
        from .supervisor import Supervisor
        sup = Supervisor()
        if CURRENT.exists():
            sup._point(PREVIOUS, CURRENT.resolve())
        sup._point(CURRENT, target)
        note = "Nova is not running; the new version will be used at the next ai start"
    _prune()
    return f"{tag} created at {target}; {note}"


def rollback() -> str:
    if not PREVIOUS.exists():
        return "no previous version recorded"
    if supervisor_pid():
        send_command("rollback"); return f"rolling back to {version_of(PREVIOUS.resolve())} (supervisor)"
    from .supervisor import Supervisor
    sup = Supervisor(); cur = CURRENT.resolve() if CURRENT.exists() else None
    sup._point(CURRENT, PREVIOUS.resolve())
    if cur:
        sup._point(PREVIOUS, cur)
    return f"current is now {version_of(CURRENT.resolve())}; start Nova to use it"


def _prune() -> None:
    """Remove version worktrees older than KEEP_VERSIONS, never current/previous."""
    keep = {CURRENT.resolve() if CURRENT.exists() else None, PREVIOUS.resolve() if PREVIOUS.exists() else None}
    vers = sorted((p for p in VERSIONS.glob("v[0-9]*") if p.is_dir() and not p.is_symlink()), key=lambda p: p.name)
    for p in vers[:-KEEP_VERSIONS]:
        if p.resolve() not in keep:
            _git("worktree", "remove", "--force", str(p), check=False)


def listing() -> str:
    cur = CURRENT.resolve().name if CURRENT.exists() else "(dev tree)"
    prev = PREVIOUS.resolve().name if PREVIOUS.exists() else "-"
    rows = [f"  {t}{'  <- current' if t == cur else ''}{'  (previous)' if t == prev else ''}" for t in tags()]
    return "\n".join(rows or ["  (no versions yet)"]) + f"\ncurrent: {cur}   previous: {prev}   candidate: {'yes' if NEXT_DIR.exists() else 'no'}"
