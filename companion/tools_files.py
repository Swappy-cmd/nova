"""File-editing tools for Nova's projects, with the policy in one place.

Policy ("automatic where safe, approval where consequential"):
  AUTO   write/replace text in files under the user's project folders
         (~/AI, ~/Documents, ~/Projects, ~/Desktop); never venvs, .git,
         models or caches.
  AUTO   run Nova's own test suite.
  ASK    delete a file (existing spoken/typed confirmation, 45 s timeout).
  NEVER  edit the RUNNING Nova version in place: writes aimed at
         ~/AI/companion are redirected to the ~/AI/companion-next worktree
         (created by `ai update begin`); if it does not exist, refuse.
         Switching the active version is a separate, gated supervisor step.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import List

from .tools import SELFTEST, _safe_path, tool

COMPANION_DIR = Path.home() / "AI" / "companion"
NEXT_DIR = Path.home() / "AI" / "companion-next"
WRITE_ROOTS: List[Path] = [Path.home() / "AI", Path.home() / "Documents", Path.home() / "Projects", Path.home() / "Desktop"]
NEVER_WRITE = {".venv", ".git", "node_modules", "models", "cache", "__pycache__"}


def writable_path(p: str) -> Path:
    path = _safe_path(p)
    home = Path.home().resolve()
    if not any(r.resolve() == path or r.resolve() in path.parents for r in WRITE_ROOTS):
        raise ValueError("writing is only allowed under " + ", ".join(str(r.relative_to(home)) for r in WRITE_ROOTS))
    if any(part in NEVER_WRITE for part in path.relative_to(home).parts):
        raise ValueError("that location is protected (venv, git, models, cache)")
    comp = COMPANION_DIR.resolve()
    if path == comp or comp in path.parents:
        if not NEXT_DIR.exists():
            raise ValueError("Nova's running code cannot be edited in place. Run `ai update begin` first; "
                             "edits then go to ~/AI/companion-next and are applied with `ai update apply`.")
        path = NEXT_DIR / path.relative_to(comp)
    return path


@tool("write_file", "Create or overwrite a text file in the user's projects (~/AI, ~/Documents, ~/Projects, "
      "~/Desktop). Edits to Nova's own code go to the ~/AI/companion-next workspace, never the running version.",
      {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"])
def _write_file(ctx, path: str, content: str):
    try:
        p = writable_path(path)
    except ValueError as exc:
        return str(exc)
    if SELFTEST:
        return f"(self-test) would write {len(content)} chars to {p}"
    existed = p.exists()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"{'overwrote' if existed else 'created'} {p} ({len(content)} chars)"


@tool("replace_in_file", "Replace one exact text fragment in a file (it must occur exactly once). Safer than "
      "rewriting a whole file. Same location rules as write_file.",
      {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}}, ["path", "old", "new"])
def _replace_in_file(ctx, path: str, old: str, new: str):
    try:
        p = writable_path(path)
    except ValueError as exc:
        return str(exc)
    src = p if p.exists() else _safe_path(path)
    if not src.exists():
        return f"no such file: {path}"
    text = src.read_text(errors="replace")
    n = text.count(old)
    if n != 1:
        return f"the old text occurs {n} times; it must occur exactly once"
    if SELFTEST:
        return f"(self-test) would replace {len(old)} chars in {p}"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text.replace(old, new, 1))
    return f"replaced in {p}"


@tool("delete_file", "Delete a file in the user's projects. Always asks the user first.",
      {"path": {"type": "string"}}, ["path"])
def _delete_file(ctx, path: str):
    try:
        p = writable_path(path)
    except ValueError as exc:
        return str(exc)
    if not p.exists():
        return f"no such file: {p}"
    if SELFTEST:
        return f"(self-test) would ask to delete {p}"
    if not ctx.confirm(f"Delete the file {p.name}?"):
        return "the user did not confirm; not deleted"
    p.unlink()
    return f"deleted {p}"


@tool("run_tests", "Run Nova's routing self-test suite (ai test) - against ~/AI/companion-next if it exists, "
      "else the current code. Takes 1-4 minutes; returns the pass/fail summary and failing lines.")
def _run_tests(ctx):
    if SELFTEST:
        return "(self-test) would run the test suite"
    root = NEXT_DIR if NEXT_DIR.exists() else COMPANION_DIR
    env = {k: v for k, v in os.environ.items() if k not in ("LD_LIBRARY_PATH", "PYTHONPATH", "VIRTUAL_ENV")}
    env["COMPANION_RUNTIME"] = f"/tmp/companion-test-{os.getpid()}"
    try:
        r = subprocess.run([str(root / "companion-cli"), "test"], capture_output=True, text=True, timeout=1500, env=env)
    except subprocess.TimeoutExpired:
        return "the test suite timed out"
    lines = (r.stdout + r.stderr).strip().splitlines()
    fails = [l for l in lines if "FAIL" in l]
    summary = next((l for l in lines if "passed" in l), lines[-1] if lines else "no output")
    return summary + ("\nfailures:\n" + "\n".join(fails[:10]) if fails else "")
