"""Tools for Nova to improve itself, safely: candidate worktree -> tests ->
gated handover by the supervisor. The worker never replaces itself."""
from __future__ import annotations

from . import update
from .tools import SELFTEST, tool


@tool("begin_update", "Start a candidate version of Nova's own code: creates the ~/AI/companion-next workspace. "
      "Edit files there (write_file/replace_in_file redirect automatically), then run_tests, then apply_update.")
def _begin(ctx):
    if SELFTEST:
        return "(self-test) would create the candidate workspace"
    try:
        return update.begin()
    except Exception as exc:
        return f"could not begin: {exc}"


@tool("apply_update", "Make the candidate the running Nova: commits, merges, tags a new version, and asks the "
      "supervisor to hand over with a health check (previous version kept for rollback). ALWAYS asks the user first.")
def _apply(ctx):
    if SELFTEST:
        return "(self-test) would ask to apply the update"
    if not ctx.confirm("Apply the new Nova version and switch to it?"):
        return "the user did not confirm; nothing changed"
    try:
        return update.apply()
    except Exception as exc:
        return f"apply failed: {exc}"


@tool("rollback_update", "Go back to the previous Nova version (supervisor handover). Asks the user first.")
def _rollback(ctx):
    if SELFTEST:
        return "(self-test) would ask to roll back"
    if not ctx.confirm("Roll Nova back to the previous version?"):
        return "the user did not confirm; nothing changed"
    return update.rollback()


@tool("list_versions", "List Nova's versions and which one is running.")
def _list(ctx):
    return update.listing()
