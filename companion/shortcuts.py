"""GNOME custom keyboard shortcuts, written with gsettings (what the Settings
app itself does), so they show under Settings > Keyboard > Custom Shortcuts."""
from __future__ import annotations

import ast
import subprocess
from typing import Dict, List, Tuple

SCHEMA = "org.gnome.settings-daemon.plugins.media-keys"
KEY = "custom-keybindings"
BASE = "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/"
PREFIX = "companion-"

DEFAULT: Dict[str, Tuple[str, str, str]] = {
    "mute": ("<Super>m", "toggle", "Companion: mute / unmute microphone"),
    "stop": ("<Super>x", "stop-automation", "Companion: stop talking and stop automation"),
    # <Super>Escape is Mutter's restore-shortcuts on Wayland and can never be grabbed - GNOME logs
    # "Failed to grab accelerator" and the key silently does nothing.
    "estop": ("<Super><Shift>Escape", "estop", "Companion: EMERGENCY STOP (supervisor kills the worker, restarts idle)"),
}


def _path(name: str) -> str:
    return f"{BASE}{PREFIX}{name}/"


def _gsettings(*args: str) -> str:
    return subprocess.run(["gsettings", *args], capture_output=True, text=True, check=True).stdout.strip()


def current_paths() -> List[str]:
    raw = _gsettings("get", SCHEMA, KEY)
    if raw.startswith("@as"):
        raw = raw[3:].strip()
    return list(ast.literal_eval(raw)) if raw else []


def install(launcher: str, bindings=DEFAULT) -> List[str]:
    ours = [_path(n) for n in bindings]
    paths = [p for p in current_paths() if p not in ours] + ours
    _gsettings("set", SCHEMA, KEY, repr(paths))
    out = []
    for name, (binding, sub, desc) in bindings.items():
        sp = f"{SCHEMA}.custom-keybinding:{_path(name)}"
        _gsettings("set", sp, "name", desc)
        _gsettings("set", sp, "command", f"{launcher} {sub}")
        _gsettings("set", sp, "binding", binding)
        out.append(f"{binding:12} {desc}")
    return out


def remove(bindings=DEFAULT) -> int:
    before = current_paths()
    ours = [_path(n) for n in bindings]
    paths = [p for p in before if p not in ours]
    _gsettings("set", SCHEMA, KEY, repr(paths))
    for name in bindings:
        sp = f"{SCHEMA}.custom-keybinding:{_path(name)}"
        for k in ("name", "command", "binding"):
            subprocess.run(["gsettings", "reset", sp, k], capture_output=True)
    return len(before) - len(paths)


def show(bindings=DEFAULT) -> List[str]:
    installed = set(current_paths())
    return [f"{b:12} {sub:16} {'installed' if _path(n) in installed else 'not installed'}"
            for n, (b, sub, _) in bindings.items()]
