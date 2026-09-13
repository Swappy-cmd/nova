"""EZVIZ cameras: pan/tilt, night vision, sleep/privacy, siren, motion events -
through EZVIZ's cloud API (the same one the phone app uses; the camera exposes
none of this on the LAN). Frames still come from RTSP (see daemon.look_at_camera).

Config: ezviz_account / ezviz_password / ezviz_region (login), camera_serials
{name: serial}. The password lives in ~/.config/companion/config.json only.
"""
from __future__ import annotations

import datetime as dt
import logging
import threading
import time
from typing import Optional

log = logging.getLogger("companion.cameras")

MOVES = {"left": "left", "right": "right", "up": "up", "down": "down"}
SWITCHES = {          # action -> (EzvizCamera method, status key)
    "night_vision": ("switch_device_ir_led", "ir_led"),
    "sleep": ("switch_sleep_mode", "sleep"),
    "privacy": ("switch_privacy_mode", "privacy"),
    "audio": ("switch_device_audio", "audio"),
    "auto_track": ("switch_follow_move", "follow_move"),
    "motion_alerts": ("alarm_notify", "alarm_notify"),
}
ACTIONS = ["move", "night_vision", "sleep", "privacy", "audio", "auto_track", "motion_alerts", "siren", "events", "status"]


def _on(value: str) -> Optional[bool]:
    v = (value or "").strip().lower()
    if v in ("on", "true", "1", "yes", "enable", "enabled"):
        return True
    if v in ("off", "false", "0", "no", "disable", "disabled"):
        return False
    return None


class Ezviz:
    """One logged-in client, re-used; logs in lazily and again after a failure."""

    def __init__(self, cfg) -> None:
        self.cfg = cfg
        self._client = None
        self._lock = threading.Lock()
        self._login_at = 0.0

    @property
    def configured(self) -> bool:
        return bool(self.cfg.ezviz_account and self.cfg.ezviz_password)

    def _connect(self):
        from pyezviz import EzvizClient
        if self._client is not None and time.time() - self._login_at < 6 * 3600:
            return self._client
        c = EzvizClient(self.cfg.ezviz_account, self.cfg.ezviz_password, self.cfg.ezviz_region or "apiieu.ezvizlife.com")
        tok = c.login()
        api = (tok or {}).get("api_url")
        if api and api != self.cfg.ezviz_region:
            self.cfg.ezviz_region = api; self.cfg.save()      # region auto-detected once
        self._client, self._login_at = c, time.time()
        return c

    def _camera(self, name: str):
        from pyezviz import EzvizCamera
        serials = self.cfg.camera_serials or {}
        key = (name or "").strip().lower()
        serial = serials.get(key)
        if serial is None:
            hit = next((k for k in serials if key and (key in k or k in key)), None)
            if hit is None and len(set(serials.values())) == 1:
                hit = next(iter(serials))                 # one physical camera, however many names
            if hit is None:
                raise ValueError(f"unknown camera '{name}'; I have: {', '.join(serials) or 'none (ai camera login)'}")
            key, serial = hit, serials[hit]
        return key, EzvizCamera(self._connect(), serial), serial

    def control(self, action: str, camera: str = "", value: str = "", steps: int = 1) -> str:
        if not self.configured:
            return "camera controls need the EZVIZ account: run  ai camera login"
        action = (action or "").strip().lower().replace(" ", "_")
        with self._lock:
            try:
                return self._control(action, camera, value, steps)
            except Exception as exc:
                self._client = None                       # force a fresh login next time
                log.warning("camera %s failed: %s", action, exc)
                return f"camera control failed: {type(exc).__name__}: {str(exc)[:120]}"

    def _control(self, action: str, camera: str, value: str, steps: int) -> str:
        name, cam, serial = self._camera(camera)
        if action in MOVES or action == "move":
            direction = MOVES.get(action) or MOVES.get((value or "").strip().lower())
            if not direction:
                return "which way? left, right, up or down"
            n = max(1, min(int(steps or 1), 10))
            for i in range(n):
                cam.move(direction, 5)
                if i < n - 1:
                    time.sleep(0.4)
            return f"moved the {name} camera {direction}" + (f" x{n}" if n > 1 else "")
        if action in SWITCHES:
            method, key = SWITCHES[action]
            want = _on(value)
            if want is None:
                st = cam.status(); return f"{action.replace('_', ' ')} on the {name} camera is {'on' if st.get(key) else 'off'}"
            ok = getattr(cam, method)(want)
            return f"{action.replace('_', ' ')} {'on' if want else 'off'} on the {name} camera" + ("" if ok else " (the camera did not confirm)")
        if action == "siren":
            # 1 = sound the alarm once, 2 = stop
            stop = _on(value) is False or (value or "").lower() in ("stop", "cancel")
            cam.alarm_sound(2 if stop else 1)
            return f"siren {'stopped' if stop else 'sounded'} on the {name} camera"
        if action == "events":
            info = self._connect().get_alarminfo(serial, limit=10)
            alarms = (info or {}).get("alarms") or []
            if not alarms:
                return f"no motion or alarm events recorded for the {name} camera"
            lines = []
            for a in alarms[:8]:
                t = a.get("alarmStartTimeStr") or a.get("alarmTime") or a.get("alarmStartTime") or ""
                if isinstance(t, (int, float)):
                    t = dt.datetime.fromtimestamp(t / 1000).strftime("%a %H:%M")
                lines.append(f"{t}: {a.get('alarmName') or a.get('alarmType') or 'event'}")
            return f"recent events on the {name} camera: " + "; ".join(lines)
        if action == "status":
            st = cam.status()
            bits = [f"{k.replace('_', ' ')}={'on' if st.get(v) else 'off'}" for k, (_, v) in SWITCHES.items() if st.get(v) is not None]
            return (f"{name} camera ({st.get('device_sub_category') or 'camera'}): {'online' if st.get('status') == 1 else 'offline'}; "
                    + (", ".join(bits) or "no switch states reported")
                    + (f"; last alarm {st.get('last_alarm_time')}" if st.get("last_alarm_time") else ""))
        return f"unknown camera action '{action}'; I can: {', '.join(ACTIONS)}"


def discover(account: str, password: str, region: str = "apiieu.ezvizlife.com") -> tuple:
    """Log in once and list cameras: returns (api_url, {serial: (name, model, online)})."""
    from pyezviz import EzvizClient
    c = EzvizClient(account, password, region)
    tok = c.login()
    cams = c.load_cameras()
    out = {s: (cam.get("name") or s, cam.get("device_sub_category") or cam.get("device_category") or "?",
               cam.get("status") == 1) for s, cam in cams.items()}
    return (tok or {}).get("api_url") or region, out


# ---------------------------------------------------------------- room memory
# The C6N reports no position, but accepts absolute pan/tilt in 0..1. So the
# layout is a grid of absolute positions, each with what the vision model saw
# there. y ~ 0.85-1.0 is level on this unit (0.5 looks at the ceiling).
import json
from pathlib import Path

from .config import CONFIG_DIR

LAYOUT_FILE = CONFIG_DIR / "camera-layout.json"
SCAN_X = [0.05, 0.25, 0.45, 0.65, 0.85, 1.0]
SCAN_Y = [0.85, 1.0]              # level, and slightly down (floor, desk tops)
SETTLE_S = 3.5                    # the motor needs this long before a frame is sharp


def load_layout() -> dict:
    try:
        return json.loads(LAYOUT_FILE.read_text()) if LAYOUT_FILE.exists() else {}
    except (OSError, ValueError):
        return {}


def save_layout(data: dict) -> None:
    LAYOUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    LAYOUT_FILE.write_text(json.dumps(data, indent=2))


class RoomMemory:
    """scan -> layout; point_at(target) -> best remembered position; tidy_check
    -> per-position comparison with the baseline. `look` is a callable
    (camera_name, prompt, json_out) -> vision answer, provided by the daemon."""

    def __init__(self, ezviz: Ezviz, look) -> None:
        self.ezviz = ezviz
        self.look = look
        self.current: dict = {}           # camera -> (x, y) last commanded

    def _settle(self, name: str, x: float, y: float) -> None:
        """Wait for the motor: ~3 s for a small step, up to 9 s for a full swing
        (frames taken earlier are motion-blurred and the map ends up wrong)."""
        px, py = self.current.get(name) or (0.5, 0.9)
        d = max(abs(x - px), abs(y - py))
        time.sleep(min(9.0, 3.0 + 7.0 * d))

    # ---- movement with limits
    def goto(self, camera: str, x: float, y: float, settle: bool = True) -> str:
        name, cam, _ = self.ezviz._camera(camera)
        lay = load_layout().get(name, {})
        for p in lay.get("positions", []):
            if p.get("outside") and abs(p["x"] - x) < 0.08 and abs(p["y"] - y) < 0.1:
                return f"not pointing there - that is the window side, outside the flat"
        x, y = min(1.0, max(0.0, x)), min(1.0, max(0.0, y))
        cam.move_coordinates(x, y)
        if settle:
            self._settle(name, x, y)
        self.current[name] = (x, y)
        return f"{name} camera at pan {x:.2f}, tilt {y:.2f}"

    def nudge(self, camera: str, direction: str, steps: int = 1) -> str:
        name, _, _ = self.ezviz._camera(camera)
        x, y = self.current.get(name) or (load_layout().get(name, {}).get("home") or [0.5, 0.9])
        d = 0.08 * max(1, min(steps, 10))
        x += {"left": -d, "right": d}.get(direction, 0.0)
        y += {"up": -d, "down": d}.get(direction, 0.0)
        return self.goto(camera, x, y, settle=False).replace(" at ", f" moved {direction} to ", 1)

    # ---- scan
    def scan(self, camera: str = "", baseline: bool = False) -> str:
        name, cam, _ = self.ezviz._camera(camera)
        positions, outside = [], 0
        for y in SCAN_Y:
            for x in SCAN_X:
                cam.move_coordinates(x, y); self._settle(name, x, y); self.current[name] = (x, y)
                ans = self.look(name, (
                    "Describe this camera view of a small flat for a room map. Reply with JSON only: "
                    '{"area": "two or three words (e.g. main door, kitchen counter, desk, bed, window)", '
                    '"objects": ["up to 8 notable things, left to right"], '
                    '"outside": true if this looks OUT of a window or at the sky/street/building exterior, else false, '
                    '"tidy": 1-10 (10 = perfectly tidy), "mess": "what is out of place, or empty"}'), True)
                try:
                    j = json.loads(ans)
                except ValueError:
                    j = {"area": ans[:60], "objects": [], "outside": False, "tidy": None, "mess": ""}
                p = {"x": x, "y": y, "area": str(j.get("area", ""))[:60], "objects": [str(o)[:40] for o in (j.get("objects") or [])][:8],
                     "outside": bool(j.get("outside")), "tidy": j.get("tidy"), "mess": str(j.get("mess") or "")[:120]}
                if p["outside"]:
                    outside += 1
                positions.append(p)
                log.info("scan %s (%.2f, %.2f): %s %s%s", name, x, y, p["area"], p["objects"], " OUTSIDE" if p["outside"] else "")
        lay = load_layout()
        prev = lay.get(name, {})
        entry = {"positions": positions, "scanned": time.strftime("%Y-%m-%d %H:%M"),
                 "home": prev.get("home") or [0.5, 0.9]}
        if baseline or not prev.get("baseline"):
            entry["baseline"] = {f"{p['x']},{p['y']}": {"objects": p["objects"], "mess": p["mess"], "tidy": p["tidy"]} for p in positions}
            entry["baseline_at"] = entry["scanned"]
        else:
            entry["baseline"], entry["baseline_at"] = prev["baseline"], prev.get("baseline_at")
        lay[name] = entry
        save_layout(lay)
        hx, hy = entry["home"]
        cam.move_coordinates(hx, hy); self.current[name] = (hx, hy)
        areas = [p["area"] for p in positions if not p["outside"] and p["area"]]
        seen = []
        for a in areas:
            if a.lower() not in [s.lower() for s in seen]:
                seen.append(a)
        return (f"scanned the {name} camera's whole range: {len(positions)} views, {outside} looking outside (won't point there). "
                f"I can see: {', '.join(seen[:12])}." + (" Saved this as the tidy baseline." if "baseline_at" in entry and entry["baseline_at"] == entry["scanned"] else ""))

    # ---- point at something remembered
    def point_at(self, camera: str, target: str) -> str:
        name, _, _ = self.ezviz._camera(camera)
        lay = load_layout().get(name)
        if not lay:
            return "I have not scanned the room yet - say 'scan the room' first"
        words = [w for w in re_words(target) if len(w) > 2]
        best, score = None, 0
        for p in lay["positions"]:
            if p.get("outside"):
                continue
            hay = " ".join([p.get("area", ""), *p.get("objects", [])]).lower()
            s = sum(2 if w in p.get("area", "").lower() else 1 for w in words if w in hay)
            if s > score:
                best, score = p, s
        if not best:
            return f"nothing in my room map matches '{target}'; I know: " + ", ".join(sorted({p['area'] for p in lay['positions'] if p.get('area') and not p.get('outside')}))
        self.goto(camera, best["x"], best["y"])
        return f"pointing the {name} camera at {best['area']} ({', '.join(best['objects'][:4])})"

    def home(self, camera: str = "") -> str:
        name, _, _ = self.ezviz._camera(camera)
        hx, hy = load_layout().get(name, {}).get("home") or [0.5, 0.9]
        return self.goto(camera, hx, hy, settle=False).replace(" at ", " back home at ", 1)

    def set_home(self, camera: str = "") -> str:
        name, _, _ = self.ezviz._camera(camera)
        x, y = self.current.get(name) or (0.5, 0.9)
        lay = load_layout(); lay.setdefault(name, {"positions": []})["home"] = [x, y]; save_layout(lay)
        return f"home position for the {name} camera is now pan {x:.2f}, tilt {y:.2f}"

    # ---- tidy check
    def tidy_check(self, camera: str = "") -> str:
        name, cam, _ = self.ezviz._camera(camera)
        lay = load_layout().get(name)
        if not lay:
            return "scan the room first so I know what tidy looks like"
        base = lay.get("baseline", {})
        findings, scores = [], []
        for p in lay["positions"]:
            if p.get("outside"):
                continue
            b = base.get(f"{p['x']},{p['y']}", {})
            cam.move_coordinates(p["x"], p["y"]); self._settle(name, p["x"], p["y"]); self.current[name] = (p["x"], p["y"])
            ans = self.look(name, (
                f"This view normally shows: {', '.join(b.get('objects') or p['objects'])}. "
                "Compared with that, is anything out of place, left on the floor, piled up, or dirty? Reply with JSON only: "
                '{"tidy": 1-10, "issues": ["short items, empty if fine"]}'), True)
            try:
                j = json.loads(ans)
            except ValueError:
                j = {"tidy": None, "issues": [ans[:80]]}
            if j.get("tidy") is not None:
                scores.append(float(j["tidy"]))
            for it in (j.get("issues") or [])[:3]:
                findings.append(f"{p['area']}: {str(it)[:60]}")
        self.home(camera)
        avg = sum(scores) / len(scores) if scores else None
        verdict = "tidy" if avg and avg >= 7.5 else "a bit messy" if avg and avg >= 5 else "messy"
        return (f"the room looks {verdict}" + (f" ({avg:.0f}/10)" if avg else "") + ". "
                + ("; ".join(findings[:6]) if findings else "Nothing out of place that I can see."))


    # ---- one entry point for the tool
    def control(self, action: str, camera: str = "", value: str = "", steps: int = 1) -> str:
        if not self.ezviz.configured:
            return "camera controls need the EZVIZ account: run  ai camera login"
        a = (action or "").strip().lower().replace(" ", "_")
        try:
            if a == "scan":
                return self.scan(camera, baseline=(value or "").lower() in ("baseline", "tidy", "this is tidy"))
            if a in ("point_at", "point", "look_at"):
                return self.point_at(camera, value)
            if a == "home":
                return self.home(camera)
            if a == "set_home":
                return self.set_home(camera)
            if a in ("tidy_check", "tidy", "messy"):
                return self.tidy_check(camera)
            if a in ("move", "left", "right", "up", "down"):
                direction = a if a != "move" else (value or "").strip().lower()
                if direction not in ("left", "right", "up", "down"):
                    return "which way? left, right, up or down"
                return self.nudge(camera, direction, steps)
        except Exception as exc:
            self.ezviz._client = None
            log.warning("camera %s failed: %s", a, exc)
            return f"camera control failed: {type(exc).__name__}: {str(exc)[:120]}"
        return self.ezviz.control(action, camera, value, steps)


def re_words(text: str) -> list:
    import re as _re
    return _re.sub(r"[^a-z0-9 ]", " ", (text or "").lower()).split()
