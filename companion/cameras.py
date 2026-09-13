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
