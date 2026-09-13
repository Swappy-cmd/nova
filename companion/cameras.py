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
# The C6N reports no position and its "coordinate" move is click-to-centre on
# the current picture (not absolute) - measured 13 Sep. What it does have is a
# hard END STOP on the right. So the map is a LINE of views, one timed hold
# apart, starting at the right stop, each with a tiny grayscale thumbnail.
# Where the camera points is found by matching the live frame against those
# thumbnails; going somewhere = relative steps, verified by thumbnail, and if
# that fails, re-anchor at the right stop and count from there.
import json
from pathlib import Path

from .config import CONFIG_DIR

LAYOUT_FILE = CONFIG_DIR / "camera-layout.json"
# pyezviz's move() is START immediately followed by STOP, so the distance was
# the cloud round-trip time - 0.2 s or 1.5 s depending on the API's mood. Nova
# times the hold itself. Still jittery (each of START/STOP has its own
# latency), so every goto finishes closed-loop: short nudges while the
# thumbnail match to the target improves.
HOLD = 1.0              # seconds of motion per stop during the scan
NUDGE = 0.3             # seconds of motion per closed-loop correction
SPEED = 3
SETTLE_S = 3.0          # after a move, before a frame is sharp
MAX_STOPS = 12
SAME = 0.96             # thumbnail similarity that means "did not move"
KNOWN = 0.7             # similarity that means "this is that stored view" (neighbours score < 0.4)
THUMB_W, THUMB_H = 32, 18


def load_layout() -> dict:
    try:
        return json.loads(LAYOUT_FILE.read_text()) if LAYOUT_FILE.exists() else {}
    except (OSError, ValueError):
        return {}


def save_layout(data: dict) -> None:
    LAYOUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    LAYOUT_FILE.write_text(json.dumps(data))


def thumb_of(path) -> list:
    """32x18 grayscale, 0..255, via ffmpeg (already used for everything else)."""
    import subprocess as sp
    r = sp.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"scale={THUMB_W}:{THUMB_H}:flags=area,format=gray",
                "-f", "rawvideo", "-"], capture_output=True, timeout=15)
    return list(r.stdout[:THUMB_W * THUMB_H])


def similarity(a: list, b: list) -> float:
    """Normalised correlation of two thumbnails (1 = same view, ~0 = unrelated)."""
    if not a or not b or len(a) != len(b):
        return 0.0
    n = len(a); ma, mb = sum(a) / n, sum(b) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    da = sum((x - ma) ** 2 for x in a) ** 0.5; db = sum((y - mb) ** 2 for y in b) ** 0.5
    return num / (da * db) if da and db else 0.0


class RoomMemory:
    """`frame(camera) -> (name, path) | error str` and `look(name, prompt, json_out) -> str`
    come from the daemon (RTSP grab and the vision model)."""

    def __init__(self, ezviz: Ezviz, look, frame) -> None:
        self.ezviz = ezviz
        self.look = look
        self.frame = frame
        self.at: dict = {}            # camera -> stop index we believe we are at (None = unknown)

    # ---- primitives
    def _hold(self, cam, direction: str, seconds: float) -> None:
        cl, serial = cam._client, cam._serial
        cl.ptz_control(direction.upper(), serial, "START", SPEED)
        time.sleep(seconds)
        cl.ptz_control(direction.upper(), serial, "STOP", SPEED)
        time.sleep(SETTLE_S)

    def _steps(self, cam, direction: str, n: int) -> None:
        for _ in range(n):
            self._hold(cam, direction, HOLD)

    def _thumb(self, name: str) -> list:
        got = self.frame(name)
        if isinstance(got, str):
            raise RuntimeError(got)
        _, path = got
        try:
            return thumb_of(path)
        finally:
            Path(path).unlink(missing_ok=True)

    def _stops(self, name: str) -> list:
        return load_layout().get(name, {}).get("stops") or []

    def _to_right_stop(self, name: str, cam) -> list:
        """Drive right until the picture stops changing. Returns the thumbnail there."""
        prev = self._thumb(name)
        for _ in range(8):
            self._hold(cam, "right", 3.0)
            t = self._thumb(name)
            if similarity(t, prev) >= SAME:
                self.at[name] = 0
                return t
            prev = t
        self.at[name] = 0
        return prev

    def locate(self, name: str) -> tuple:
        """(index, similarity) of the stored view that best matches what the camera sees now."""
        stops = self._stops(name)
        if not stops:
            return None, 0.0
        t = self._thumb(name)
        best = max(range(len(stops)), key=lambda i: similarity(t, stops[i]["thumb"]))
        return best, similarity(t, stops[best]["thumb"])

    def goto(self, name: str, cam, idx: int, verify: bool = True) -> float:
        """Move to stop `idx` (0 = right end): count from where we are (or from
        the right stop if lost), then nudge until the view matches best.
        Returns the final similarity to the target view."""
        stops = self._stops(name)
        idx = max(0, min(idx, len(stops) - 1))
        target = stops[idx]["thumb"]
        cur = self.at.get(name)
        if cur is None:
            cur, sim = self.locate(name)
            if sim < KNOWN:
                self._to_right_stop(name, cam); cur = 0
        if idx != cur:
            self._steps(cam, "left" if idx > cur else "right", abs(idx - cur))
        self.at[name] = idx
        if not verify:
            return 1.0
        # closed loop: which way improves the match?
        t = self._thumb(name); sim = similarity(t, target)
        for _ in range(6):
            if sim >= KNOWN:
                break
            got, _ = self.locate(name)
            direction = "left" if got < idx else "right" if got > idx else None
            if direction is None:
                # best match is already the target but weakly: try a small nudge each way
                self._hold(cam, "left", NUDGE); t2 = self._thumb(name); s2 = similarity(t2, target)
                if s2 >= sim:
                    sim = s2; continue
                self._hold(cam, "right", 2 * NUDGE); t3 = self._thumb(name); s3 = similarity(t3, target)
                if s3 >= sim:
                    sim = s3; continue
                self._hold(cam, "left", NUDGE); break
            self._hold(cam, direction, NUDGE)
            t = self._thumb(name); sim = similarity(t, target)
        self.at[name] = idx
        return sim

    # ---- scan
    def scan(self, camera: str = "", baseline: bool = False) -> str:
        name, cam, _ = self.ezviz._camera(camera)
        stops = []
        t = self._to_right_stop(name, cam)
        for k in range(MAX_STOPS):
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
            stop = {"i": k, "area": str(j.get("area", ""))[:60], "objects": [str(o)[:40] for o in (j.get("objects") or [])][:8],
                    "outside": bool(j.get("outside")), "tidy": j.get("tidy"), "mess": str(j.get("mess") or "")[:120], "thumb": t}
            stops.append(stop)
            log.info("scan %s stop %d: %s %s%s", name, k, stop["area"], stop["objects"], " OUTSIDE" if stop["outside"] else "")
            self._hold(cam, "left", HOLD)
            t2 = self._thumb(name)
            if similarity(t2, t) >= SAME:
                break                                      # left end stop: the line is complete
            t = t2
        lay = load_layout(); prev = lay.get(name, {})
        entry = {"stops": stops, "scanned": time.strftime("%Y-%m-%d %H:%M"), "home": min(prev.get("home", 0), len(stops) - 1)}
        if baseline or not prev.get("baseline"):
            entry["baseline"] = {str(st["i"]): {"objects": st["objects"], "mess": st["mess"], "tidy": st["tidy"]} for st in stops}
            entry["baseline_at"] = entry["scanned"]
        else:
            entry["baseline"], entry["baseline_at"] = prev["baseline"], prev.get("baseline_at")
        lay[name] = entry; save_layout(lay)
        self.at[name] = len(stops) - 1                     # we are at the left end now
        self.goto(name, cam, entry["home"], verify=False)
        seen = []
        for st in stops:
            if not st["outside"] and st["area"] and st["area"].lower() not in [x.lower() for x in seen]:
                seen.append(st["area"])
        outside = sum(1 for st in stops if st["outside"])
        return (f"scanned from one end to the other: {len(stops)} views, {outside} looking outside (I won't point there). "
                f"I can see: {', '.join(seen[:12])}." + (" Saved this as the tidy baseline." if entry.get("baseline_at") == entry["scanned"] else ""))

    # ---- use the map
    def point_at(self, camera: str, target: str) -> str:
        name, cam, _ = self.ezviz._camera(camera)
        ring = self._stops(name)
        if not ring:
            return "I have not scanned the room yet - say 'scan the room' first"
        words = [w for w in re_words(target) if len(w) > 2 and w not in ("the", "camera", "towards", "toward", "area")]
        best, score = None, 0
        for st in ring:
            if st.get("outside"):
                continue
            area_w = set(re_words(st.get("area", ""))); obj_w = set(re_words(" ".join(st.get("objects", []))))
            sc = sum(2 if w in area_w else 1 for w in words if w in area_w or w in obj_w)
            if sc > score:
                best, score = st, sc
        if not best:
            known = sorted({st["area"] for st in ring if st.get("area") and not st.get("outside")})
            return f"nothing in my room map matches '{target}'; I know: {', '.join(known)}"
        sim = self.goto(name, cam, best["i"])
        note = "" if sim >= KNOWN else " (I may be off - say 'scan the room' if the camera was moved by hand)"
        return f"pointing the {name} camera at {best['area']} ({', '.join(best['objects'][:4])}){note}"

    def nudge(self, camera: str, direction: str, steps: int = 1) -> str:
        name, cam, _ = self.ezviz._camera(camera)
        n = max(1, min(int(steps or 1), 10))
        self._hold(cam, direction, 0.5 * n)
        self.at[name] = None                       # position now unknown; the next goto re-localises
        return f"moved the {name} camera {direction}" + (f" x{n}" if n > 1 else "")

    def home(self, camera: str = "") -> str:
        name, cam, _ = self.ezviz._camera(camera)
        if not self._stops(name):
            return "no room map yet - say 'scan the room' first"
        h = load_layout().get(name, {}).get("home", 0)
        self.goto(name, cam, h)
        return f"{name} camera back at its home view ({self._stops(name)[h]['area']})"

    def set_home(self, camera: str = "") -> str:
        name, cam, _ = self.ezviz._camera(camera)
        ring = self._stops(name)
        if not ring:
            return "no room map yet - say 'scan the room' first"
        idx, sim = self.locate(name)
        if sim < KNOWN:
            return "I can't match the current view to my map; point at something I know first"
        lay = load_layout(); lay[name]["home"] = idx; save_layout(lay); self.at[name] = idx
        return f"home view for the {name} camera is now: {ring[idx]['area']}"

    def tidy_check(self, camera: str = "") -> str:
        name, cam, _ = self.ezviz._camera(camera)
        lay = load_layout().get(name)
        if not lay or not lay.get("stops"):
            return "scan the room first so I know what tidy looks like"
        base = lay.get("baseline", {})
        findings, scores = [], []
        for st in lay["stops"]:
            if st.get("outside"):
                continue
            self.goto(name, cam, st["i"], verify=False)
            b = base.get(str(st["i"]), {})
            ans = self.look(name, (
                f"This view normally shows: {', '.join(b.get('objects') or st['objects'])}. "
                "Compared with that, is anything out of place, left on the floor, piled up, or dirty? Reply with JSON only: "
                '{"tidy": 1-10, "issues": ["short items, empty if fine"]}'), True)
            try:
                j = json.loads(ans)
            except ValueError:
                j = {"tidy": None, "issues": [ans[:80]]}
            if j.get("tidy") is not None:
                try:
                    scores.append(float(j["tidy"]))
                except (TypeError, ValueError):
                    pass
            for it in (j.get("issues") or [])[:3]:
                findings.append(f"{st['area']}: {str(it)[:60]}")
        self.goto(name, cam, lay.get("home", 0), verify=False)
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
