#!/usr/bin/python3
"""Nova's window onto the desktop: one xdg-desktop-portal session that gives
BOTH a live screen feed (ScreenCast) and pointer/keyboard injection
(RemoteDesktop) in the SAME pixel coordinates. Runs on the system python
(PyGObject: Gio, Gst, GdkPixbuf).

Why the portal and not /dev/uinput: on GNOME Wayland a virtual tablet gets
its own cursor mapped to the built-in display and a virtual mouse is subject
to pointer acceleration, so "move to (x, y)" never lands where the screenshot
says. RemoteDesktop moves the real pointer to exact stream coordinates.

Protocol on stdin/stdout, one request per line, one reply per line:
    frame PATH                  -> ok PATH W H            write the newest frame as PNG
    move X Y                    -> ok                     absolute pointer move (stream pixels)
    button left|right|middle down|up|click   -> ok
    scroll DX DY                -> ok                     wheel steps (+DY = down)
    key EVDEVCODE down|up       -> ok                     keyboard by evdev keycode
    text <utf-8>                -> ok N                   type text (keysyms; any unicode)
    quit
The first line printed is "ready W H" or "error ...".
GNOME asks once ("Share your screen / allow remote control"); the restore
token is saved next to the config so later starts are silent.
"""
import os
import secrets
import sys
import time
from pathlib import Path

import gi
gi.require_version("Gst", "1.0")
gi.require_version("GdkPixbuf", "2.0")
from gi.repository import Gio, GLib, Gst, GdkPixbuf  # noqa: E402

PORTAL = "org.freedesktop.portal.Desktop"
PORTAL_PATH = "/org/freedesktop/portal/desktop"
CFG = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "companion"
TOKEN_FILE = CFG / "desktop.token"

MONITOR = 1
CURSOR_EMBEDDED = 2
PERSIST_UNTIL_REVOKED = 2
DEV_KEYBOARD, DEV_POINTER = 1, 2
BTN = {"left": 0x110, "right": 0x111, "middle": 0x112}


def say(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


class Portal:
    def __init__(self) -> None:
        self.bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        self.sender = self.bus.get_unique_name()[1:].replace(".", "_")
        self.rd = Gio.DBusProxy.new_sync(self.bus, Gio.DBusProxyFlags.NONE, None, PORTAL, PORTAL_PATH,
                                         "org.freedesktop.portal.RemoteDesktop", None)
        self.sc = Gio.DBusProxy.new_sync(self.bus, Gio.DBusProxyFlags.NONE, None, PORTAL, PORTAL_PATH,
                                         "org.freedesktop.portal.ScreenCast", None)
        self.session = None
        self.stream_id = None

    def request(self, proxy, method: str, sig: str, positional: tuple, options: dict, timeout_s: float = 300.0):
        token = "companion" + secrets.token_hex(6)
        req_path = f"/org/freedesktop/portal/desktop/request/{self.sender}/{token}"
        result = {}
        loop = GLib.MainLoop()

        def on_response(conn, sender, path, iface, signal, params):
            result["code"], result["results"] = params.unpack()
            loop.quit()

        sub = self.bus.signal_subscribe(PORTAL, "org.freedesktop.portal.Request", "Response", req_path, None,
                                        Gio.DBusSignalFlags.NONE, on_response)
        opts = dict(options); opts["handle_token"] = GLib.Variant("s", token)
        proxy.call_sync(method, GLib.Variant(sig, (*positional, opts)), Gio.DBusCallFlags.NONE, int(timeout_s * 1000), None)
        GLib.timeout_add(int(timeout_s * 1000), loop.quit)
        loop.run()
        self.bus.signal_unsubscribe(sub)
        if "code" not in result:
            raise RuntimeError(f"{method}: no response from the portal")
        if result["code"] != 0:
            raise RuntimeError(f"{method}: {'cancelled by the user' if result['code'] == 1 else 'portal error'}")
        return result["results"]

    def open(self):
        st = "companion" + secrets.token_hex(4)
        res = self.request(self.rd, "CreateSession", "(a{sv})", (), {"session_handle_token": GLib.Variant("s", st)})
        self.session = res["session_handle"]
        dev = {"types": GLib.Variant("u", DEV_KEYBOARD | DEV_POINTER), "persist_mode": GLib.Variant("u", PERSIST_UNTIL_REVOKED)}
        if TOKEN_FILE.exists() and TOKEN_FILE.read_text().strip():
            dev["restore_token"] = GLib.Variant("s", TOKEN_FILE.read_text().strip())
        self.request(self.rd, "SelectDevices", "(oa{sv})", (self.session,), dev)
        self.request(self.sc, "SelectSources", "(oa{sv})", (self.session,),
                     {"types": GLib.Variant("u", MONITOR), "multiple": GLib.Variant("b", False),
                      "cursor_mode": GLib.Variant("u", CURSOR_EMBEDDED)})
        res = self.request(self.rd, "Start", "(osa{sv})", (self.session, ""), {})
        if res.get("restore_token"):
            TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
            TOKEN_FILE.write_text(res["restore_token"])
        streams = res.get("streams") or []
        if not streams:
            raise RuntimeError("the portal returned no stream")
        self.stream_id = streams[0][0]
        fd_reply, fd_list = self.sc.call_with_unix_fd_list_sync(
            "OpenPipeWireRemote", GLib.Variant("(oa{sv})", (self.session, {})), Gio.DBusCallFlags.NONE, 10000, None, None)
        return self.stream_id, fd_list.get(fd_reply.unpack()[0])

    # ---- input -----------------------------------------------------------
    def _call(self, method, sig, *args):
        self.rd.call_sync(method, GLib.Variant(sig, (self.session, {}, *args)), Gio.DBusCallFlags.NONE, 5000, None)

    def move(self, x: float, y: float) -> None:
        self._call("NotifyPointerMotionAbsolute", "(oa{sv}udd)", self.stream_id, float(x), float(y))

    def button(self, name: str, state: int) -> None:
        self._call("NotifyPointerButton", "(oa{sv}iu)", BTN[name], state)

    def scroll(self, dx: int, dy: int) -> None:
        if dy:
            self._call("NotifyPointerAxisDiscrete", "(oa{sv}ui)", 0, int(dy))
        if dx:
            self._call("NotifyPointerAxisDiscrete", "(oa{sv}ui)", 1, int(dx))

    def keycode(self, code: int, state: int) -> None:
        self._call("NotifyKeyboardKeycode", "(oa{sv}iu)", int(code), state)

    def keysym(self, sym: int, state: int) -> None:
        self._call("NotifyKeyboardKeysym", "(oa{sv}iu)", int(sym), state)

    def type_text(self, text: str, delay: float = 0.012) -> int:
        n = 0
        for ch in text:
            if ch == "\n":
                sym = 0xff0d          # Return
            elif ch == "\t":
                sym = 0xff09
            elif ord(ch) < 0x100:
                sym = ord(ch)         # Latin-1 keysyms equal the code point
            else:
                sym = 0x01000000 | ord(ch)   # Unicode keysym
            self.keysym(sym, 1); time.sleep(delay / 2)
            self.keysym(sym, 0); time.sleep(delay / 2)
            n += 1
        return n


def node_serial(node_id: int, fd: int) -> str:
    prov = Gst.DeviceProviderFactory.get_by_name("pipewiredeviceprovider")
    if prov is None:
        return str(node_id)
    prov.set_property("fd", os.dup(fd))
    prov.start()
    try:
        for _ in range(20):
            for d in prov.get_devices():
                props = d.get_properties()
                if props.has_field("object.id") and props.get_string("object.id") == str(node_id):
                    return props.get_string("object.serial") or str(node_id)
            time.sleep(0.1)
    finally:
        prov.stop()
    return str(node_id)


class Feed:
    def __init__(self, node_id: int, fd: int) -> None:
        Gst.init(None)
        self.last = None
        self.size = (0, 0)
        target = node_serial(node_id, fd)
        self.pipeline = Gst.parse_launch(
            f"pipewiresrc fd={fd} target-object={target} do-timestamp=true ! videoconvert ! "
            f"video/x-raw,format=RGB ! appsink name=sink emit-signals=true drop=true max-buffers=1 sync=false")
        self.pipeline.get_by_name("sink").connect("new-sample", self._on_sample)
        self.pipeline.set_state(Gst.State.PLAYING)

    def _on_sample(self, sink):
        sample = sink.emit("pull-sample")
        if sample is not None:
            caps = sample.get_caps().get_structure(0)
            self.size = (caps.get_value("width"), caps.get_value("height"))
            self.last = sample
            if not getattr(self, "_announced", False):
                self._announced = True
                say(f"ready {self.size[0]} {self.size[1]}")
        return Gst.FlowReturn.OK

    def write_png(self, path: str) -> str:
        sample = self.last
        if sample is None:
            return "error no frame yet"
        buf = sample.get_buffer()
        ok, info = buf.map(Gst.MapFlags.READ)
        if not ok:
            return "error cannot map frame"
        try:
            w, h = self.size
            pix = GdkPixbuf.Pixbuf.new_from_bytes(GLib.Bytes.new(info.data), GdkPixbuf.Colorspace.RGB, False, 8, w, h, info.size // h)
            pix.savev(path, "png", [], [])
        finally:
            buf.unmap(info)
        return f"ok {path} {w} {h}"


def main() -> int:
    try:
        portal = Portal()                 # must stay alive: the session dies with it
        node_id, fd = portal.open()
    except Exception as exc:
        say(f"error {exc}")
        return 1
    feed = Feed(node_id, fd)
    loop = GLib.MainLoop()

    def handle(line: str) -> str:
        parts = line.strip().split(" ")
        cmd = parts[0] if parts else ""
        try:
            if cmd == "frame" and len(parts) >= 2:
                return feed.write_png(" ".join(parts[1:]))
            if cmd == "move" and len(parts) == 3:
                w, h = feed.size
                x = min(max(float(parts[1]), 0), max(w - 1, 0)); y = min(max(float(parts[2]), 0), max(h - 1, 0))
                portal.move(x, y); return "ok"
            if cmd == "button" and len(parts) == 3 and parts[1] in BTN:
                if parts[2] == "click":
                    portal.button(parts[1], 1); time.sleep(0.03); portal.button(parts[1], 0)
                else:
                    portal.button(parts[1], 1 if parts[2] == "down" else 0)
                return "ok"
            if cmd == "scroll" and len(parts) == 3:
                portal.scroll(int(parts[1]), int(parts[2])); return "ok"
            if cmd == "key" and len(parts) == 3:
                portal.keycode(int(parts[1]), 1 if parts[2] == "down" else 0); return "ok"
            if cmd == "text":
                raw = line.rstrip("\n")[5:]
                raw = raw.replace("\\n", "\n").replace("\\t", "\t").replace("\\\\", "\\")
                return f"ok {portal.type_text(raw)}"
            if cmd == "quit":
                loop.quit(); return "ok"
        except Exception as exc:
            return f"error {exc}"
        return "error unknown command"

    def on_stdin(channel, cond):
        line = sys.stdin.readline()
        if not line:
            loop.quit(); return False
        say(handle(line))
        return True

    GLib.io_add_watch(sys.stdin, GLib.IO_IN | GLib.IO_HUP, on_stdin)
    loop.run()
    feed.pipeline.set_state(Gst.State.NULL)
    return 0


if __name__ == "__main__":
    sys.exit(main())
