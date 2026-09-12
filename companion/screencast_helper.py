#!/usr/bin/python3
"""Live screen feed for Nova, via the xdg-desktop-portal ScreenCast API.

Runs on the SYSTEM python (needs PyGObject: Gio for the portal, Gst for the
PipeWire stream, GdkPixbuf to write PNGs). The companion daemon starts it
once and talks to it over stdin/stdout:

    -> "frame /path/to/out.png"      (one request per line)
    <- "ok /path/to/out.png 1920 1080"   or   "error <reason>"

On first use GNOME asks "Share your screen?" once; the permission is
remembered through the portal's restore token, saved next to the config, so
later starts are silent. GNOME shows its orange screen-share indicator while
the feed is open - that is Nova's "I can see the screen" light.

The compositor only sends frames when something changes, so an idle screen
costs nothing; the newest frame is always kept in memory.
"""
import os
import secrets
import sys
from pathlib import Path

import gi
gi.require_version("Gst", "1.0")
gi.require_version("GdkPixbuf", "2.0")
from gi.repository import Gio, GLib, Gst, GdkPixbuf  # noqa: E402

PORTAL = "org.freedesktop.portal.Desktop"
PORTAL_PATH = "/org/freedesktop/portal/desktop"
TOKEN_FILE = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "companion" / "screencast.token"

MONITOR = 1          # source type
CURSOR_EMBEDDED = 2  # draw the pointer into the frames
PERSIST_UNTIL_REVOKED = 2


def say(line: str) -> None:
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


class Portal:
    def __init__(self) -> None:
        self.bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
        self.sender = self.bus.get_unique_name()[1:].replace(".", "_")
        self.proxy = Gio.DBusProxy.new_sync(self.bus, Gio.DBusProxyFlags.NONE, None, PORTAL, PORTAL_PATH,
                                            "org.freedesktop.portal.ScreenCast", None)

    def request(self, method: str, sig: str, positional: tuple, options: dict, timeout_s: float = 300.0):
        """Call a portal method (positional args + options a{sv}) and wait for
        its Request's Response signal."""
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
        args = GLib.Variant(sig, (*positional, opts))
        self.proxy.call_sync(method, args, Gio.DBusCallFlags.NONE, int(timeout_s * 1000), None)
        GLib.timeout_add(int(timeout_s * 1000), loop.quit)
        loop.run()
        self.bus.signal_unsubscribe(sub)
        if "code" not in result:
            raise RuntimeError(f"{method}: no response from the portal")
        if result["code"] != 0:
            raise RuntimeError(f"{method}: {'cancelled by the user' if result['code'] == 1 else 'portal error'}")
        return result["results"]

    def open(self):
        session_token = "companion" + secrets.token_hex(4)
        res = self.request("CreateSession", "(a{sv})", (), {"session_handle_token": GLib.Variant("s", session_token)})
        session = res["session_handle"]
        opts = {"types": GLib.Variant("u", MONITOR), "multiple": GLib.Variant("b", False),
                "cursor_mode": GLib.Variant("u", CURSOR_EMBEDDED), "persist_mode": GLib.Variant("u", PERSIST_UNTIL_REVOKED)}
        if TOKEN_FILE.exists():
            tok = TOKEN_FILE.read_text().strip()
            if tok:
                opts["restore_token"] = GLib.Variant("s", tok)
        self.request("SelectSources", "(oa{sv})", (session,), opts)
        res = self.request("Start", "(osa{sv})", (session, ""), {})
        if res.get("restore_token"):
            TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
            TOKEN_FILE.write_text(res["restore_token"])
        streams = res.get("streams") or []
        if not streams:
            raise RuntimeError("the portal returned no stream")
        node_id = streams[0][0]
        fd_reply, fd_list = self.proxy.call_with_unix_fd_list_sync(
            "OpenPipeWireRemote", GLib.Variant("(oa{sv})", (session, {})), Gio.DBusCallFlags.NONE, 10000, None, None)
        fd = fd_list.get(fd_reply.unpack()[0])
        return node_id, fd


def node_serial(node_id: int, fd: int) -> str:
    """The portal reports the stream's node *id*; pipewiresrc selects by
    *serial* (or name). Enumerate what the portal remote exposes and map."""
    prov = Gst.DeviceProviderFactory.get_by_name("pipewiredeviceprovider")
    if prov is None:
        return str(node_id)
    # The provider closes the fd it is given when it stops; hand it a copy.
    prov.set_property("fd", os.dup(fd))
    prov.start()
    try:
        for _ in range(20):
            for d in prov.get_devices():
                props = d.get_properties()
                if props.has_field("object.id") and props.get_string("object.id") == str(node_id):
                    return props.get_string("object.serial") or str(node_id)
            import time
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
        sys.stderr.write(f"[screencast] node id {node_id} -> target {target} (fd {fd})\n")
        self.pipeline = Gst.parse_launch(
            f"pipewiresrc fd={fd} target-object={target} do-timestamp=true ! videoconvert ! "
            f"video/x-raw,format=RGB ! appsink name=sink emit-signals=true drop=true max-buffers=1 sync=false")
        sink = self.pipeline.get_by_name("sink")
        sink.connect("new-sample", self._on_sample)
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
            stride = info.size // h
            pix = GdkPixbuf.Pixbuf.new_from_bytes(GLib.Bytes.new(info.data), GdkPixbuf.Colorspace.RGB, False, 8, w, h, stride)
            pix.savev(path, "png", [], [])
        finally:
            buf.unmap(info)
        return f"ok {path} {w} {h}"


def main() -> int:
    try:
        portal = Portal()               # must stay alive: the session dies with it
        node_id, fd = portal.open()
    except Exception as exc:
        say(f"error {exc}")
        return 1
    feed = Feed(node_id, fd)
    feed.portal = portal
    loop = GLib.MainLoop()

    def on_stdin(channel, cond):
        line = sys.stdin.readline()
        if not line:
            loop.quit()
            return False
        parts = line.strip().split(" ", 1)
        if parts[0] == "frame" and len(parts) == 2:
            say(feed.write_png(parts[1]))
        elif parts[0] == "quit":
            loop.quit()
        else:
            say("error unknown command")
        return True

    GLib.io_add_watch(sys.stdin, GLib.IO_IN | GLib.IO_HUP, on_stdin)
    loop.run()
    feed.pipeline.set_state(Gst.State.NULL)
    return 0


if __name__ == "__main__":
    sys.exit(main())
