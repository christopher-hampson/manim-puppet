"""A small local web server for the studio (standard library only).

Only listens on 127.0.0.1. Routes:

* ``/``                       the studio page (``static/``)
* ``/stream/puppet``          MJPEG of the live puppet
* ``/stream/camera``          MJPEG of the camera with tracking points
* ``/stream/body``            MJPEG of the optional body (arms) camera
* ``/api/state``              JSON status
* ``/api/takes``              JSON list of takes
* ``/api/rig``                handles, limbs and layers for the rigging editor
* ``/api/takes/<id>/code``    a Manim scene that replays the take
* ``/api/takes/<id>/data``    channels, lip sync and waveform for the take editor
* ``/takes/<file>``           take files (audio for playback, JSON)
* ``/api/check``               the rig check of the open puppet
* ``POST /api/cmd``           ``{"cmd": ..., ...}`` controls
* ``POST /api/import``        a Character Animator ``.puppet`` (the raw file, its name in
  ``X-Filename``): converted next to the open puppet, then opened
"""

from __future__ import annotations

import json
import mimetypes
import re
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .engine import Studio

#: the largest .puppet the studio accepts for import
MAX_IMPORT = 512 << 20

STATIC = Path(__file__).parent / "static"
TAKE_FILE = re.compile(r"^[a-z0-9_-]+(\.motion\.json|\.visemes\.json|\.wav)$")


def _handler(studio: Studio):
    class Handler(BaseHTTPRequestHandler):
        server_version = "manim-puppet-studio"

        def log_message(self, fmt, *args):  # quiet
            pass

        # -------------------------------------------------------- helpers
        def _send(self, code, body: bytes, ctype="application/json", extra=None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj).encode())

        def _stream(self, kind):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            seq = -1
            try:
                while not studio._stop.is_set():
                    with studio.frame_cond:
                        studio.frame_cond.wait_for(
                            lambda: getattr(studio, f"{kind}_seq") != seq or studio._stop.is_set(),
                            timeout=1.0)
                        jpg = getattr(studio, f"{kind}_jpeg")
                        seq = getattr(studio, f"{kind}_seq")
                    if jpg is None:
                        time.sleep(0.2)
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                     + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

        # -------------------------------------------------------- GET
        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                return self._file(STATIC / "index.html")
            if path.startswith("/static/"):
                name = path[len("/static/"):]
                f = (STATIC / name).resolve()
                if f.parent == STATIC.resolve() and f.is_file():
                    return self._file(f)
                return self._send(404, b"not found", "text/plain")
            if path == "/stream/puppet":
                return self._stream("puppet")
            if path == "/stream/camera":
                return self._stream("camera")
            if path == "/stream/body":
                return self._stream("body")
            if path == "/api/state":
                return self._json(studio.status())
            if path == "/api/takes":
                return self._json(studio.takes())
            if path == "/api/check":
                return self._json(studio.check_rig())
            if path == "/api/rig":
                return self._json({**studio.rig, "version": studio.rig_version})
            m = re.match(r"^/api/takes/([a-z0-9_-]+)/data$", path)
            if m:
                try:
                    return self._json(studio.take_data(m.group(1)))
                except KeyError:
                    return self._send(404, b"no such take", "text/plain")
            m = re.match(r"^/api/takes/([a-z0-9_-]+)/code$", path)
            if m:
                try:
                    return self._send(200, studio.take_code(m.group(1)).encode(), "text/plain")
                except (KeyError, StopIteration):
                    return self._send(404, b"no such take", "text/plain")
            m = re.match(r"^/takes/(.+)$", path)
            if m and TAKE_FILE.match(m.group(1)):
                f = studio.takes_dir / m.group(1)
                if f.is_file():
                    return self._file(f)
            return self._send(404, b"not found", "text/plain")

        def _file(self, f: Path):
            ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
            if f.suffix == ".js":
                ctype = "text/javascript"
            self._send(200, f.read_bytes(), ctype)

        # -------------------------------------------------------- POST
        def do_POST(self):
            if self.path not in ("/api/cmd", "/api/import"):
                return self._send(404, b"not found", "text/plain")
            if self.headers.get("Origin") not in (None, f"http://{self.headers.get('Host')}"):
                return self._send(403, b"cross-origin request refused", "text/plain")
            if self.path == "/api/import":
                return self._import()
            try:
                n = int(self.headers.get("Content-Length", 0))
                msg = json.loads(self.rfile.read(n) or b"{}")
                result = run_command(studio, msg)
            except (KeyError, ValueError, TypeError, FileExistsError) as exc:
                return self._json({"ok": False, "error": str(exc)}, 400)
            except Exception as exc:  # reported in the UI
                studio.log(str(exc), "error")
                return self._json({"ok": False, "error": str(exc)}, 500)
            self._json({"ok": True, **(result or {})})

        def _import(self):
            from urllib.parse import unquote

            n = int(self.headers.get("Content-Length", 0))
            if n <= 0:
                return self._json({"ok": False, "error": "no file was sent"}, 400)
            if n > MAX_IMPORT:
                return self._json({"ok": False, "error": f"that file is over {MAX_IMPORT >> 20} MB"}, 413)
            name = Path(unquote(self.headers.get("X-Filename", "puppet.puppet"))).name
            data = self.rfile.read(n)
            try:
                result = studio.import_puppet(data, name)
            except (ValueError, NotImplementedError, KeyError) as exc:
                return self._json({"ok": False, "error": str(exc)}, 400)
            except Exception as exc:  # reported in the UI
                studio.log(f"import failed: {exc}", "error")
                return self._json({"ok": False, "error": f"could not import {name}: {exc}"}, 500)
            self._json({"ok": True, **result})

    return Handler


def run_command(studio: Studio, msg: dict):
    cmd = msg["cmd"]
    if cmd == "record":
        studio.record()
    elif cmd == "stop":
        studio.stop()
    elif cmd == "play":
        studio.play(msg["take"], loop=bool(msg.get("loop", False)), start=float(msg.get("start", 0.0)))
    elif cmd == "seek":
        studio.seek(msg["take"], float(msg["t"]), paused=bool(msg.get("paused", True)))
    elif cmd == "pause":
        studio.pause()
    elif cmd == "edit_take":
        ops = msg["ops"]
        if not isinstance(ops, list) or not all(isinstance(o, dict) for o in ops):
            raise ValueError("ops must be a list of edits")
        return {"take": studio.edit_take(msg["take"], ops, save_as=msg.get("save_as"))}
    elif cmd == "rest_pose":
        studio.set_rest_pose()
    elif cmd == "camera":
        studio.set_camera(bool(msg["on"]))
    elif cmd == "mic":
        studio.set_mic(bool(msg["on"]))
    elif cmd == "setting":
        studio.set_setting(msg["path"], msg["value"])
    elif cmd == "trigger":
        studio.trigger(msg["set"], msg.get("option"))
    elif cmd == "drag":
        studio.drag(msg["limb"], msg.get("x"), msg.get("y"), msg.get("phase", "move"))
    elif cmd == "delete_take":
        studio.delete_take(msg["take"])
    elif cmd == "rename_take":
        studio.rename_take(msg["take"], msg["name"])
    elif cmd == "undo":
        return {"label": studio.undo()}
    elif cmd == "redo":
        return {"label": studio.redo()}
    elif cmd == "layer_base":
        studio.set_layer_base(msg.get("take") or None)
    elif cmd == "body_camera":
        studio.set_body_camera(bool(msg["on"]))
    elif cmd == "rig_mode":
        studio.set_rig_mode(bool(msg["on"]))
    elif cmd == "rig_move_handle":
        studio.rig_move_handle(msg["name"], float(msg["x"]), float(msg["y"]))
    elif cmd == "rig_add_handle":
        studio.rig_add_handle(msg["name"], msg["layer"], float(msg["x"]), float(msg["y"]))
    elif cmd == "rig_reset_handle":
        studio.rig_reset_handle(msg["name"])
    elif cmd == "rig_set_limb":
        studio.rig_set_limb(msg["name"], list(msg["joints"]), list(msg.get("segments") or []),
                            float(msg.get("bend", 1.0)))
    elif cmd == "rig_remove_limb":
        studio.rig_remove_limb(msg["name"])
    elif cmd == "rig_set_dangle":
        settings = msg.get("settings")
        if settings is not None and not isinstance(settings, dict):
            raise ValueError("settings must be an object")
        studio.rig_set_dangle(msg["limb"], settings)
    elif cmd == "save_settings":
        return {"path": str(studio.save_settings_to_puppet())}
    else:
        raise ValueError(f"unknown command {cmd!r}")


def serve(studio: Studio, port: int = 8765, open_browser: bool = True):
    """Run the studio until Ctrl+C."""
    httpd = ThreadingHTTPServer(("127.0.0.1", port), _handler(studio))
    httpd.daemon_threads = True
    url = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"manim-puppet studio: {url}  (Ctrl+C to quit)")
    if open_browser:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        studio.close()
        httpd.server_close()
    return url


def start_background(studio: Studio, port: int = 0):
    """Start the server on a thread; returns ``(httpd, url)`` (for tests)."""
    httpd = ThreadingHTTPServer(("127.0.0.1", port), _handler(studio))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}/"
