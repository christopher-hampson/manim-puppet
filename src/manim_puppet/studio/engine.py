"""The studio engine: camera, microphone, live puppet, recording and takes.

Threads:

* camera: reads frames, tracks the face (MediaPipe), smooths the values;
* audio: microphone (``sounddevice``) or a video file's soundtrack, with a
  live viseme guess for the preview;
* render: poses the puppet from the live inputs (or a take being played),
  draws it with Manim's Cairo camera and publishes a JPEG;
* body camera (optional): a second camera that tracks only the arms;
* sampler: while recording, stores every armed input 30 times a second.

Changes to takes, settings and the puppet file go through
:class:`~manim_puppet.studio.history.History`, so they can be undone.

Only the render thread touches the :class:`~manim_puppet.Puppet`; everything
else sends it commands through :meth:`Studio.call`.
"""

from __future__ import annotations

import io
import json
import shutil
import math
import queue
import re
import threading
import time
import wave
from collections import deque
from copy import deepcopy
from pathlib import Path

import numpy as np

from .. import bundle
from ..lipsync import SR, classify, features, lipsync
from ..naming import norm
from ..puppet import Puppet
from ..tracks import MotionTrack, Pose, VisemeTrack
from . import editing
from .history import History, restore_bytes

FACE = ("head_x", "head_y", "head_tilt", "head_turn", "head_nod", "head_scale")
BROWS = ("brow_left", "brow_right", "brow_angle_left", "brow_angle_right")
GAZE = ("gaze_x", "gaze_y")
BLINK = ("blink_left", "blink_right")
MOUTH = ("mouth_open", "smile")
RECORD_RATE = 30.0
PREVIEW_FPS = 24.0
# channels each record-arming chip covers (for recording a layer over a take)
ARMED_CHANNELS = {"face": FACE, "eyebrows": BROWS, "gaze": GAZE, "blink": BLINK, "mouth": MOUTH,
                  "arms": ("arm.",), "dragger": ("limb.",), "triggers": ("swap.",)}
TRIGGER_KEYS = "1234567890qwetyuioasdfghjklzxcvbnm"  # not R (record) or P (rest pose)

DEFAULT_SETTINGS = {
    "mirror": True,
    "countdown": 3,
    "face": {"enabled": True, "head_position": 1.0, "head_tilt": 1.0, "head_turn": 1.0,
             "head_scale": 1.0, "head_nod": 1.0, "eyebrows": 1.0, "smoothing": 0.4},
    "gaze": {"enabled": True, "strength": 1.0},
    "blink": {"camera": True, "auto": False},
    "lipsync": {"enabled": True, "gate_db": -45.0},
    "breathe": {"enabled": True, "rate": 13.0, "depth": 0.02},
    "turner": {"parallax": 0.06, "view_threshold": 0.5},
    "limits": {"head_x": 0.12, "head_y": 0.06, "head_tilt": 25.0},
    "dragger": {"hold": False},
    # arm tracking from the camera (MediaPipe Pose); off by default as it costs a little speed
    "arms": {"enabled": False, "strength": 1.0, "smoothing": 0.4},
    "body": {"follow": 0.0, "follow_tilt": 0.0, "follow_turn": 0.0, "lag": 0.0, "shoulder_lift": 0.0},
    "arm": {"face": True, "eyebrows": True, "gaze": True, "blink": True, "mouth": True,
            "lipsync": True, "dragger": True, "triggers": True, "arms": True},
}


def _safe_stem(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_-]+", "-", name.strip()).strip("-").lower()
    return s or "take"


def write_wav(path, samples: np.ndarray, sr: int = SR):
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def _toml_key(k: str) -> str:
    return k if re.fullmatch(r"[A-Za-z0-9_-]+", k) else json.dumps(k)


def _table_pattern(name: str):
    # the table's own lines, up to a blank line or the next table (keeps the
    # comments written above the following table)
    return re.compile(rf"^\[{re.escape(name)}\][^\n]*\n(?:(?!\[)[^\n]*\S[^\n]*\n?)*", re.M)


def remove_toml_table(path: Path, name: str) -> None:
    """Remove a ``[table]`` block from a TOML file (no error if it isn't there)."""
    text = path.read_text() if path.exists() else ""
    text = _table_pattern(name).sub("", text, count=1)
    path.write_text(re.sub(r"\n{3,}", "\n\n", text).rstrip("\n") + "\n")


def update_toml_tables(path: Path, tables: dict[str, dict]) -> None:
    """Replace (or add) whole ``[table]`` blocks in a TOML file, keeping the rest."""
    text = path.read_text() if path.exists() else ""
    for name, values in tables.items():
        block = f"[{name}]\n" + "".join(f"{_toml_key(k)} = {_toml_value(v)}\n" for k, v in values.items())
        # the table's own lines, up to a blank line or the next table (keeps the
        # comments written above the following table)
        pat = _table_pattern(name)
        if pat.search(text):
            text = pat.sub(lambda _m: block, text, count=1)
        else:
            text = text.rstrip("\n") + "\n\n" + block
    path.write_text(text.rstrip("\n") + "\n")


def _toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float, np.floating, np.integer)):
        return f"{float(v):.6g}" if isinstance(v, (float, np.floating)) else str(int(v))
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{_toml_key(k)} = {_toml_value(x)}" for k, x in v.items()) + " }"
    return json.dumps(str(v))


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------
class CameraInput:
    """Webcam (index) or a video file played back in real time, looping."""

    def __init__(self, source):
        import cv2

        self.cv2 = cv2
        self.is_file = not isinstance(source, int)
        self.cap = cv2.VideoCapture(str(source) if self.is_file else source)
        if not self.cap.isOpened():
            raise RuntimeError(f"could not open camera {source!r}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self._t0 = time.monotonic()
        self._n = 0

    def read(self):
        if self.is_file:  # pace like a live camera
            due = self._t0 + self._n / self.fps
            delay = due - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        ok, frame = self.cap.read()
        if not ok and self.is_file:
            self.cap.set(self.cv2.CAP_PROP_POS_FRAMES, 0)
            self._t0, self._n = time.monotonic(), 0
            ok, frame = self.cap.read()
        self._n += 1
        return frame if ok else None

    def close(self):
        self.cap.release()


class AudioInput:
    """Microphone through ``sounddevice``, or a file's soundtrack in real time."""

    BLOCK = 320  # 20 ms at 16 kHz

    def __init__(self, on_block, file=None):
        self.on_block = on_block
        self.file = file
        self._stream = None
        self._stop = threading.Event()
        self.name = ""

    def start(self):
        if self.file is not None:
            from ..lipsync import load_audio

            x = load_audio(self.file)
            if not len(x):
                raise RuntimeError("the video has no sound")
            self.name = f"soundtrack of {Path(self.file).name}"
            threading.Thread(target=self._play_file, args=(x,), daemon=True).start()
            return
        import sounddevice as sd

        def cb(indata, frames, t, status):
            self.on_block(indata[:, 0].astype(np.float32).copy())

        self._stream = sd.InputStream(samplerate=SR, channels=1, blocksize=self.BLOCK,
                                      dtype="float32", callback=cb)
        self._stream.start()
        dev = sd.query_devices(kind="input")
        self.name = dev.get("name", "microphone") if isinstance(dev, dict) else "microphone"

    def _play_file(self, x):
        t0, i = time.monotonic(), 0
        while not self._stop.is_set():
            due = t0 + i / SR
            delay = due - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            block = x[i:i + self.BLOCK]
            if len(block) < self.BLOCK:  # loop with the video
                t0, i = time.monotonic(), 0
                continue
            self.on_block(block.astype(np.float32))
            i += self.BLOCK

    def close(self):
        self._stop.set()
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()


# --------------------------------------------------------------------------
def _fast_camera_class():
    """A Manim ``Camera`` that caches each path's subpath layout.

    Puppet parts only move rigidly (or by mesh warps that keep the point
    count), so where a path splits into subpaths never changes; Manim
    recomputes it for every shape on every frame, which dominates the
    preview's draw time.
    """
    from manim import Camera

    class FastCamera(Camera):
        _layout: dict = {}

        def set_cairo_context_path(self, ctx, vmobject):
            points = self.transform_points_pre_display(vmobject, vmobject.points)
            n = len(points)
            if n == 0:
                return self
            key = id(vmobject)
            lay = self._layout.get(key)
            if lay is None or lay[0] != n or lay[1] is not vmobject:
                nppcc = vmobject.n_points_per_cubic_curve
                subs = []
                for a, b in vmobject.get_subpath_split_indices_from_points(points, n_dims=2):
                    a, b = int(a), int(b)
                    if b - a >= nppcc:
                        closed = bool(vmobject.consider_points_equals_2d(points[a], points[b - 1]))
                        subs.append((a, b, closed))
                lay = self._layout[key] = (n, vmobject, subs)
            ctx.new_path()
            xy = points[:, :2].ravel().tolist()
            move, curve, new_sub, close = ctx.move_to, ctx.curve_to, ctx.new_sub_path, ctx.close_path
            for a, b, closed in lay[2]:
                new_sub()
                move(xy[2 * a], xy[2 * a + 1])
                for i in range(2 * a + 2, 2 * b - 5, 8):
                    curve(*xy[i:i + 6])
                if closed:
                    close()
            return self

    return FastCamera


class Studio:
    """Live puppet performance with recording, like Character Animator.

    Parameters
    ----------
    puppet
        A ``.pupp`` bundle folder (or an older ``.toml`` / ``.svg`` puppet).
        Takes are saved into the bundle's ``takes/`` folder.
    camera
        Webcam index, a video file, or ``None`` for no camera.
    microphone
        Use the microphone (or, with a video file, its soundtrack).
    takes
        Folder for recorded takes (default: the bundle's ``takes/``, or
        ``takes`` next to an older puppet file).
    size
        Pixel size of the (square) puppet preview.
    body_camera
        A second webcam index or video file used only for arm tracking (say,
        one further back that sees your whole upper body), while ``camera``
        tracks the face. Both are recorded into the same take.
    history_cache
        Folder for this session's undo data (default: in the user cache).
    """

    def __init__(self, puppet, *, camera=0, microphone: bool = True, takes=None,
                 size: int = 720, start_camera: bool = True, body_camera=None,
                 history_cache=None):
        self._takes_override = takes
        self._set_paths(puppet)
        self.size = size
        self.camera_source = camera
        self.body_source = body_camera
        self.want_mic = microphone
        self.settings = deepcopy(DEFAULT_SETTINGS)
        if body_camera is not None:
            self.settings["arms"]["enabled"] = True
        self.history = History(cache=history_cache)

        self._lock = threading.RLock()
        self._cmds: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self.messages: deque = deque(maxlen=20)

        # live inputs
        self.face_raw: dict[str, float] = {}
        self.face_found = False
        self.arms_raw: dict[str, float] = {}
        self.arms_found = False
        self._arm_solver = None
        self.face_time = 0.0
        self.calibrating_until = 0.0
        self._solver = None
        self.camera_on = False
        self.camera_error = ""
        self.camera_jpeg: bytes | None = None
        self.camera_seq = 0
        self.body_on = False
        self.body_error = ""
        self.body_jpeg: bytes | None = None
        self.body_seq = 0
        self.mic_on = False
        self.mic_error = ""
        self.mic_name = ""
        self.mic_db = -90.0
        self._ring = np.zeros(SR, np.float32)  # last second of audio
        self.live_viseme = "Neutral"
        self.drags: dict[str, list] = {}       # limb -> [rest point, active, returning info]
        self.triggers: dict[str, int | None] = {}

        # recording / playback
        self.state = "live"  # live | countdown | recording | playing
        self.countdown_end = 0.0
        self.rec_start = 0.0
        self._rows: list = []
        self._audio_rec: list | None = None
        self._live_visemes: list = []
        self.playing: dict | None = None
        self.last_take: str | None = None
        #: take to record a new layer over (``None``: record a fresh take)
        self.layer_base: str | None = None
        self._layering: dict | None = None    # while recording over a take
        self.takes_version = 0                 # bumps when the takes list changes
        #: rigging editor: the puppet holds its rest pose and the rig is drawn over it
        self.rig_mode = False
        self.rig: dict = {}                    # handles, limbs, layers (image coordinates)
        self.rig_version = 0
        self._new_puppet = None                # a reloaded puppet for the render thread

        # puppet + renderer (built on the render thread's first loop)
        self.puppet_jpeg: bytes | None = None
        self.puppet_seq = 0
        self.frame_cond = threading.Condition()
        self.handles: dict = {}
        self.render_ms = 0.0
        self._threads: list[threading.Thread] = []
        self._start_camera = start_camera
        self._ready = threading.Event()
        self.puppet_info: dict = {}

    # ------------------------------------------------------------ lifecycle
    def _set_paths(self, puppet):
        """Point the studio at ``puppet``: where it saves settings and takes."""
        puppet_path = Path(puppet).resolve()
        bundle_dir = None
        if puppet_path.suffix.lower() == bundle.SUFFIX or puppet_path.is_dir():
            if not puppet_path.is_dir():
                raise bundle.BundleError(
                    f"{puppet_path.name} is a packed bundle and the studio saves takes into it: "
                    f"unpack it first (manim-puppet unpack {puppet_path.name} -o <folder>)")
            bundle_dir = bundle.check_folder(puppet_path)
        self.puppet_path, self.bundle_dir = puppet_path, bundle_dir
        #: the file that "Save settings to puppet" writes
        self.settings_path = (bundle_dir / bundle.MANIFEST if bundle_dir else puppet_path)
        default_takes = (bundle_dir / bundle.TAKES if bundle_dir else puppet_path.parent / "takes")
        self.takes_dir = Path(self._takes_override) if self._takes_override else default_takes
        self.takes_dir.mkdir(parents=True, exist_ok=True)

    def open_puppet(self, puppet) -> dict:
        """Switch the studio to another puppet (a ``.pupp`` folder or a ``.toml``/``.svg``).

        Recording or playback stops, undo history starts again, and the
        takes list becomes the new puppet's. The puppet is loaded here, so a
        broken one is refused and the current one stays."""
        old = (self.puppet_path, self.bundle_dir, self.settings_path, self.takes_dir)
        override, self._takes_override = self._takes_override, None   # takes= was for the first puppet
        try:
            self._set_paths(puppet)
            p = self._build_puppet()
        except Exception:
            self.puppet_path, self.bundle_dir, self.settings_path, self.takes_dir = old
            self._takes_override = override
            raise
        if self.state != "live":
            self.stop()
        self.state, self.playing = "live", None
        with self._lock:
            self.settings = deepcopy(DEFAULT_SETTINGS)
            if self.body_source is not None:
                self.settings["arms"]["enabled"] = True
            self._config = p.config
            self._load_settings_from(p)
        self.history.clear()
        self._new_puppet = p
        self._takes_changed()
        self.log(f"Opened {self.puppet_path.name}")
        return {"puppet": self.puppet_path.name}

    def import_puppet(self, data: bytes, filename: str, folder=None) -> dict:
        """Convert an uploaded Character Animator ``.puppet`` and open it.

        The bundle goes next to the current puppet (or into ``folder``) as
        ``<Name>.pupp``, numbered if that name is taken. Returns the new
        puppet's name, its folder, and the rig check of it."""
        import tempfile

        from ..ch_import import import_puppet
        from ..check import check

        if not filename.lower().endswith(".puppet"):
            raise ValueError("choose a Character Animator .puppet file")
        if not data.startswith(b"PK"):
            raise ValueError(f"{filename} is not a .puppet archive (a .puppet is a zip file)")
        base = Path(folder) if folder else (self.bundle_dir or self.puppet_path).parent
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(filename).stem).strip("._") or "Imported"
        out, n = base / f"{stem}{bundle.SUFFIX}", 2
        while out.exists():
            out, n = base / f"{stem}_{n}{bundle.SUFFIX}", n + 1
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "upload.puppet"
            src.write_bytes(data)
            try:
                summary = import_puppet(src, out)
            except Exception:
                shutil.rmtree(out, ignore_errors=True)
                raise
        self.open_puppet(out)
        return {"puppet": out.name, "folder": str(out), "takes": len(summary["takes"]),
                "skipped": summary.get("skipped", []), "check": check(out).to_dict()}

    def start(self):
        t = threading.Thread(target=self._render_loop, daemon=True, name="render")
        t.start()
        self._threads.append(t)
        if not self._ready.wait(120):
            raise RuntimeError("puppet did not load")
        if self.puppet_error:
            raise RuntimeError(self.puppet_error)
        if self.camera_source is not None and self._start_camera:
            self.set_camera(True)
        if self.body_source is not None and self._start_camera:
            self.set_body_camera(True)
        if self.want_mic:
            self.set_mic(True)
        t = threading.Thread(target=self._sample_loop, daemon=True, name="sampler")
        t.start()
        self._threads.append(t)
        return self

    def close(self):
        self._stop.set()
        self.set_camera(False)
        self.set_body_camera(False)
        self.set_mic(False)
        for t in threading.enumerate():
            if t.name in ("camera", "body-camera", "render", "sampler", "visemes") and t is not threading.current_thread():
                t.join(timeout=3)

    def log(self, text, level="info"):
        self.messages.append({"t": time.time(), "level": level, "text": text})

    def call(self, fn):
        """Run ``fn(puppet)`` on the render thread."""
        self._cmds.put(fn)

    # ------------------------------------------------------------ camera
    def set_camera(self, on: bool):
        if on and not self.camera_on:
            if self.camera_source is None:
                self.camera_error = "no camera source"
                return
            self.camera_on = True
            self.camera_error = ""
            t = threading.Thread(target=self._camera_loop, daemon=True, name="camera")
            t.start()
        elif not on:
            self.camera_on = False

    def set_rest_pose(self, seconds: float = 1.0):
        """Capture your neutral face (Character Animator's *Set Rest Pose*)."""
        if self._solver is not None:
            self._solver.reset_calibration()
        if self._arm_solver is not None:
            self._arm_solver.reset_calibration()
        self.calibrating_until = time.monotonic() + seconds
        self.log("Set rest pose: hold a neutral face")

    def _camera_loop(self):
        try:
            import cv2

            from ..mocap import ArmSolver, FaceSolver, FaceTracker, draw_arms
            cam = CameraInput(self.camera_source)
            tracker = FaceTracker()
            body = None
        except Exception as exc:  # missing extras, no device...
            self.camera_on = False
            self.camera_error = (f"{exc}. Install the camera extras: uv sync --extra studio"
                                 if isinstance(exc, ImportError) else str(exc))
            self.log(f"Camera: {self.camera_error}", "error")
            return
        self._solver = FaceSolver(mirror=self.settings["mirror"])
        if self._arm_solver is None:
            self._arm_solver = ArmSolver(mirror=self.settings["mirror"])
        self.set_rest_pose(1.0)
        self.log(f"Camera on ({'video ' + Path(str(self.camera_source)).name if cam.is_file else 'webcam'})")
        t0 = time.monotonic()
        smooth: dict[str, float] = {}
        arm_smooth: dict[str, float] = {}
        try:
            while self.camera_on and not self._stop.is_set():
                frame = cam.read()
                if frame is None:
                    time.sleep(0.05)
                    continue
                now = time.monotonic()
                found = tracker.detect(frame, now - t0)
                self._solver.mirror = self.settings["mirror"]
                values = {}
                if found:
                    m = FaceSolver.measure(*found, frame.shape[1], frame.shape[0])
                    if now < self.calibrating_until or self._solver.neutral is None:
                        self._solver.add_calibration(m)
                    values = self._solver.solve(m)
                    a = 1.0 - 0.9 * float(self.settings["face"]["smoothing"])
                    for k, v in values.items():
                        smooth[k] = v if k not in smooth else smooth[k] + a * (v - smooth[k])
                    with self._lock:
                        self.face_raw = dict(smooth)
                        self.face_found = True
                        self.face_time = now
                else:
                    with self._lock:
                        self.face_found = False
                pose_lms = None
                if self.body_source is None:  # no second camera: arms from this one
                    body, pose_lms = self._track_arms(body, frame, now - t0, arm_smooth)
                shown = cv2.flip(frame, 1) if self.settings["mirror"] else frame
                if found:
                    lms = found[0]
                    if self.settings["mirror"]:
                        lms = [type("L", (), {"x": 1 - p.x, "y": p.y})() for p in lms]
                    _draw_points(shown, lms)
                if pose_lms:
                    draw_arms(shown, pose_lms, self.settings["mirror"])
                scale = 480 / max(shown.shape[1], 1)
                small = cv2.resize(shown, (480, int(shown.shape[0] * scale)))
                ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok:
                    with self.frame_cond:
                        self.camera_jpeg = buf.tobytes()
                        self.camera_seq += 1
                        self.frame_cond.notify_all()
        finally:
            cam.close()
            tracker.close()
            if body is not None:
                body.close()
            with self._lock:
                self.face_found = False
                if self.body_source is None:
                    self.arms_found = False
                self.camera_jpeg = None
            self.log("Camera off")

    def _track_arms(self, body, frame, t, arm_smooth: dict):
        """Arm tracking on one frame (either camera). Returns ``(tracker, landmarks)``."""
        from ..mocap import ArmSolver, PoseTracker

        if not self.settings["arms"]["enabled"]:
            if self.arms_found:
                with self._lock:
                    self.arms_found = False
            return body, None
        if body is None:
            try:
                body = PoseTracker()
                self.log("Arm tracking on")
            except Exception as exc:  # pragma: no cover - model download, extras
                self.settings["arms"]["enabled"] = False
                self.log(f"Arm tracking: {exc}", "error")
                return None, None
        if self._arm_solver is None:
            self._arm_solver = ArmSolver(mirror=self.settings["mirror"])
        pose_lms = body.detect(frame, t)
        self._arm_solver.mirror = self.settings["mirror"]
        vals = self._arm_solver.solve(
            ArmSolver.measure(pose_lms, frame.shape[1], frame.shape[0]) if pose_lms else [])
        a = 1.0 - 0.9 * float(self.settings["arms"]["smoothing"])
        for k, v in vals.items():
            if k.endswith(".on") or k not in arm_smooth:
                arm_smooth[k] = v
            else:
                arm_smooth[k] += a * (v - arm_smooth[k])
        with self._lock:
            self.arms_raw = dict(arm_smooth)
            self.arms_found = any(v >= 0.5 for k, v in arm_smooth.items() if k.endswith(".on"))
        return body, pose_lms

    # ------------------------------------------------------------ body camera
    def set_body_camera(self, on: bool):
        if on and not self.body_on:
            if self.body_source is None:
                self.body_error = "no body camera"
                return
            self.body_on, self.body_error = True, ""
            threading.Thread(target=self._body_loop, daemon=True, name="body-camera").start()
        elif not on:
            self.body_on = False

    def _body_loop(self):
        try:
            import cv2

            from ..mocap import draw_arms
            cam = CameraInput(self.body_source)
        except Exception as exc:
            self.body_on = False
            self.body_error = (f"{exc}. Install the camera extras: uv sync --extra studio"
                               if isinstance(exc, ImportError) else str(exc))
            self.log(f"Body camera: {self.body_error}", "error")
            return
        self.log(f"Body camera on ({'video ' + Path(str(self.body_source)).name if cam.is_file else 'webcam'})")
        body, t0, arm_smooth = None, time.monotonic(), {}
        try:
            while self.body_on and not self._stop.is_set():
                frame = cam.read()
                if frame is None:
                    time.sleep(0.05)
                    continue
                body, pose_lms = self._track_arms(body, frame, time.monotonic() - t0, arm_smooth)
                shown = cv2.flip(frame, 1) if self.settings["mirror"] else frame
                if pose_lms:
                    draw_arms(shown, pose_lms, self.settings["mirror"])
                scale = 320 / max(shown.shape[1], 1)
                small = cv2.resize(shown, (320, int(shown.shape[0] * scale)))
                ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok:
                    with self.frame_cond:
                        self.body_jpeg = buf.tobytes()
                        self.body_seq += 1
                        self.frame_cond.notify_all()
        finally:
            cam.close()
            if body is not None:
                body.close()
            with self._lock:
                self.arms_found = False
                self.body_jpeg = None
            self.log("Body camera off")

    # ------------------------------------------------------------ audio
    def set_mic(self, on: bool):
        if on and not self.mic_on:
            file = self.camera_source if isinstance(self.camera_source, (str, Path)) else None
            self._audio = AudioInput(self._on_audio, file=file)
            try:
                self._audio.start()
            except Exception as exc:
                self.mic_error = (f"{exc}. Install the microphone extra: uv sync --extra studio"
                                  if isinstance(exc, ImportError) else str(exc))
                self.log(f"Microphone: {self.mic_error}", "error")
                return
            self.mic_on, self.mic_error = True, ""
            self.mic_name = self._audio.name
            self.log(f"Microphone on ({self.mic_name})")
            threading.Thread(target=self._viseme_loop, daemon=True, name="visemes").start()
        elif not on and self.mic_on:
            self.mic_on = False
            self._audio.close()
            self.mic_db = -90.0
            self.live_viseme = "Neutral"
            self.log("Microphone off")

    def _on_audio(self, block: np.ndarray):
        n = len(block)
        self._ring = np.concatenate([self._ring[n:], block])
        self.mic_db = float(20 * np.log10(np.sqrt(np.mean(block ** 2)) + 1e-9))
        if self._audio_rec is not None:
            self._audio_rec.append(block)

    def _viseme_loop(self):
        gate = lambda: float(self.settings["lipsync"]["gate_db"])
        while self.mic_on and not self._stop.is_set():
            time.sleep(0.04)
            x = self._ring.copy()
            last = x[-int(0.06 * SR):]
            if 20 * np.log10(np.sqrt(np.mean(last ** 2)) + 1e-9) < gate():
                v = "Neutral"
            else:
                labels = classify(features(x[-int(0.5 * SR):]), silence_db=gate())
                tail = labels[-6:] or ["Neutral"]
                v = max(set(tail), key=tail.count)
            self.live_viseme = v
            if self.state == "recording":
                self._live_visemes.append((time.monotonic() - self.rec_start, v))

    # ------------------------------------------------------------ controls
    def set_setting(self, path: str, value, *, undoable: bool = True):
        """``set_setting("face.head_turn", 0.5)``. Undoable; a slider drag is one step."""
        node = self.settings
        keys = path.split(".")
        for k in keys[:-1]:
            node = node[k]
        if keys[-1] not in node:
            raise KeyError(path)
        old = node[keys[-1]]
        new = type(old)(value) if not isinstance(old, bool) else bool(value)
        if new == old:
            return
        node[keys[-1]] = new
        self.call(self._apply_settings)
        if undoable:
            self.history.push(f"change {path}",
                              lambda: self.set_setting(path, old, undoable=False),
                              lambda: self.set_setting(path, new, undoable=False), key=path)

    # ------------------------------------------------------------ undo / redo
    def undo(self) -> str | None:
        """Undo the last change to takes, settings or the puppet file."""
        self._check_idle("undo")
        label = self.history.undo()
        self.log(f"Undid: {label}" if label else "Nothing to undo")
        return label

    def redo(self) -> str | None:
        self._check_idle("redo")
        label = self.history.redo()
        self.log(f"Redid: {label}" if label else "Nothing to redo")
        return label

    def _check_idle(self, what):
        if self.state in ("countdown", "recording"):
            raise ValueError(f"stop recording before you {what}")
        if self.state == "playing":
            self.stop()

    def _takes_changed(self):
        self.takes_version += 1

    def trigger(self, swap_set: str, option: int | None):
        """Show option ``option`` of a swap set (``None``: its default)."""
        with self._lock:
            if option is None or self.triggers.get(swap_set) == option:
                self.triggers.pop(swap_set, None)
            else:
                self.triggers[swap_set] = int(option)

    def drag(self, limb: str, x: float | None, y: float | None, phase: str = "move"):
        """Dragger: ``x, y`` are 0..1 across the preview image (y down)."""
        def run(p: Puppet):
            if limb not in p.limbs:
                return
            if phase == "end":
                d = self.drags.get(limb)
                if d and not self.settings["dragger"]["hold"]:
                    start = d[0].copy()
                    end = p.to_rest(p.limb_rest_end(limb))[:2]
                    self.drags[limb] = [start, True, (time.monotonic(), start, end)]
                return
            if phase == "release":
                self.drags.pop(limb, None)
                return
            scene = self._image_to_scene(x, y)
            self.drags[limb] = [p.to_rest(scene)[:2], True, None]
        self.call(run)

    def _image_to_scene(self, x, y):
        w = h = self._frame_units
        return np.array([(x - 0.5) * w, (0.5 - y) * h, 0.0])

    # ------------------------------------------------------------ record / play
    def record(self):
        if self.state != "live":
            return
        n = int(self.settings["countdown"])
        if n > 0:
            self.state = "countdown"
            self.countdown_end = time.monotonic() + n
        else:
            self._begin_recording()

    def set_layer_base(self, stem: str | None):
        """Record the next takes as a layer over this take (``None``: fresh takes).

        The base take plays while you record, without the channels that are
        armed; the result is saved as a new take with both, and the base take
        is left as it was."""
        if stem:
            self.take_files(stem)  # KeyError if missing
        self.layer_base = _safe_stem(stem) if stem else None

    def armed_channels(self, track: MotionTrack) -> list[str]:
        """The channels of ``track`` that the armed behaviours would record."""
        names = [n for g, on in self.settings["arm"].items() if on for n in ARMED_CHANNELS.get(g, ())]
        return track._match(names) if names else []

    def _begin_recording(self):
        self._rows = []
        self._live_visemes = []
        self._audio_rec = [] if self.mic_on else None
        self._layering = None
        if self.layer_base:
            try:
                files = self.take_files(self.layer_base)
            except KeyError:
                self.layer_base = None
                self.log("The take to layer over is gone; recording a fresh take", "error")
            else:
                base = MotionTrack.load(files["motion"])
                under = base.without(*self.armed_channels(base))
                new_lips = self.settings["arm"]["lipsync"] and self.mic_on
                vis = VisemeTrack.load(files["visemes"]) if files.get("visemes") and not new_lips else None
                self._layering = {"base": self.layer_base, "motion": base, "visemes": vis,
                                  "audio": files.get("audio") if not new_lips else None}

                def run(p: Puppet):
                    p.perform(lipsync=vis, motion=under)
                self.call(run)
        self.rec_start = time.monotonic()
        self.state = "recording"
        self.log("Recording" + (f" over {self._take_name(self.layer_base)}" if self._layering else ""))

    def stop(self):
        if self.state == "countdown":
            self.state = "live"
        elif self.state == "recording":
            self.state = "live"
            audio, self._audio_rec = self._audio_rec, None
            rows, self._rows = self._rows, []
            layering, self._layering = self._layering, None
            if layering:
                self.call(lambda p: p.stop())
            threading.Thread(target=self._save_take, args=(rows, audio, list(self._live_visemes), layering),
                             daemon=True).start()
        elif self.state == "playing":
            self.call(lambda p: (p.stop(), None))
            self.playing = None
            self.state = "live"

    def play(self, name: str, loop: bool = False, start: float = 0.0, paused: bool = False):
        """Play a take (from ``start`` seconds), or show it paused at ``start``."""
        name = _safe_stem(name)
        info = self.take_files(name)
        motion = MotionTrack.load(info["motion"])
        vis = VisemeTrack.load(info["visemes"]) if info.get("visemes") else None
        duration = max(motion.duration, vis.duration if vis else 0)
        start = float(min(max(start, 0.0), duration))

        def run(p: Puppet):
            p.reset_pose()
            p.swaps.clear()
            p.perform(lipsync=vis, motion=motion, loop=loop)
            p._performance.start = p.time - start
        self.call(run)
        self.playing = {"name": name, "start": time.monotonic() - start, "duration": duration,
                        "loop": loop, "paused": paused, "position": start}
        self.state = "playing"

    def seek(self, name: str, t: float, paused: bool = True):
        """Show a take at ``t`` seconds (scrubbing). Keeps playing if ``paused`` is False."""
        name = _safe_stem(name)
        if self.state in ("countdown", "recording"):
            raise ValueError("stop recording first")
        if not (self.playing and self.playing["name"] == name):
            return self.play(name, start=t, paused=paused)
        t = float(min(max(t, 0.0), self.playing["duration"]))
        self.playing.update(paused=paused, position=t, start=time.monotonic() - t)

        def run(p: Puppet):
            if p._performance is not None:
                p._performance.start = p.time - t
        self.call(run)

    def pause(self):
        if self.state == "playing" and self.playing and not self.playing.get("paused"):
            pos = time.monotonic() - self.playing["start"]
            if self.playing["loop"] and self.playing["duration"] > 0:
                pos %= self.playing["duration"]
            self.seek(self.playing["name"], pos, paused=True)

    def _sample_loop(self):
        period = 1.0 / RECORD_RATE
        nxt = time.monotonic()
        while not self._stop.is_set():
            nxt += period
            time.sleep(max(0.0, nxt - time.monotonic()))
            if self.state == "countdown" and time.monotonic() >= self.countdown_end:
                self._begin_recording()
            if self.state == "playing" and self.playing and not self.playing["loop"] \
                    and not self.playing.get("paused"):
                if time.monotonic() - self.playing["start"] > self.playing["duration"] + 0.2:
                    self.playing = None
                    self.state = "live"
            if self.state != "recording":
                continue
            t = time.monotonic() - self.rec_start
            row = {"t": t}
            arm = self.settings["arm"]
            with self._lock:
                face = dict(self.face_raw) if self.face_found else {}
                arms = dict(self.arms_raw) if self.settings["arms"]["enabled"] else {}
                drags = {k: (v[0].copy(), v[1]) for k, v in self.drags.items()}
                trig = dict(self.triggers)
            groups = [("face", FACE), ("eyebrows", BROWS), ("gaze", GAZE),
                      ("blink", BLINK), ("mouth", MOUTH)]
            for g, chans in groups:
                if arm[g]:
                    row.update({k: face[k] for k in chans if k in face})
            if arm["arms"] and arms:
                row.update(arms)
            if arm["dragger"]:
                row["drags"] = drags
            if arm["triggers"]:
                row["triggers"] = trig
            self._rows.append(row)

    def _save_take(self, rows, audio, live_visemes, layering=None):
        try:
            name = self._new_take_name()
            stem = _safe_stem(name)
            if not rows:
                self.log("Nothing recorded", "error")
                return
            times = np.array([r["t"] for r in rows])
            chans: dict[str, list] = {}
            names = sorted({k for r in rows for k in r if k not in ("t", "drags", "triggers")})
            last = {}
            for k in names:  # hold the last value through tracking dropouts
                col = []
                for r in rows:
                    v = r.get(k, last.get(k, getattr(Pose(), k, 0.0)))
                    last[k] = v
                    col.append(v)
                chans[k] = col
            limbs = sorted({k for r in rows for k in r.get("drags", {})})
            for limb in limbs:
                xs, ys, on = [], [], []
                prev = None
                for r in rows:
                    d = r.get("drags", {}).get(limb)
                    if d is not None:
                        prev = d[0]
                    p = prev if prev is not None else np.zeros(2)
                    xs.append(float(p[0]))
                    ys.append(float(p[1]))
                    on.append(1.0 if d is not None else 0.0)
                chans[f"limb.{limb}.x"], chans[f"limb.{limb}.y"], chans[f"limb.{limb}.on"] = xs, ys, on
            sets = sorted({k for r in rows for k in r.get("triggers", {})}
                          | ({k for k in self.puppet_info.get("swap_sets", {})}
                             if any("triggers" in r for r in rows) else set()))
            for s_ in sets:
                vals = [r.get("triggers", {}).get(s_) for r in rows]
                if any(v is not None for v in vals):
                    chans[f"swap.{s_}"] = [-1.0 if v is None else float(v) for v in vals]
            meta = {"name": name, "puppet": self.puppet_path.name,
                    "recorded": time.strftime("%Y-%m-%d %H:%M:%S"), "fps": RECORD_RATE,
                    "settings": deepcopy(self.settings),
                    "swap_options": self.puppet_info.get("swap_sets", {}), "source": "manim-puppet studio"}
            track = MotionTrack(times, chans, meta)
            if layering:
                # the base keeps every channel this pass did not record; the base file is untouched
                base = layering["motion"]
                track = MotionTrack.layered(base.without(*track.channels), track)
                meta["layers"] = [{"take": layering["base"], "name": self._take_name(layering["base"]),
                                   "kept": sorted(base.without(*chans).channels)},
                                  {"recorded": sorted(chans)}]
                track.meta = meta
                if layering["audio"] or layering["visemes"]:
                    audio, live_visemes = None, None
                    if layering["audio"]:
                        shutil.copy2(layering["audio"], self.takes_dir / f"{stem}.wav")
                    if layering["visemes"] is not None:
                        layering["visemes"].save(self.takes_dir / f"{stem}.visemes.json")
            track.save(self.takes_dir / f"{stem}.motion.json")
            if audio:
                x = np.concatenate(audio)
                wav = self.takes_dir / f"{stem}.wav"
                write_wav(wav, x)
                if self.settings["arm"]["lipsync"] and self.settings["lipsync"]["enabled"]:
                    self.log(f"{name}: computing lip sync from the recorded audio")
                    vis = lipsync(wav)
                    vis.meta["take"] = name
                    vis.save(self.takes_dir / f"{stem}.visemes.json")
            elif live_visemes and self.settings["arm"]["lipsync"]:
                VisemeTrack(live_visemes, duration=float(times[-1])).save(
                    self.takes_dir / f"{stem}.visemes.json")
            self.last_take = stem
            self._takes_changed()
            done = [f for f in self.take_files(stem).values()]
            moved: list = []
            self.history.push(f"record {name}",
                              lambda: (moved.__setitem__(slice(None), self.history.stash(done)),
                                       self._takes_changed()),
                              lambda: (self.history.unstash(moved), self._takes_changed()))
            self.log(f"Saved {name} ({track.duration:.1f} s)"
                     + (f", layered over {self._take_name(layering['base'])}" if layering else ""))
        except Exception as exc:  # pragma: no cover - reported in the UI
            self.log(f"Could not save the take: {exc}", "error")

    def _new_take_name(self):
        # takes in the undo folder keep their numbers, so undo and redo never collide
        files = list(self.takes_dir.glob("take-*.motion.json"))
        if self.history.folder.is_dir():
            files += list(self.history.folder.rglob("take-*.motion.json"))
        nums = [int(m.group(1)) for f in files
                if (m := re.match(r"take-(\d+)\.motion\.json$", f.name))]
        return f"Take {max(nums, default=0) + 1}"

    def _take_name(self, stem: str) -> str:
        try:
            return json.loads(self.take_files(stem)["motion"].read_text()).get("meta", {}).get("name", stem)
        except (KeyError, OSError, ValueError):
            return stem

    # ------------------------------------------------------------ takes
    def take_files(self, stem: str) -> dict:
        stem = _safe_stem(stem)
        motion = self.takes_dir / f"{stem}.motion.json"
        if not motion.exists():
            raise KeyError(stem)
        out = {"motion": motion}
        for k, suf in (("audio", ".wav"), ("visemes", ".visemes.json")):
            f = self.takes_dir / f"{stem}{suf}"
            if f.exists():
                out[k] = f
        return out

    def takes(self) -> list[dict]:
        out = []
        for f in sorted(self.takes_dir.glob("*.motion.json"), key=lambda f: f.stat().st_mtime):
            stem = f.name[:-len(".motion.json")]
            try:
                d = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            meta = d.get("meta", {})
            chans = list(d.get("channels", {}))
            kinds = []
            if any(c in chans for c in FACE):
                kinds.append("face")
            if any(c in chans for c in BROWS + GAZE + BLINK):
                kinds.append("eyes")
            if any(c.startswith("arm.") for c in chans):
                kinds.append("arms")
            if any(c.startswith("limb.") for c in chans):
                kinds.append("dragger")
            if any(c.startswith("swap.") for c in chans):
                kinds.append("triggers")
            files = self.take_files(stem)
            if "visemes" in files:
                kinds.append("lip sync")
            frames = d.get("frames", [])
            out.append({"id": stem, "name": meta.get("name", stem),
                        "duration": float(frames[-1][0]) if frames else 0.0,
                        "recorded": meta.get("recorded", ""), "kinds": kinds,
                        "audio": "audio" in files,
                        "layered_over": next((l.get("name") for l in meta.get("layers", [])
                                              if isinstance(l, dict) and "take" in l), None)})
        return out

    def delete_take(self, stem: str):
        """Delete a take (undoable: its files move to the session's undo folder)."""
        if self.playing and self.playing["name"] == _safe_stem(stem):
            self.stop()
        files = list(self.take_files(stem).values())
        name = self._take_name(stem)
        moved = self.history.stash(files)
        if self.layer_base == _safe_stem(stem):
            self.layer_base = None
        self._takes_changed()

        def redo():
            moved[:] = self.history.stash([orig for orig, _ in moved])
            self._takes_changed()

        self.history.push(f"delete {name}", lambda: (self.history.unstash(moved), self._takes_changed()),
                          redo)
        self.log(f"Deleted {name} (Ctrl+Z to undo)")

    def rename_take(self, stem: str, name: str, *, undoable: bool = True):
        f = self.take_files(stem)["motion"]
        d = json.loads(f.read_text())
        old = d.get("meta", {}).get("name", stem)
        new = name.strip()[:80] or stem
        if new == old:
            return
        d.setdefault("meta", {})["name"] = new
        f.write_text(json.dumps(d))
        self._takes_changed()
        if undoable:
            self.history.push(f"rename {old} to {new}",
                              lambda: self.rename_take(stem, old, undoable=False),
                              lambda: self.rename_take(stem, new, undoable=False))

    def take_code(self, stem: str) -> str:
        files = self.take_files(stem)
        meta = json.loads(files["motion"].read_text()).get("meta", {})
        info = next(t for t in self.takes() if t["id"] == stem)
        var = re.sub(r"\W", "_", self.puppet_path.name.split(".")[0].lower()) or "puppet"
        in_bundle = self.bundle_dir is not None and files["motion"].parent == self.bundle_dir / bundle.TAKES
        base = self.puppet_path.parent
        inside = all(Path(f).is_relative_to(base) for f in files.values())
        rel = lambda p: Path(p).relative_to(base).as_posix() if inside else Path(p).as_posix()
        lines = [
            "from manim import *",
            "from manim_puppet import *",
            "",
            "",
            f"class {re.sub(r'[^A-Za-z0-9]', '', info['name'].title()) or 'Take'}(Scene):",
            "    def construct(self):",
            f'        {var} = Puppet("{rel(self.puppet_path)}")',
        ]
        rec = meta.get("settings")
        if rec:
            # what the studio showed while recording (Save settings to puppet makes these the default)
            st = {k: round(float(v), 3) for k, v in self._strength_table(rec).items()}
            lim = {k: round(float(v), 3) for k, v in rec.get("limits", {}).items()}
            lines.append(f"        {var}.set_strength({', '.join(f'{k}={v:g}' for k, v in st.items())})")
            if lim:
                lines.append(f"        {var}.set_limits({', '.join(f'{k}={v:g}' for k, v in lim.items())})")
        lines.append(f"        self.add({var})")
        if in_bundle:
            takes = f'{var}.bundle / "{bundle.TAKES}"'
            if "audio" in files:
                lines.append(f'        self.add_sound(str({takes} / "{files["audio"].name}"))')
            args = [f'motion={var}.take("{stem}")']
            if "visemes" in files:
                args.append(f'lipsync=VisemeTrack.load({takes} / "{files["visemes"].name}")')
        else:
            if "audio" in files:
                lines.append(f'        self.add_sound("{rel(files["audio"])}")')
            args = [f'motion=MotionTrack.load("{rel(files["motion"])}")']
            if "visemes" in files:
                args.append(f'lipsync=VisemeTrack.load("{rel(files["visemes"])}")')
        lines.append(f"        {var}.perform({', '.join(args)})")
        lines.append(f"        self.wait({info['duration']:.2f})")
        if inside:
            lines.insert(0, f"# Paths are relative to {base.name}/: render from that folder.")
        return "\n".join(lines) + "\n"

    # ------------------------------------------------------------ editing takes
    def load_take(self, stem: str) -> editing.Take:
        files = self.take_files(stem)
        audio, sr = editing.read_wav(files["audio"]) if "audio" in files else (None, SR)
        vis = VisemeTrack.load(files["visemes"]) if "visemes" in files else None
        return editing.Take(MotionTrack.load(files["motion"]), vis, audio, sr)

    def _write_take(self, stem: str, take: editing.Take):
        stem = _safe_stem(stem)
        take.motion.save(self.takes_dir / f"{stem}.motion.json")
        vis_path, wav = self.takes_dir / f"{stem}.visemes.json", self.takes_dir / f"{stem}.wav"
        if take.visemes is not None:
            take.visemes.save(vis_path)
        else:
            vis_path.unlink(missing_ok=True)
        if take.audio is not None:
            write_wav(wav, take.audio, take.sr)
        else:
            wav.unlink(missing_ok=True)

    def _take_paths(self, stem: str) -> list[Path]:
        stem = _safe_stem(stem)
        return [self.takes_dir / f"{stem}{suf}" for suf in (".motion.json", ".visemes.json", ".wav")]

    def edit_take(self, stem: str, ops: list[dict], save_as: str | None = None) -> str:
        """Apply edits (see :mod:`~manim_puppet.studio.editing`) to a take.

        Changes the take in place (undoable), or with ``save_as`` writes a new
        take with that name and leaves this one alone. Returns the edited
        take's id."""
        if self.state in ("countdown", "recording"):
            raise ValueError("stop recording before you edit a take")
        stem = _safe_stem(stem)
        if not ops:
            return stem
        take = editing.apply_all(self.load_take(stem), list(ops))
        name = self._take_name(stem)
        if save_as is not None:
            new = self._new_take_name()
            target = _safe_stem(new)
            take.motion.meta = {**take.motion.meta, "name": (save_as.strip() or f"{name} (edited)")[:80],
                                "edited_from": name}
            self._write_take(target, take)
            made = [p for p in self._take_paths(target) if p.exists()]
            moved: list = []
            self.history.push(f"save {take.motion.meta['name']}",
                              lambda: (moved.__setitem__(slice(None), self.history.stash(made)),
                                       self._takes_changed()),
                              lambda: (self.history.unstash(moved), self._takes_changed()))
        else:
            target = stem
            paths = self._take_paths(stem)
            before = {p: self.history.snapshot(p) for p in paths}
            self._write_take(stem, take)
            after = {p: self.history.snapshot(p) for p in paths}
            kinds = ", ".join(sorted({op["op"] for op in ops}))

            def put(state):
                for p, data in state.items():
                    restore_bytes(p, data)
                self._takes_changed()
                self._reload_if_shown(stem)
            self.history.push(f"{kinds} {name}", lambda: put(before), lambda: put(after))
        self._takes_changed()
        self._reload_if_shown(target)
        return target

    def _reload_if_shown(self, stem: str):
        pl = self.playing
        if self.state == "playing" and pl and pl["name"] == stem:
            try:
                self.play(stem, loop=pl["loop"], start=min(pl.get("position", 0.0), 1e9),
                          paused=pl.get("paused", False))
            except KeyError:
                self.stop()

    def take_data(self, stem: str) -> dict:
        """Everything the take editor draws: channels, rest values, lip sync, a waveform."""
        take = self.load_take(stem)
        m = take.motion
        wave_peaks = []
        if take.audio is not None and len(take.audio):
            n = max(1, int(take.sr / 50))                       # 50 peaks a second
            x = np.abs(take.audio[: len(take.audio) // n * n]).reshape(-1, n).max(axis=1)
            wave_peaks = [round(float(v), 3) for v in x]
        return {"id": _safe_stem(stem), "name": self._take_name(stem), "duration": take.duration,
                "times": [round(float(t), 4) for t in m.times],
                "channels": {k: [round(float(v), 4) for v in vals] for k, vals in sorted(m.channels.items())},
                "rest": {k: editing.rest_value(k) for k in m.channels},
                "visemes": [[round(t, 3), v] for t, v in take.visemes.keys] if take.visemes else [],
                "waveform": wave_peaks, "waveform_rate": 50}

    def check_rig(self) -> dict:
        """``manim-puppet check`` on the puppet as saved: what is missing,
        misnamed or misplaced (see :mod:`manim_puppet.check`)."""
        from ..check import check

        return check(self.puppet_path).to_dict()

    def save_settings_to_puppet(self) -> Path:
        """Write strengths, limits, turner and breathing to the puppet's ``.toml``."""
        if self.settings_path.suffix.lower() != ".toml":
            raise ValueError("the puppet is an .svg: make it a .pupp bundle to save settings")
        s = self.settings
        before = self.history.snapshot(self.settings_path)
        update_toml_tables(self.settings_path, {
            "strength": self._strength_table(),
            "limits": {k: float(v) for k, v in s["limits"].items()},
            "ranges": {**self._ranges_extra(), "parallax": float(s["turner"]["parallax"]),
                       "view_threshold": float(s["turner"]["view_threshold"]),
                       "breathe": float(s["breathe"]["depth"])},
            "breathe": {**self._breathe_extra(), "enabled": bool(s["breathe"]["enabled"]),
                        "rate": float(s["breathe"]["rate"])},
            "body": {k: round(float(v), 4) for k, v in s["body"].items()},
        })
        after = self.history.snapshot(self.settings_path)
        path = self.settings_path
        self.history.push(f"save settings to {path.name}", lambda: restore_bytes(path, before),
                          lambda: restore_bytes(path, after))
        self.log(f"Saved settings to {path.name}")
        return path

    def _ranges_extra(self):
        return {k: v for k, v in self._config.get("ranges", {}).items()
                if k not in ("parallax", "view_threshold", "breathe")}

    def _breathe_extra(self):
        return {k: v for k, v in self._config.get("breathe", {}).items() if k not in ("enabled", "rate")}

    def _strength_table(self, settings: dict | None = None) -> dict:
        settings = settings or self.settings
        f, g = settings["face"], settings["gaze"]
        on = 1.0 if f["enabled"] else 0.0
        go = 1.0 if g["enabled"] else 0.0
        return {"head_x": f["head_position"] * on, "head_y": f["head_position"] * on,
                "head_tilt": f["head_tilt"] * on, "head_turn": f["head_turn"] * on,
                "head_nod": f["head_nod"] * on, "head_scale": f["head_scale"] * on,
                "brow_left": f["eyebrows"] * on, "brow_right": f["eyebrows"] * on,
                "brow_angle_left": f["eyebrows"] * on, "brow_angle_right": f["eyebrows"] * on,
                "gaze_x": g["strength"] * go, "gaze_y": g["strength"] * go,
                "arms": float(settings.get("arms", {}).get("strength", 1.0))}

    # ------------------------------------------------------------ render thread
    def _apply_settings(self, p: Puppet):
        s = self.settings
        p.strength.update(self._strength_table())
        p.limits.update({k: float(v) for k, v in s["limits"].items()})
        p.ranges["parallax"] = float(s["turner"]["parallax"])
        p.ranges["view_threshold"] = float(s["turner"]["view_threshold"])
        p.breathing(bool(s["breathe"]["enabled"]), rate=float(s["breathe"]["rate"]),
                    depth=float(s["breathe"]["depth"]))
        p.auto_blink(bool(s["blink"]["auto"]))
        p.body.update({k: float(v) for k, v in s["body"].items()})

    def _load_settings_from(self, p: Puppet):
        s = self.settings
        st = p.strength
        s["face"]["head_position"] = float(st.get("head_x", 1.0))
        s["face"]["head_tilt"] = float(st.get("head_tilt", 1.0))
        s["face"]["head_turn"] = float(st.get("head_turn", 1.0))
        s["face"]["head_nod"] = float(st.get("head_nod", 1.0))
        s["face"]["head_scale"] = float(st.get("head_scale", 1.0))
        s["face"]["eyebrows"] = float(st.get("brow_left", 1.0))
        s["gaze"]["strength"] = float(st.get("gaze_x", 1.0))
        s["arms"]["strength"] = float(st.get("arms", 1.0))
        for k in s["limits"]:
            if p.limits.get(k) is not None:
                s["limits"][k] = float(p.limits[k])
        s["turner"]["parallax"] = float(p.ranges["parallax"])
        s["turner"]["view_threshold"] = float(p.ranges["view_threshold"])
        s["breathe"]["enabled"] = bool(p._breathing or "breathe" not in self._config)
        s["breathe"]["rate"] = float(p.breath_rate)
        s["breathe"]["depth"] = float(p.ranges["breathe"])
        s["body"].update({k: float(v) for k, v in p.body.items()})

    def _render_loop(self):
        self.puppet_error = ""
        try:
            from manim import ManimColor

            p = self._build_puppet()
            self._frame_units = 8.0
            cam = _fast_camera_class()(pixel_width=self.size, pixel_height=self.size, frame_width=8.0,
                         frame_height=8.0, background_color=ManimColor("#3a3d42"))
            self._load_settings_from(p)
            self._adopt_puppet(p)
        except Exception as exc:
            self.puppet_error = f"could not load the puppet: {exc}"
            self._ready.set()
            return
        self._ready.set()
        last = time.monotonic()
        frame_t = 1.0 / PREVIEW_FPS
        while not self._stop.is_set():
            t0 = time.monotonic()
            if self._new_puppet is not None:      # the rig changed: swap in the reloaded puppet
                p, self._new_puppet = self._new_puppet, None
                self._adopt_puppet(p)
            while True:
                try:
                    self._cmds.get_nowait()(p)
                except queue.Empty:
                    break
                except Exception as exc:
                    self.log(str(exc), "error")
            now = time.monotonic()
            dt, last = now - last, now
            pl = self.playing
            if self.state == "playing" and pl and pl.get("paused") and p._performance is not None:
                p._performance.start = p.time + dt - pl["position"]   # hold the frame
            try:
                self._pose_live(p, now)
                p._tick(dt)
                self._publish(p, cam)
            except Exception as exc:  # keep the studio alive
                self.log(f"render: {exc}", "error")
                time.sleep(0.2)
            self.render_ms = (time.monotonic() - t0) * 1000
            time.sleep(max(0.0, frame_t - (time.monotonic() - t0)))

    def _build_puppet(self) -> Puppet:
        p = Puppet(self.puppet_path)
        p.scale_to_fit_height(7.2).move_to([0, 0, 0])
        p.clear_updaters()
        return p

    def _adopt_puppet(self, p: Puppet):
        """Start using ``p`` (on the render thread)."""
        self._config = p.config
        self._apply_settings(p)
        self.puppet_info = {
            "name": self.puppet_path.name.split(".")[0],
            "limbs": list(p.limbs),
            "swap_sets": {n: p.swap_options(n) for n in
                          sorted(p.swap_sets, key=lambda n: p.nodes[p.swap_sets[n]].name)},
            "swap_names": {n: p.nodes[k].name for n, k in p.swap_sets.items()},
            "visemes": list(p.visemes), "views": [p.nodes[k].name for _, k in p.views.values()],
            "breathing": bool(p._breath),
        }
        self.drags = {}
        self.rig = self._rig_info(p)
        self.rig_version += 1

    # ------------------------------------------------------------ rigging editor
    def _to_img(self, p: Puppet, rest) -> list[float]:
        q = p.to_scene(np.array([rest[0], rest[1], 0.0]))
        return [round(float(q[0]) / self._frame_units + 0.5, 5), round(0.5 - float(q[1]) / self._frame_units, 5)]

    def _img_to_fraction(self, x: float, y: float) -> list[float]:
        """Preview image position (0..1, y down) -> [rig.handles] position."""
        P, lo, hi = self._rig_frame
        scene = np.array([(x - 0.5) * self._frame_units, (0.5 - y) * self._frame_units, 1.0])
        rest = np.linalg.inv(P) @ scene
        return [round(float((rest[0] - lo[0]) / (hi[0] - lo[0])), 5),
                round(float((hi[1] - rest[1]) / (hi[1] - lo[1])), 5)]

    def _rig_info(self, p: Puppet) -> dict:
        """What the rigging editor draws, in preview-image coordinates."""
        self._rig_frame = (p.placement(), p.art_box[0], p.art_box[1])
        rig_cfg = self._config.get("rig", {}).get("handles", {})
        handles = {}
        for key in sorted(p._handle_keys, key=lambda k: p.nodes[k].name or k):
            node = p.nodes[key]
            pos = p.handle_position(key)
            if pos is None:
                continue
            handles[node.name or key] = {
                "at": self._to_img(p, pos), "layer": p.nodes[node.parent].name if node.parent else None,
                "added": key.startswith("__rig:"), "moved": node.name in rig_cfg and not key.startswith("__rig:")}
        custom = set(self._config.get("limbs", {}))
        dangle_cfg = self._config.get("dangle", {})
        limbs = {}
        standard = self._standard_limbs(p)
        for name, lb in p.limbs.items():
            inline = any(k in dangle_cfg.get(name, {}) for k in ("segments", "joints"))
            limbs[name] = {
                "joints": [self._to_img(p, j) for j in lb.rest_joints],
                "custom": name in custom,          # set up in [limbs]: the editor can remove it
                "inline": inline,                  # a chain set up in its [dangle] table
                "standard": name in standard and name not in custom,
                "mesh": p.nodes[lb.mesh].name if lb.mesh else None,
                "segments": [p.nodes[k].name for k in lb.segments],
                "dangle": p.dangles[name].settings.to_dict() if name in p.dangles else None,
                "spec": self._config.get("limbs", {}).get(name) or (
                    {k: v for k, v in dangle_cfg.get(name, {}).items()
                     if k in ("segments", "joints", "effector", "attach")} or None),
            }
        layers = []

        def walk(key, depth):
            node = p.nodes[key]
            if key in p._handle_keys or (not node.name and node.tag not in ("g", "svg")):
                return   # handles are drawn as dots; unnamed shapes aren't layers anyone picks
            if key != p.tree.root_key and node.name:
                b = p._rest_bounds(key)
                box = None
                if b is not None:
                    a, c = self._to_img(p, b[0]), self._to_img(p, b[1])
                    box = [min(a[0], c[0]), min(a[1], c[1]), max(a[0], c[0]), max(a[1], c[1])]
                layers.append({"name": node.name or key, "depth": depth, "box": box,
                               "group": node.tag == "g"})
            for c in node.children:
                walk(c, depth + (0 if key == p.tree.root_key else 1))
        walk(p.tree.root_key, 0)
        from ..dangle import DangleSettings
        return {"handles": handles, "limbs": limbs, "layers": layers,
                "dangle_defaults": DangleSettings().to_dict()}

    @staticmethod
    def _standard_limbs(p: Puppet) -> set[str]:
        from ..naming import LIMB_TEMPLATES
        return {t.format(side=s) for t in LIMB_TEMPLATES for s in ("left", "right")}

    def set_rig_mode(self, on: bool):
        if on and self.state in ("countdown", "recording"):
            raise ValueError("stop recording first")
        if on and self.state == "playing":
            self.stop()
        self.rig_mode = bool(on)

    def _rig_change(self, label: str, change, key: str | None = None):
        """Change puppet.toml with ``change(path)``, check the puppet still loads,
        then reload it live. Undoable; a change that breaks the puppet is refused."""
        if self.settings_path.suffix.lower() != ".toml":
            raise ValueError("the rig is saved in puppet.toml: make the puppet a .pupp bundle first")
        path = self.settings_path
        before = self.history.snapshot(path)
        change(path)
        try:
            p = self._build_puppet()
        except Exception as exc:
            restore_bytes(path, before)
            raise ValueError(f"that would break the rig ({exc}); nothing was changed") from None
        after = self.history.snapshot(path)

        def put(data):
            restore_bytes(path, data)
            self._new_puppet = self._build_puppet()
        self._new_puppet = p
        self.history.push(label, lambda: put(before), lambda: put(after), key=key)
        self.log(f"Rig: {label}")

    def _rig_table(self, name: str) -> dict:
        import tomllib
        cfg = tomllib.loads(self.settings_path.read_text()) if self.settings_path.exists() else {}
        node = cfg
        for part in name.split("."):
            node = node.get(part, {})
        return dict(node)

    def rig_move_handle(self, name: str, x: float, y: float):
        """Move a handle to a point on the preview (0..1 across, y down)."""
        if name not in self.rig.get("handles", {}):
            raise KeyError(f"no handle {name!r}")
        at = self._img_to_fraction(x, y)

        def change(path):
            table = self._rig_table("rig.handles")
            spec = table.get(name)
            table[name] = {**spec, "at": at} if isinstance(spec, dict) else at
            update_toml_tables(path, {"rig.handles": table})
        self._rig_change(f"move {name}", change)

    def rig_add_handle(self, name: str, layer: str, x: float, y: float):
        name = name.strip()
        if not name:
            raise ValueError("give the handle a name")
        if name in self.rig.get("handles", {}):
            raise ValueError(f"there is already a handle called {name!r}")
        at = self._img_to_fraction(x, y)

        def change(path):
            table = self._rig_table("rig.handles")
            table[name] = {"at": at, "layer": layer}
            update_toml_tables(path, {"rig.handles": table})
        self._rig_change(f"add handle {name}", change)

    def rig_reset_handle(self, name: str):
        """Undo a move, or remove a handle the rigging editor added."""
        def change(path):
            table = self._rig_table("rig.handles")
            if name not in table:
                raise ValueError(f"{name!r} was not moved or added in the rigging editor")
            del table[name]
            if table:
                update_toml_tables(path, {"rig.handles": table})
            else:
                remove_toml_table(path, "rig.handles")
        self._rig_change(f"reset {name}", change)

    def rig_set_limb(self, name: str, joints: list[str], segments: list[str] | None = None,
                     bend: float = 1.0):
        """Create or replace a limb: ``joints`` are handle names root first, the
        last is the end (hand, tip). No segments: it bends the layer as a mesh."""
        name = _safe_stem(name).replace("-", "_")
        if len(joints) < 2:
            raise ValueError("a limb needs at least two handles: pick them root first")
        segments = list(segments or [])
        if segments and len(segments) != len(joints) - 1:
            raise ValueError(f"{len(joints)} handles need {len(joints) - 1} segment layers (or none)")
        spec = {"segments": segments, "joints": list(joints[:-1]), "effector": joints[-1]}
        if bend != 1.0:
            spec["bend"] = float(bend)

        def change(path):
            update_toml_tables(path, {f"limbs.{name}": spec})
        self._rig_change(f"limb {name}", change)

    def rig_remove_limb(self, name: str):
        def change(path):
            if name not in self._rig_table("limbs"):
                raise ValueError(f"{name!r} is not a limb set up in puppet.toml")
            remove_toml_table(path, f"limbs.{name}")
            remove_toml_table(path, f"dangle.{name}")
        self._rig_change(f"remove limb {name}", change)

    def rig_set_dangle(self, limb: str, settings: dict | None):
        """Make a limb dangle with these settings, or stop it dangling (``None``)."""
        from ..dangle import DangleSettings
        if limb not in self.rig.get("limbs", {}):
            raise KeyError(f"no limb {limb!r}")
        if settings is not None:
            bad = set(settings) - set(DangleSettings.keys())
            if bad:
                raise ValueError(f"unknown dangle settings {sorted(bad)}")

        def change(path):
            if settings is None:
                remove_toml_table(path, f"dangle.{limb}")
            else:
                keep = {k: v for k, v in self._rig_table(f"dangle.{limb}").items()
                        if k in ("segments", "joints", "effector", "attach")}
                update_toml_tables(path, {f"dangle.{limb}": {**keep, **settings}})
        self._rig_change(f"dangle {limb}" if settings is not None else f"stop {limb} dangling", change,
                         key=f"dangle:{limb}" if settings is not None else None)

    def _pose_live(self, p: Puppet, now: float):
        if self.rig_mode:   # rigging: hold the rest pose (dangles still hang)
            p.pose = Pose()
            p.limb_targets = {}
            p.track_arms(None)
            p.swaps.clear()
            return
        if self.state == "playing":
            return
        s = self.settings
        with self._lock:
            face = dict(self.face_raw) if self.face_found else {}
            drags = dict(self.drags)
            trig = dict(self.triggers)
        # recording over a take: show only what this pass records, the take plays the rest
        armed = s["arm"] if self._layering else None
        use = lambda g: armed is None or armed[g]
        pose = Pose()
        vals = {}
        if face:
            if s["face"]["enabled"]:
                vals.update({k: face[k] for k in FACE if k in face and use("face")})
                vals.update({k: face[k] for k in BROWS if k in face and use("eyebrows")})
            if s["gaze"]["enabled"] and use("gaze"):
                vals.update({k: face[k] for k in GAZE if k in face})
            if s["blink"]["camera"] and use("blink"):
                vals.update({k: face[k] for k in BLINK if k in face})
            if use("mouth"):
                vals.update({k: face[k] for k in MOUTH if k in face})
        pose.update(p.strengthen(vals))
        talking = (self.mic_on and s["lipsync"]["enabled"] and self.live_viseme != "Neutral"
                   and use("lipsync"))
        pose.viseme = self.live_viseme if talking else (
            None if face else ("Neutral" if self.mic_on else None))
        p.pose = pose
        # dragger: pin dragged limbs, ease released ones back to rest
        targets = {}
        for limb, (pt, active, ret) in drags.items():
            if ret is not None:
                t0, a, b = ret
                u = min(1.0, (now - t0) / 0.35)
                if u >= 1.0:
                    with self._lock:
                        self.drags.pop(limb, None)
                    continue
                u = u * u * (3 - 2 * u)
                pt = a + (b - a) * u
                with self._lock:
                    if limb in self.drags:
                        self.drags[limb][0] = pt
            targets[limb] = p.to_scene(pt)
        p.limb_targets = targets
        with self._lock:
            arms = dict(self.arms_raw) if self.arms_found and s["arms"]["enabled"] and use("arms") else None
        p.track_arms(arms)
        for n, key in p.swap_sets.items():
            i = trig.get(n)
            opts = [c for c in p.nodes[key].children if c not in p._handle_keys]
            if i is None or not 0 <= i < len(opts):
                p.swaps.pop(key, None)
            else:
                p.swaps[key] = opts[i]

    def _publish(self, p: Puppet, cam):
        from PIL import Image

        cam.reset()
        cam.capture_mobject(p)
        img = Image.fromarray(cam.pixel_array[:, :, :3])
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=82)
        to_img = lambda q: [float(q[0]) / self._frame_units + 0.5, 0.5 - float(q[1]) / self._frame_units]
        handles = {limb: {"end": to_img(e), "rest": to_img(r)}
                   for limb, (e, r) in p.limb_ends_fast().items()}
        with self.frame_cond:
            self.puppet_jpeg = buf.getvalue()
            self.puppet_seq += 1
            self.handles = handles
            self.frame_cond.notify_all()

    # ------------------------------------------------------------ status
    def status(self) -> dict:
        now = time.monotonic()
        rec_t = now - self.rec_start if self.state == "recording" else 0.0
        play = None
        if self.state == "playing" and self.playing:
            if self.playing.get("paused"):
                pos = self.playing["position"]
            else:
                pos = now - self.playing["start"]
                if self.playing["loop"] and self.playing["duration"] > 0:
                    pos %= self.playing["duration"]
            play = {**self.playing, "position": pos}
        with self._lock:
            face = {k: round(v, 3) for k, v in self.face_raw.items()} if self.face_found else {}
        return {
            "state": self.state,
            "countdown": max(0.0, self.countdown_end - now) if self.state == "countdown" else 0,
            "recording_time": rec_t,
            "playing": play,
            "body_camera": {"present": self.body_source is not None, "on": self.body_on,
                            "error": self.body_error},
            "history": self.history.labels(),
            "layer_base": self.layer_base,
            "layering": ({"base": self._layering["base"], "audio": bool(self._layering["audio"])}
                         if self._layering else None),
            "takes_version": self.takes_version,
            "rig_mode": self.rig_mode,
            "rig_version": self.rig_version,
            "camera": {"on": self.camera_on, "error": self.camera_error,
                       "face": self.face_found, "arms": self.arms_found,
                       "calibrating": now < self.calibrating_until,
                       "values": face},
            "mic": {"on": self.mic_on, "error": self.mic_error, "name": self.mic_name,
                    "db": round(self.mic_db, 1), "viseme": self.live_viseme},
            "settings": self.settings,
            "triggers": dict(self.triggers),
            "drags": [k for k, v in self.drags.items() if v[2] is None],
            "handles": self.handles,
            "puppet": self.puppet_info,
            "trigger_keys": TRIGGER_KEYS,
            "render_ms": round(self.render_ms, 1),
            "messages": list(self.messages)[-8:],
            "last_take": self.last_take,
        }


def _draw_points(frame, landmarks):
    """Character Animator-style tracking dots on the camera image."""
    import cv2

    h, w = frame.shape[:2]
    for i in range(0, len(landmarks), 6):
        lm = landmarks[i]
        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 1, (80, 200, 255), -1, cv2.LINE_AA)
    for i in (1, 33, 263, 61, 291, 105, 334, 468, 473):
        if i < len(landmarks):
            lm = landmarks[i]
            cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (0, 90, 255), -1, cv2.LINE_AA)
