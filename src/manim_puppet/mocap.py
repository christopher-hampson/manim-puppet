"""Face and arm motion capture: webcam or video -> :class:`MotionTrack`.

Needs the ``mocap`` extra (``uv add 'manim-puppet[mocap]'``), which brings in
MediaPipe and OpenCV. Tracking is done by MediaPipe's open-source models
(Face Landmarker, and Pose Landmarker for arms), downloaded once to
``~/.cache/manim-puppet``.

Recorded face channels (all :class:`~manim_puppet.Pose` fields):
head_x, head_y, head_tilt, head_turn, head_nod, head_scale,
brow_left, brow_right, brow_angle_left, brow_angle_right, gaze_x, gaze_y, blink_left, blink_right,
mouth_open, smile.

Arm channels (with ``arms=True``), for the arm on each side of the screen,
``arm.screen_left.*`` and ``arm.screen_right.*``:

* ``x``, ``y``: the wrist, relative to the shoulder, in arm lengths (x to
  screen right, y up), so a take fits any puppet's arms;
* ``ex``, ``ey``: the elbow, the same way (it picks which way the elbow bends);
* ``on``: 1 while the arm is visible, 0 when it is out of frame (the puppet's
  arm then hangs at rest).

Interactive keys in the preview window:
``R`` start/stop recording, ``C`` recalibrate the neutral face,
``Q`` / ``Esc`` finish and save.
"""

from __future__ import annotations

import math
import time
import urllib.request
from pathlib import Path

import numpy as np

from .tracks import MotionTrack, Pose

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_full/float16/1/pose_landmarker_full.task")
CACHE = Path.home() / ".cache" / "manim-puppet"

# landmark indices (MediaPipe face mesh)
NOSE, R_EYE_OUT, L_EYE_OUT, FACE_R, FACE_L, FOREHEAD, CHIN = 1, 33, 263, 234, 454, 10, 152

CHANNELS = ("head_x", "head_y", "head_tilt", "head_turn", "head_nod", "head_scale",
            "brow_left", "brow_right", "brow_angle_left", "brow_angle_right", "gaze_x", "gaze_y", "blink_left", "blink_right",
            "mouth_open", "smile")


ARM_SIDES = ("screen_left", "screen_right")
ARM_CHANNELS = tuple(f"arm.{side}.{k}" for side in ARM_SIDES for k in ("x", "y", "ex", "ey", "on"))

# MediaPipe pose landmarks: (shoulder, elbow, wrist) of the subject's left and right arm
_POSE_ARMS = ((11, 13, 15), (12, 14, 16))


def _download(url: str, name: str, what: str) -> Path:
    path = CACHE / name
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MediaPipe {what} model to {path} ...")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    return path


def model_path() -> Path:
    return _download(MODEL_URL, "face_landmarker.task", "face")


def pose_model_path() -> Path:
    return _download(POSE_MODEL_URL, "pose_landmarker_full.task", "pose")


class FaceSolver:
    """Turns MediaPipe face landmarks + blendshapes into puppet controls.

    Measurements are relative to a *neutral* face captured during
    calibration, so the puppet's rest pose matches your resting face.

    ``mirror=True`` (default) behaves like a mirror, as Character Animator
    does: move your head to your left and the puppet moves to screen-left.
    ``gains`` scales each output channel.
    """

    DEFAULT_GAINS = {"head_x": 1.0, "head_y": 1.0, "head_tilt": 1.0, "head_turn": 2.2,
                     "head_nod": 6.0, "brow_left": 2.5, "brow_right": 2.5, "brow_angle": 2.5,
                     "gaze_x": 2.0, "gaze_y": 2.5, "mouth_open": 1.6, "smile": 1.5}

    def __init__(self, mirror: bool = True, gains: dict | None = None):
        self.mirror = mirror
        self.gains = {**self.DEFAULT_GAINS, **(gains or {})}
        self.neutral: dict | None = None
        self._calib: list[dict] = []

    # raw geometric + blendshape measurements, in image space
    @staticmethod
    def measure(landmarks, blendshapes, width: int, height: int) -> dict:
        P = np.array([[lm.x * width, lm.y * height] for lm in landmarks])
        bs = {c.category_name: c.score for c in blendshapes} if blendshapes else {}
        g = lambda k: bs.get(k, 0.0)
        eye = P[L_EYE_OUT] - P[R_EYE_OUT]  # subject-left minus subject-right
        face_h = np.linalg.norm(P[CHIN] - P[FOREHEAD])
        mid_x = (P[FACE_R][0] + P[FACE_L][0]) / 2
        half_w = max(abs(P[FACE_L][0] - P[FACE_R][0]) / 2, 1e-6)
        eye_mid = (P[L_EYE_OUT] + P[R_EYE_OUT]) / 2
        return {
            "nose_x": P[NOSE][0], "nose_y": P[NOSE][1], "face_h": face_h,
            "roll": math.degrees(-math.atan2(eye[1], eye[0])),
            "yaw": (P[NOSE][0] - mid_x) / half_w,
            "pitch": -(P[NOSE][1] - eye_mid[1]) / face_h,
            "brow_l": 0.5 * g("browInnerUp") + g("browOuterUpLeft") - g("browDownLeft"),
            "brow_r": 0.5 * g("browInnerUp") + g("browOuterUpRight") - g("browDownRight"),
            # brow tilt: inner ends up (worried) vs pulled down and together (cross)
            "tilt_l": g("browInnerUp") - g("browDownLeft") - 0.4 * g("browOuterUpLeft"),
            "tilt_r": g("browInnerUp") - g("browDownRight") - 0.4 * g("browOuterUpRight"),
            "blink_l": g("eyeBlinkLeft"), "blink_r": g("eyeBlinkRight"),
            "gaze_x": ((g("eyeLookOutLeft") - g("eyeLookInLeft"))
                       + (g("eyeLookInRight") - g("eyeLookOutRight"))) / 2,
            "gaze_y": (g("eyeLookUpLeft") + g("eyeLookUpRight")
                       - g("eyeLookDownLeft") - g("eyeLookDownRight")) / 2,
            "jaw": g("jawOpen"), "smile": (g("mouthSmileLeft") + g("mouthSmileRight")) / 2,
        }

    def add_calibration(self, m: dict):
        self._calib.append(m)
        self.neutral = {k: float(np.median([c[k] for c in self._calib])) for k in m}

    def reset_calibration(self):
        self._calib.clear()
        self.neutral = None

    def solve(self, m: dict) -> dict:
        n = self.neutral or m
        G = self.gains
        s = -1.0 if self.mirror else 1.0
        clip = lambda v, lo=-1.0, hi=1.0: float(np.clip(v, lo, hi))
        fh = n["face_h"] or 1.0
        blink = lambda v, v0: clip((v - v0) / max(0.75 - v0, 0.1), 0, 1)
        out = {
            "head_x": s * (m["nose_x"] - n["nose_x"]) / fh * G["head_x"],
            "head_y": -(m["nose_y"] - n["nose_y"]) / fh * G["head_y"],
            "head_tilt": s * (m["roll"] - n["roll"]) * G["head_tilt"],
            "head_turn": clip(s * (m["yaw"] - n["yaw"]) * G["head_turn"]),
            "head_nod": clip((m["pitch"] - n["pitch"]) * G["head_nod"]),
            "head_scale": m["face_h"] / fh,
            "gaze_x": clip(s * (m["gaze_x"] - n["gaze_x"]) * G["gaze_x"]),
            "gaze_y": clip((m["gaze_y"] - n["gaze_y"]) * G["gaze_y"]),
            "mouth_open": clip((m["jaw"] - n["jaw"]) * G["mouth_open"], 0, 1),
            "smile": clip((m["smile"] - n["smile"]) * G["smile"], 0, 1),
        }
        bl = clip((m["brow_l"] - n["brow_l"]) * G["brow_left"])
        br = clip((m["brow_r"] - n["brow_r"]) * G["brow_right"])
        kl, kr = blink(m["blink_l"], n["blink_l"]), blink(m["blink_r"], n["blink_r"])
        tl = clip((m.get("tilt_l", 0) - n.get("tilt_l", 0)) * G["brow_angle"])
        tr = clip((m.get("tilt_r", 0) - n.get("tilt_r", 0)) * G["brow_angle"])
        # MediaPipe's "Left" is the subject's left. In mirror mode the
        # subject's left side shows on screen-right = the puppet's left.
        if self.mirror:
            out.update(brow_left=bl, brow_right=br, blink_left=kl, blink_right=kr,
                       brow_angle_left=tl, brow_angle_right=tr)
        else:
            out.update(brow_left=br, brow_right=bl, blink_left=kr, blink_right=kl,
                       brow_angle_left=tr, brow_angle_right=tl)
        return out


class FaceTracker:
    """Thin wrapper around MediaPipe's FaceLandmarker in video mode."""

    def __init__(self):
        from mediapipe.tasks.python import BaseOptions, vision

        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path())),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1, output_face_blendshapes=True)
        self._lm = vision.FaceLandmarker.create_from_options(opts)
        self._last_ms = -1

    def detect(self, frame_bgr, t_seconds: float):
        """Return ``(landmarks, blendshapes)`` or ``None`` if no face."""
        import cv2
        import mediapipe as mp

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        ms = max(int(t_seconds * 1000), self._last_ms + 1)
        self._last_ms = ms
        res = self._lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ms)
        if not res.face_landmarks:
            return None
        bs = res.face_blendshapes[0] if res.face_blendshapes else []
        return res.face_landmarks[0], bs

    def close(self):
        self._lm.close()


class ArmSolver:
    """Turns MediaPipe pose landmarks into puppet-independent arm channels.

    Positions are measured from the shoulder and divided by the performer's
    arm length (the longest shoulder-elbow-wrist length seen so far, at least
    1.1 x the shoulder width), so a fully stretched arm reaches 1.0 whatever
    the camera distance. Arms are named by the side of the screen they show
    on: ``mirror=True`` (the default) works like a mirror, as the face does,
    so raising the arm on your left moves the puppet's arm on screen-left.
    """

    def __init__(self, mirror: bool = True, min_visibility: float = 0.5):
        self.mirror = mirror
        self.min_visibility = min_visibility
        self.reset_calibration()

    def reset_calibration(self):
        self._length: dict[str, float] = {}

    @staticmethod
    def measure(landmarks, width: int, height: int) -> list[dict]:
        """Pixel positions and visibility of each arm's shoulder, elbow and wrist."""
        arms = []
        for joints in _POSE_ARMS:
            pts = [np.array([landmarks[i].x * width, landmarks[i].y * height]) for i in joints]
            vis = min(float(getattr(landmarks[i], "visibility", 1.0) or 0.0) for i in joints)
            arms.append({"shoulder": pts[0], "elbow": pts[1], "wrist": pts[2], "visibility": vis,
                         "width": width})
        return arms

    def solve(self, arms: list[dict]) -> dict:
        out = {f"arm.{side}.on": 0.0 for side in ARM_SIDES}
        if not arms:
            return out
        flip = (lambda p: np.array([p[0], p[1]])) if not self.mirror else \
            (lambda p: np.array([arms[0]["width"] - p[0], p[1]]))
        shown = [{k: flip(a[k]) for k in ("shoulder", "elbow", "wrist")} | {"visibility": a["visibility"]}
                 for a in arms]
        shown.sort(key=lambda a: a["shoulder"][0])            # by shoulder, left of screen first
        shoulder_w = float(np.linalg.norm(shown[1]["shoulder"] - shown[0]["shoulder"])) if len(shown) > 1 else 0.0
        for side, a in zip(ARM_SIDES, shown):
            s, e, w = a["shoulder"], a["elbow"], a["wrist"]
            seen = float(np.linalg.norm(e - s) + np.linalg.norm(w - e))
            length = max(self._length.get(side, 0.0), seen, 1.1 * shoulder_w, 1e-6)
            self._length[side] = length
            up = lambda v: np.array([v[0], -v[1]]) / length   # image y points down
            dw, de = up(w - s), up(e - s)
            out.update({f"arm.{side}.x": float(dw[0]), f"arm.{side}.y": float(dw[1]),
                        f"arm.{side}.ex": float(de[0]), f"arm.{side}.ey": float(de[1]),
                        f"arm.{side}.on": 1.0 if a["visibility"] >= self.min_visibility else 0.0})
        return out


class PoseTracker:
    """Thin wrapper around MediaPipe's PoseLandmarker in video mode."""

    def __init__(self):
        from mediapipe.tasks.python import BaseOptions, vision

        opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(pose_model_path())),
            running_mode=vision.RunningMode.VIDEO, num_poses=1,
            min_pose_detection_confidence=0.5, min_tracking_confidence=0.5)
        self._lm = vision.PoseLandmarker.create_from_options(opts)
        self._last_ms = -1

    def detect(self, frame_bgr, t_seconds: float):
        """Return the 33 pose landmarks (normalised image coordinates) or ``None``."""
        import cv2
        import mediapipe as mp

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        ms = max(int(t_seconds * 1000), self._last_ms + 1)
        self._last_ms = ms
        res = self._lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ms)
        return res.pose_landmarks[0] if res.pose_landmarks else None

    def close(self):
        self._lm.close()


def draw_arms(frame, landmarks, mirror: bool):
    """Shoulder-elbow-wrist lines on the (possibly mirrored) preview image."""
    import cv2

    h, w = frame.shape[:2]
    for joints in _POSE_ARMS:
        pts = [(int(((1 - landmarks[i].x) if mirror else landmarks[i].x) * w), int(landmarks[i].y * h))
               for i in joints]
        cv2.line(frame, pts[0], pts[1], (255, 170, 60), 3, cv2.LINE_AA)
        cv2.line(frame, pts[1], pts[2], (255, 170, 60), 3, cv2.LINE_AA)
        for p in pts:
            cv2.circle(frame, p, 5, (255, 120, 0), -1, cv2.LINE_AA)


def _draw(frame, landmarks, values, recording, calibrating, n_frames):
    import cv2

    h, w = frame.shape[:2]
    for i in (NOSE, R_EYE_OUT, L_EYE_OUT, FACE_R, FACE_L, FOREHEAD, CHIN):
        lm = landmarks[i]
        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 3, (0, 255, 0), -1)
    y = 20
    for k in CHANNELS:
        if k in values:
            cv2.putText(frame, f"{k:11s} {values[k]:+.2f}", (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (255, 255, 255), 1, cv2.LINE_AA)
            y += 16
    status = ("CALIBRATING - keep a neutral face" if calibrating else
              f"REC  {n_frames} frames" if recording else "R: record  C: calibrate  Q: finish")
    cv2.putText(frame, status, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 0, 255) if recording else (0, 255, 255), 2, cv2.LINE_AA)


def record(source=0, output=None, *, preview: bool = True, mirror: bool = True,
           calibrate: float = 1.0, duration: float | None = None, smooth: float = 0.06,
           gains: dict | None = None, autostart: bool | None = None,
           arms: bool = False, face: bool = True) -> MotionTrack:
    """Record a face performance, and optionally the arms.

    Parameters
    ----------
    source
        Webcam index (``0``) or a video file path.
    output
        Where to save the take (JSON). Optional.
    preview
        Show a window with tracking points and live values.
    calibrate
        Seconds at the start used to capture your neutral face.
    duration
        Stop automatically after this many recorded seconds.
    smooth
        Moving-average window (seconds) applied to the saved take.
    autostart
        Start recording right after calibration. Defaults to ``True`` for
        video files and when there is no preview, else wait for ``R``.
    arms
        Also track the arms (MediaPipe Pose Landmarker) into the
        ``arm.*`` channels described above.
    face
        Record the face. ``face=False, arms=True`` records an arms-only take,
        to layer over a face take recorded before (see
        :meth:`~manim_puppet.MotionTrack.layered`).
    """
    if not (face or arms):
        raise ValueError("nothing to record: pass face=True and/or arms=True")
    import cv2

    is_file = not isinstance(source, int)
    cap = cv2.VideoCapture(str(source) if is_file else source)
    if not cap.isOpened():
        raise RuntimeError(f"could not open video source {source!r}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if autostart is None:
        autostart = is_file or not preview
    tracker = FaceTracker() if face else None
    solver = FaceSolver(mirror=mirror, gains=gains)
    body = PoseTracker() if arms else None
    arm_solver = ArmSolver(mirror=mirror)
    face_chans = CHANNELS if face else ()
    channels = face_chans + (ARM_CHANNELS if arms else ())
    nf = len(face_chans)
    times, rows = [], []
    last_arms = {k: 0.0 for k in ARM_CHANNELS}
    recording = False
    rec_start = None
    t0 = time.monotonic()
    calib_until = calibrate
    frame_i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = frame_i / fps if is_file else time.monotonic() - t0
            frame_i += 1
            found = tracker.detect(frame, t) if tracker else None
            pose_lms = body.detect(frame, t) if body else None
            if body:
                arm_vals = arm_solver.solve(
                    ArmSolver.measure(pose_lms, frame.shape[1], frame.shape[0]) if pose_lms else [])
                # out of frame: keep the last position, switched off (the arm eases to rest)
                last_arms = {**last_arms, **arm_vals}
            values = {}
            calibrating = t < calib_until
            if found:
                m = FaceSolver.measure(*found, frame.shape[1], frame.shape[0])
                if calibrating:
                    solver.add_calibration(m)
                else:
                    if solver.neutral is None:
                        solver.add_calibration(m)
                    if autostart and not recording and rec_start is None:
                        recording, rec_start = True, t
                    values = solver.solve(m)
                    if recording:
                        times.append(t - rec_start)
                        rows.append([values[k] for k in face_chans] + [last_arms[k] for k in channels[nf:]])
            elif body and pose_lms or recording and rows:
                # no face (lost, or too small to track): hold the last face values, or
                # neutral ones, so an arms-only take still records
                if autostart and not recording and rec_start is None and not calibrating:
                    recording, rec_start = True, t
                if recording:
                    held = rows[-1][:nf] if rows else [getattr(Pose(), k) for k in face_chans]
                    times.append(t - rec_start)
                    rows.append(held + [last_arms[k] for k in channels[nf:]])
            if preview:
                shown = cv2.flip(frame, 1) if mirror else frame
                if found:
                    lms = found[0]
                    if mirror:
                        class _L:  # mirrored landmark view for drawing
                            def __init__(s, lm): s.x, s.y = 1 - lm.x, lm.y
                        lms = [_L(lm) for lm in lms]
                    _draw(shown, lms, values, recording, calibrating, len(rows))
                if pose_lms:
                    draw_arms(shown, pose_lms, mirror)
                cv2.imshow("manim-puppet mocap", shown)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    recording = not recording
                    if recording and rec_start is None:
                        rec_start = t
                    elif recording:  # resume: continue the clock where it paused
                        rec_start = t - (times[-1] if times else 0)
                if key == ord("c"):
                    solver.reset_calibration()
                    arm_solver.reset_calibration()
                    calib_until = t + calibrate
            if duration and recording and t - rec_start >= duration:
                break
    finally:
        cap.release()
        if tracker:
            tracker.close()
        if body:
            body.close()
        if preview:
            cv2.destroyAllWindows()
    if not rows:
        raise RuntimeError("nothing was recorded (no face" + (" or body" if arms else "") + " found)")
    arr = np.asarray(rows, float)
    track = MotionTrack(times, {k: arr[:, i] for i, k in enumerate(channels)},
                        meta={"source": str(source), "mirror": mirror, "fps": fps,
                              "recorded": time.strftime("%Y-%m-%d %H:%M:%S")})
    track = track.smoothed(smooth)
    if output:
        track.save(output)
    return track
