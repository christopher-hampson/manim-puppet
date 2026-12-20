"""Face motion capture: webcam or video -> :class:`MotionTrack`.

Needs the ``mocap`` extra (``uv add 'manim-puppet[mocap]'``), which brings in
MediaPipe and OpenCV. The MediaPipe face model (~4 MB) is downloaded once to
``~/.cache/manim-puppet``.

Recorded channels (all :class:`~manim_puppet.Pose` fields):
head_x, head_y, head_tilt, head_turn, head_nod, head_scale,
brow_left, brow_right, brow_angle_left, brow_angle_right, gaze_x, gaze_y, blink_left, blink_right,
mouth_open, smile.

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

from .tracks import MotionTrack

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
CACHE = Path.home() / ".cache" / "manim-puppet"

# landmark indices (MediaPipe face mesh)
NOSE, R_EYE_OUT, L_EYE_OUT, FACE_R, FACE_L, FOREHEAD, CHIN = 1, 33, 263, 234, 454, 10, 152

CHANNELS = ("head_x", "head_y", "head_tilt", "head_turn", "head_nod", "head_scale",
            "brow_left", "brow_right", "brow_angle_left", "brow_angle_right", "gaze_x", "gaze_y", "blink_left", "blink_right",
            "mouth_open", "smile")


def model_path() -> Path:
    path = CACHE / "face_landmarker.task"
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MediaPipe face model to {path} ...")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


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
           gains: dict | None = None, autostart: bool | None = None) -> MotionTrack:
    """Record a face performance.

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
    """
    import cv2

    is_file = not isinstance(source, int)
    cap = cv2.VideoCapture(str(source) if is_file else source)
    if not cap.isOpened():
        raise RuntimeError(f"could not open video source {source!r}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if autostart is None:
        autostart = is_file or not preview
    tracker = FaceTracker()
    solver = FaceSolver(mirror=mirror, gains=gains)
    times, rows = [], []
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
            found = tracker.detect(frame, t)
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
                        rows.append([values[k] for k in CHANNELS])
            elif recording and rows:  # face lost: hold the last values
                times.append(t - rec_start)
                rows.append(rows[-1])
            if preview:
                shown = cv2.flip(frame, 1) if mirror else frame
                if found:
                    lms = found[0]
                    if mirror:
                        class _L:  # mirrored landmark view for drawing
                            def __init__(s, lm): s.x, s.y = 1 - lm.x, lm.y
                        lms = [_L(lm) for lm in lms]
                    _draw(shown, lms, values, recording, calibrating, len(rows))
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
                    calib_until = t + calibrate
            if duration and recording and t - rec_start >= duration:
                break
    finally:
        cap.release()
        tracker.close()
        if preview:
            cv2.destroyAllWindows()
    if not rows:
        raise RuntimeError("no face frames were recorded")
    arr = np.asarray(rows, float)
    track = MotionTrack(times, {k: arr[:, i] for i, k in enumerate(CHANNELS)},
                        meta={"source": str(source), "mirror": mirror, "fps": fps,
                              "recorded": time.strftime("%Y-%m-%d %H:%M:%S")})
    track = track.smoothed(smooth)
    if output:
        track.save(output)
    return track
