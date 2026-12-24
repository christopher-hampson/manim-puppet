"""Read Character Animator recorded takes (``.arf``) as :class:`MotionTrack`.

An ``.arf`` file is a chunked binary ("EGRF") holding, per ~0.25 s frame,
one curve per channel. Every curve is a run of cubic Bezier segments in
``(time, value)`` with times in absolute seconds. Channel names live in the
``ChnL`` chunk, e.g. ``.../Adobe.FaceTracker2.js/.../Head/Head/LeftEyebrow``.

Character Animator's face values are in its own units (eyebrow/eyelid
ratios, radians, camera fractions), so :func:`take_to_motion` maps them onto
:class:`~manim_puppet.tracks.Pose` controls, measured relative to the
take's median (which plays the role of the rest pose / calibration).
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

from .tracks import MotionTrack


def _chunks(b: bytes, off: int, end: int):
    while off + 16 <= end:
        kind = b[off:off + 1]
        if kind not in (b"<", b"["):
            raise ValueError(f"not an .arf chunk at byte {off}")
        tag = b[off + 2:off + 6].decode("latin1")
        ln = struct.unpack(">Q", b[off + 8:off + 16])[0]
        body = off + 16
        yield kind, tag, body, ln
        off = body + ((ln + 7) // 8) * 8 + 8


def _string(data: bytes) -> str:
    n = struct.unpack(">Q", data[:8])[0]
    return data[8:8 + n].decode("utf-8", "replace")


def read_take(path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return ``{channel_name: (times, values)}`` sampled from the curves.

    Times start at 0 at the beginning of the take.
    """
    b = Path(path).read_bytes()
    if b[2:6] != b"EGRF":
        raise ValueError(f"{path} is not a Character Animator take (.arf)")
    names: dict[int, str] = {}
    segs: dict[int, list[np.ndarray]] = {}
    for _, tag, body, ln in _chunks(b, 0, len(b)):
        for _, t2, b2, l2 in _chunks(b, body, body + ln):
            if t2 == "ChnL":
                name = None
                for _, t3, b3, l3 in _chunks(b, b2, b2 + l2):
                    if t3 == "ChkA":
                        name = _string(b[b3:b3 + l3])
                    elif t3 == "ChkV" and name is not None:
                        names[struct.unpack(">I", b[b3:b3 + 4])[0]] = name
            elif t2 == "FrmS":
                for _, _, fb, fl in _chunks(b, b2, b2 + l2):
                    for _, t3, b3, l3 in _chunks(b, fb, fb + fl):
                        if t3 != "FrCL":
                            continue
                        for _, _, b4, l4 in _chunks(b, b3, b3 + l3):
                            d = {t: b[bb:bb + ll] for _, t, bb, ll in _chunks(b, b4, b4 + l4)}
                            if "FCIA" not in d or "CrvA" not in d:
                                continue
                            idx = struct.unpack(">I", d["FCIA"][:4])[0]
                            crv = d["CrvA"]
                            n = struct.unpack(">Q", crv[:8])[0]
                            if n == 0:          # a channel with no curve in this frame
                                continue
                            arr = np.frombuffer(crv[8:8 + n * 64], "<f8").reshape(n, 4, 2)
                            segs.setdefault(idx, []).append(arr)
    if not segs:
        return {}
    t0 = min(s[0][0, 0, 0] for s in segs.values())
    u = np.linspace(0, 1, 6)[:, None]
    basis = np.hstack([(1 - u) ** 3, 3 * (1 - u) ** 2 * u, 3 * (1 - u) * u ** 2, u ** 3])  # (6,4)
    out = {}
    for idx, parts in segs.items():
        allseg = np.concatenate(parts)                    # (N,4,2)
        pts = np.einsum("uk,nkd->nud", basis, allseg).reshape(-1, 2)
        order = np.argsort(pts[:, 0], kind="stable")
        t, v = pts[order, 0] - t0, pts[order, 1]
        t, keep = np.unique(t, return_index=True)
        out[names.get(idx, f"channel{idx}")] = (t, v[keep])
    return out


def _find(chs, suffix, prefer="FaceTracker"):
    hits = [k for k in chs if k.endswith("/Head/Head/" + suffix)]
    hits.sort(key=lambda k: prefer not in k)
    return chs[hits[0]] if hits else None


def take_to_motion(path, fps: float = 30.0, mirror: bool = False, gains=None) -> MotionTrack:
    """Convert a Character Animator take into a :class:`MotionTrack`.

    ``gains`` scales each Pose channel (dict of field name to factor).
    Set ``mirror`` to swap screen-left and screen-right.
    """
    chs = read_take(path)
    if not chs:
        raise ValueError(f"{path} has no recorded channels")
    duration = max(t[-1] for t, _ in chs.values())
    times = np.arange(0.0, duration, 1.0 / fps)
    G = {"head_x": 1.0, "head_y": 0.5, "head_tilt": 1.0, "head_turn": 4.0, "head_nod": 6.0,
         "brow_left": 30.0, "brow_right": 30.0, "gaze_x": 2.0, "gaze_y": 1.0, "mouth_open": 1.0}
    G.update(gains or {})
    clip = lambda x, lo=-1.0, hi=1.0: np.clip(x, lo, hi)

    def ch(suffix):
        c = _find(chs, suffix)
        return None if c is None else np.interp(times, *c)

    def rel(x):
        return x - np.median(x)

    s = -1.0 if mirror else 1.0
    out: dict[str, np.ndarray] = {}
    if (dx := ch("DX")) is not None:
        out["head_x"] = clip(s * rel(dx) * G["head_x"], -0.2, 0.2)  # head heights
    if (dy := ch("DY")) is not None:
        out["head_y"] = clip(-rel(dy) * G["head_y"], -0.1, 0.1)
    if (rz := ch("Orient/Z")) is not None:
        out["head_tilt"] = s * np.degrees(rel(rz)) * G["head_tilt"]
    if (ry := ch("Orient/Y")) is not None:
        out["head_turn"] = clip(s * rel(ry) * G["head_turn"])
    if (rx := ch("Orient/X")) is not None:
        out["head_nod"] = clip(-rel(rx) * G["head_nod"])
    if (sc := ch("Scale")) is not None:
        out["head_scale"] = sc / np.median(sc)
    brows = {"brow_left": ch("LeftEyebrow"), "brow_right": ch("RightEyebrow")}
    lids = {"blink_left": ch("LeftEyelid"), "blink_right": ch("RightEyelid")}
    for k, v in brows.items():
        if v is not None:
            out[k] = clip(rel(v) * G[k])
    for k, v in lids.items():
        if v is not None:
            open_ = np.percentile(v, 90)
            out[k] = clip((0.85 * open_ - v) / (0.4 * open_), 0.0, 1.0)
    gx = [g for g in (ch("LeftEyeGazeX"), ch("RightEyeGazeX")) if g is not None]
    gy = [g for g in (ch("LeftEyeGazeY"), ch("RightEyeGazeY")) if g is not None]
    if gx:
        out["gaze_x"] = clip(s * rel(np.mean(gx, axis=0)) * G["gaze_x"])
    if gy:
        out["gaze_y"] = clip(rel(np.mean(gy, axis=0)) * G["gaze_y"])
    if (my := ch("MouthSY")) is not None:
        lo, hi = np.percentile(my, [50, 98])
        out["mouth_open"] = clip((my - lo) / max(hi - lo, 1e-6) * G["mouth_open"], 0.0, 1.0)
    if mirror:
        for a, b in (("brow_left", "brow_right"), ("blink_left", "blink_right")):
            if a in out and b in out:
                out[a], out[b] = out[b], out[a]
    triggers = {k.rsplit("/", 1)[-1]: float(np.median(v)) for k, (t, v) in chs.items()
                if "Triggers.js" in k}
    meta = {"source": Path(path).name, "fps": fps, "format": "Character Animator take",
            "triggers": triggers}
    return MotionTrack(times, out, meta)
