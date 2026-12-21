"""Editing recorded takes: trim, cut, and hand-tuning channels over a range.

Every operation takes and returns a :class:`Take` (motion, lip sync and
sound together), so cutting a second out of a take cuts it from all three
and they stay in step. Channel edits fade in and out over ``feather``
seconds at the ends of the range, so they never make the puppet jump.

Operations (the ``op`` of a dict passed to :func:`apply`):

* ``trim``: keep only ``start``..``end``;
* ``cut``: remove ``start``..``end`` and close the gap;
* ``scale``: exaggerate (``factor`` > 1) or tone down (< 1) movement away from rest;
* ``offset``: add ``amount``;
* ``smooth``: average over ``seconds``;
* ``rest``: hold the channel at rest (flattens a bad moment);
* ``draw``: replace the values with a drawn curve (``points``: ``[[t, value], ...]``);
* ``delete``: drop channels from the take altogether.

Channel edits take ``channels`` (names, or prefixes ending in ``.`` such as
``"arm."``) and an optional ``start``/``end`` (default: the whole take).
"""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..lipsync import SR
from ..tracks import MotionTrack, Pose, VisemeTrack

FEATHER = 0.15


@dataclass
class Take:
    motion: MotionTrack
    visemes: VisemeTrack | None = None
    audio: np.ndarray | None = None      #: mono float samples at ``sr``
    sr: int = SR

    @property
    def duration(self) -> float:
        d = [self.motion.duration]
        if self.visemes is not None:
            d.append(self.visemes.duration)
        if self.audio is not None:
            d.append(len(self.audio) / self.sr)
        return max(d)


def read_wav(path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as w:
        sr, n, width, ch = w.getframerate(), w.getnframes(), w.getsampwidth(), w.getnchannels()
        raw = w.readframes(n)
    if width != 2:
        raise ValueError(f"{Path(path).name}: only 16-bit WAV files can be edited")
    x = np.frombuffer(raw, "<i2").astype(np.float32) / 32767
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def rest_value(name: str) -> float:
    """The value a channel has at rest (Pose defaults; 0 for arms, limbs, triggers)."""
    v = getattr(Pose(), name, None)
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else (
        -1.0 if name.startswith("swap.") else 0.0)


# ---------------------------------------------------------------- time edits
def _sample_at(m: MotionTrack, t: float) -> dict:
    return m.sample(t)


def _resample_motion(m: MotionTrack, keep: list[tuple[float, float]]) -> MotionTrack:
    """Keep the time ranges in ``keep`` (start, end), joined end to end."""
    times, cols = [], {k: [] for k in m.channels}
    offset = 0.0
    for a, b in keep:
        if b <= a:
            continue
        inner = m.times[(m.times > a) & (m.times < b)]
        ts = np.concatenate([[a], inner, [b]])
        for t in ts:
            v = _sample_at(m, t)
            for k in cols:
                cols[k].append(v[k])
        times.extend(ts - a + offset)
        offset += b - a
    if not times:
        raise ValueError("nothing would be left of the take")
    t = np.array(times)
    t[1:] = np.maximum(t[1:], t[:-1] + 1e-6)         # joins: keep times increasing
    return MotionTrack(t, {k: np.array(v) for k, v in cols.items()}, m.meta)


def _resample_visemes(v: VisemeTrack | None, keep) -> VisemeTrack | None:
    if v is None:
        return None
    keys, offset = [], 0.0
    for a, b in keep:
        if b <= a:
            continue
        keys.append((offset, v.at(a)))
        keys += [(t - a + offset, vis) for t, vis in v.keys if a < t < b]
        offset += b - a
    return VisemeTrack(keys, duration=offset, meta=v.meta)


def _resample_audio(x: np.ndarray | None, sr: int, keep) -> np.ndarray | None:
    if x is None:
        return None
    parts = [x[int(round(a * sr)):int(round(b * sr))] for a, b in keep if b > a]
    if len(parts) > 1:  # a few ms crossfade at each join: no click
        n = int(0.005 * sr)
        out = parts[0]
        for p in parts[1:]:
            if len(out) >= n and len(p) >= n:
                fade = np.linspace(0, 1, n, dtype=np.float32)
                p = p.copy()
                p[:n] = out[-n:] * (1 - fade) + p[:n] * fade
                out = out[:-n]
            out = np.concatenate([out, p])
        return out
    return parts[0] if parts else np.zeros(0, np.float32)


def _range(op, take: Take) -> tuple[float, float]:
    a = float(op.get("start", 0.0))
    b = float(op.get("end", take.duration)) if op.get("end") is not None else take.duration
    a, b = max(0.0, min(a, b)), min(take.duration, max(a, b))
    return a, b


def _time_edit(take: Take, keep) -> Take:
    return Take(_resample_motion(take.motion, keep), _resample_visemes(take.visemes, keep),
                _resample_audio(take.audio, take.sr, keep), take.sr)


# ---------------------------------------------------------------- channel edits
def _weights(times, a, b, feather):
    """1 inside [a, b], easing to 0 over ``feather`` seconds outside it."""
    w = np.zeros_like(times)
    inside = (times >= a) & (times <= b)
    w[inside] = 1.0
    if feather > 0:
        for edge, sign in ((a, -1), (b, 1)):
            d = (times - edge) * sign
            m = (d > 0) & (d < feather) & ~inside
            u = 1 - d[m] / feather
            w[m] = np.maximum(w[m], u * u * (3 - 2 * u))
    return w


def _with_points(m: MotionTrack, extra: np.ndarray) -> MotionTrack:
    """The same track sampled at extra times too (so edits have room to bend)."""
    t = np.unique(np.concatenate([m.times, extra]))
    t = t[(t >= m.times[0]) & (t <= m.times[-1])]
    if len(t) == len(m.times):
        return m
    cols = {k: [] for k in m.channels}
    for x in t:
        v = m.sample(x)
        for k in cols:
            cols[k].append(v[k])
    return MotionTrack(t, {k: np.array(v) for k, v in cols.items()}, m.meta)


def _channel_edit(take: Take, op: dict) -> Take:
    m = take.motion
    names = m._match(op.get("channels") or list(m.channels))
    if not names:
        raise ValueError("none of those channels are in the take")
    a, b = _range(op, take)
    feather = float(op.get("feather", FEATHER))
    kind = op["op"]
    if kind == "draw":
        pts = np.asarray(op["points"], float).reshape(-1, 2)
        pts = pts[np.argsort(pts[:, 0])]
        a, b = float(pts[0, 0]), float(pts[-1, 0])
        m = _with_points(m, pts[:, 0])
    else:
        m = _with_points(m, np.array([a, b]))
    t = m.times
    w = _weights(t, a, b, feather)
    chans = dict(m.channels)
    for k in names:
        v = chans[k].astype(float).copy()
        step = MotionTrack.is_step(k)
        r = rest_value(k)
        if kind == "scale":
            if step:
                continue
            new = r + (v - r) * float(op["factor"])
        elif kind == "offset":
            if step:
                continue
            new = v + float(op["amount"])
        elif kind == "smooth":
            if step or len(t) < 3:
                continue
            dt = float(np.median(np.diff(t)))
            n = max(1, int(round(float(op.get("seconds", 0.3)) / max(dt, 1e-6))))
            kernel = np.ones(n) / n
            new = np.convolve(np.pad(v, (n // 2, n - 1 - n // 2), mode="edge"), kernel, mode="valid")
        elif kind == "rest":
            new = np.full_like(v, r)
        elif kind == "draw":
            new = np.interp(t, pts[:, 0], pts[:, 1])
            if step:
                new = np.round(new)
        else:
            raise ValueError(f"unknown edit {kind!r}")
        if step:  # on/off and triggers switch, they don't fade
            v = np.where(w >= 0.5, new, v)
        else:
            v = v + (new - v) * w
        chans[k] = v
    return Take(MotionTrack(t, chans, m.meta), take.visemes, take.audio, take.sr)


def apply(take: Take, op: dict) -> Take:
    kind = op.get("op")
    if kind == "trim":
        a, b = _range(op, take)
        return _time_edit(take, [(a, b)])
    if kind == "cut":
        a, b = _range(op, take)
        if b - a >= take.duration - 1e-6:
            raise ValueError("that would cut the whole take")
        return _time_edit(take, [(0.0, a), (b, take.duration)])
    if kind == "delete":
        names = take.motion._match(op.get("channels") or [])
        if not names:
            raise ValueError("none of those channels are in the take")
        return Take(take.motion.without(*names), take.visemes, take.audio, take.sr)
    if kind in ("scale", "offset", "smooth", "rest", "draw"):
        return _channel_edit(take, op)
    raise ValueError(f"unknown edit {kind!r}")


def apply_all(take: Take, ops: list[dict]) -> Take:
    for op in ops:
        take = apply(take, op)
    return take
