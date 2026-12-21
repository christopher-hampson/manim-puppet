"""Pose state and recorded tracks (visemes, motion capture).

Both tracks save to small JSON files so takes can be recorded once and
replayed in any scene.
"""

from __future__ import annotations

import bisect
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from .naming import canonical_viseme


@dataclass
class Pose:
    """Everything the puppet can do, as plain numbers.

    Units: positions in head heights, angles in degrees, other controls are
    normalised (-1..1 or 0..1).
    """

    head_x: float = 0.0
    head_y: float = 0.0
    head_tilt: float = 0.0     #: degrees, counter-clockwise
    head_turn: float = 0.0     #: -1 (looks screen-left) .. 1 (screen-right)
    head_nod: float = 0.0      #: -1 (down) .. 1 (up)
    head_scale: float = 1.0
    body_x: float = 0.0
    body_y: float = 0.0
    body_tilt: float = 0.0
    brow_left: float = 0.0     #: -1 (frown) .. 1 (raised)
    brow_right: float = 0.0
    brow_angle_left: float = 0.0   #: -1 (inner end down: cross) .. 1 (inner end up: worried)
    brow_angle_right: float = 0.0
    gaze_x: float = 0.0        #: -1 .. 1 (screen left .. right)
    gaze_y: float = 0.0        #: -1 .. 1 (down .. up)
    blink_left: float = 0.0    #: 0 open .. 1 closed
    blink_right: float = 0.0
    mouth_open: float = 0.0    #: used only when ``viseme`` is None
    smile: float = 0.0         #: used only when ``viseme`` is None
    breathe: float = 0.0       #: 0 exhaled .. 1 fully inhaled (added to auto-breathing)
    viseme: str | None = None

    @classmethod
    def numeric_fields(cls) -> list[str]:
        return [f.name for f in fields(cls) if f.name != "viseme"]

    def copy(self) -> "Pose":
        return Pose(**asdict(self))

    def update(self, values: dict) -> "Pose":
        for k, v in values.items():
            if not hasattr(self, k):
                raise AttributeError(f"Pose has no field {k!r}")
            setattr(self, k, v)
        return self


# --------------------------------------------------------------------------
class VisemeTrack:
    """Mouth shapes over time: a list of ``(start_time, viseme)`` keys."""

    FORMAT = "manim-puppet/visemes"

    def __init__(self, keys=(), duration: float | None = None, meta=None):
        keys = sorted((float(t), canonical_viseme(v) or v) for t, v in keys)
        self.times = [t for t, _ in keys]
        self.visemes = [v for _, v in keys]
        self.duration = duration if duration is not None else (self.times[-1] if keys else 0.0)
        self.meta = dict(meta or {})

    @property
    def keys(self):
        return list(zip(self.times, self.visemes))

    def at(self, t: float) -> str:
        if not self.times or t < self.times[0] or t >= self.duration:
            return "Neutral"
        return self.visemes[bisect.bisect_right(self.times, t) - 1]

    def shifted(self, offset: float) -> "VisemeTrack":
        return VisemeTrack([(t + offset, v) for t, v in self.keys],
                           self.duration + offset, self.meta)

    def __len__(self):
        return len(self.times)

    def __repr__(self):
        return f"VisemeTrack({len(self)} keys, {self.duration:.2f}s)"

    def to_dict(self):
        return {"format": self.FORMAT, "version": 1, "duration": self.duration,
                "meta": self.meta,
                "keys": [{"t": round(t, 4), "viseme": v} for t, v in self.keys]}

    @classmethod
    def from_dict(cls, d):
        return cls([(k["t"], k["viseme"]) for k in d["keys"]], d.get("duration"), d.get("meta"))

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))
        return Path(path)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))


# --------------------------------------------------------------------------
class MotionTrack:
    """Sampled performance data (face mocap, or anything else).

    ``channels`` are :class:`Pose` field names; values are linearly
    interpolated between samples.
    """

    FORMAT = "manim-puppet/motion"

    def __init__(self, times, channels: dict[str, np.ndarray], meta=None):
        self.times = np.asarray(times, float)
        self.channels = {k: np.asarray(v, float) for k, v in channels.items()}
        for k, v in self.channels.items():
            if len(v) != len(self.times):
                raise ValueError(f"channel {k!r} has {len(v)} samples, expected {len(self.times)}")
        self.meta = dict(meta or {})

    @property
    def duration(self) -> float:
        return float(self.times[-1]) if len(self.times) else 0.0

    @staticmethod
    def is_step(name: str) -> bool:
        """Channels that hold a value until the next sample (triggers, on/off)."""
        return name.startswith("swap.") or name.endswith(".on")

    def sample(self, t: float, only=None) -> dict[str, float]:
        names = only if only is not None else self.channels.keys()
        out = {}
        for k in names:
            if k not in self.channels:
                continue
            v = self.channels[k]
            if self.is_step(k):
                i = int(np.clip(np.searchsorted(self.times, t, "right") - 1, 0, len(v) - 1))
                out[k] = float(v[i])
            else:
                out[k] = float(np.interp(t, self.times, v))
        return out

    def smoothed(self, seconds: float = 0.1) -> "MotionTrack":
        """Moving-average smoothing (removes camera jitter)."""
        if len(self.times) < 3 or seconds <= 0:
            return self
        dt = float(np.median(np.diff(self.times)))
        n = max(1, int(round(seconds / dt)))
        if n < 2:
            return self
        kernel = np.ones(n) / n
        out = {}
        for k, v in self.channels.items():
            if self.is_step(k):
                out[k] = v
                continue
            padded = np.pad(v, (n // 2, n - 1 - n // 2), mode="edge")
            out[k] = np.convolve(padded, kernel, mode="valid")
        return MotionTrack(self.times, out, self.meta)

    def scaled(self, **gains) -> "MotionTrack":
        """Exaggerate or tone down channels, e.g. ``scaled(head_tilt=0.5)``."""
        return MotionTrack(self.times, {k: v * gains.get(k, 1.0) for k, v in self.channels.items()}, self.meta)

    def trimmed(self, start=0.0, end=None) -> "MotionTrack":
        end = self.duration if end is None else end
        m = (self.times >= start) & (self.times <= end)
        return MotionTrack(self.times[m] - start, {k: v[m] for k, v in self.channels.items()}, self.meta)

    def _match(self, names) -> list[str]:
        """Channel names matching ``names`` (``"arm."`` matches every ``arm.*`` channel)."""
        names = (names,) if isinstance(names, str) else tuple(names)
        return [k for k in self.channels
                if any(k == n or (n.endswith(".") and k.startswith(n)) for n in names)]

    def without(self, *names) -> "MotionTrack":
        """A copy without some channels: ``take.without("arm.")`` drops the arms,
        ``take.without("head_x", "head_y")`` two face channels."""
        drop = set(self._match(names))
        return MotionTrack(self.times, {k: v for k, v in self.channels.items() if k not in drop}, self.meta)

    def only(self, *names) -> "MotionTrack":
        """A copy with just some channels (same matching as :meth:`without`)."""
        keep = set(self._match(names))
        return MotionTrack(self.times, {k: v for k, v in self.channels.items() if k in keep}, self.meta)

    @classmethod
    def layered(cls, *tracks: "MotionTrack", replace: bool = False,
                starts=None) -> "MotionTrack":
        """Combine takes recorded separately into one, e.g. a face take and an arms take.

        Every take keeps its own channels, so nothing is lost. If two takes
        record the same channel this raises, rather than silently letting one
        win: drop it from one of them with :meth:`without`, or pass
        ``replace=True`` to let later takes win.

        Takes start at 0, or at ``starts[i]`` seconds. Before a take starts its
        channels are at rest, and after it ends they hold their last value,
        except ``.on`` channels (tracked arms, dragged limbs), which switch off
        so those limbs ease back to rest.
        """
        starts = list(starts) if starts is not None else []
        pairs = [(t, float(starts[i]) if i < len(starts) else 0.0)
                 for i, t in enumerate(tracks) if t is not None]
        tracks = [t for t, _ in pairs]
        starts = [s for _, s in pairs]
        if not tracks:
            raise ValueError("no takes to layer")
        if len(tracks) == 1 and starts[0] == 0:
            return tracks[0]
        owner: dict[str, int] = {}
        for i, t in enumerate(tracks):
            clash = sorted(k for k in t.channels if k in owner)
            if clash and not replace:
                shown = ", ".join(clash[:6]) + (" ..." if len(clash) > 6 else "")
                raise ValueError(
                    f"takes {owner[clash[0]] + 1} and {i + 1} both record {shown}: drop them from one "
                    f"take with .without(...), or pass replace=True to let the later take win")
            owner.update({k: i for k in t.channels})
        ends = [np.array([s + t.duration + 1e-3]) for t, s in zip(tracks, starts)]  # where .on drops
        times = np.unique(np.concatenate([t.times + s for t, s in zip(tracks, starts)]
                                         + [np.zeros(1)] + ends))
        times = times[times <= max(s + t.duration for t, s in zip(tracks, starts)) + 1e-3]
        rest = Pose()
        chans = {}
        for k, i in owner.items():
            t, local = tracks[i], times - starts[i]
            col = np.array([t.sample(x, only=[k])[k] for x in local]) if cls.is_step(k) \
                else np.interp(local, t.times, t.channels[k])
            before = 0.0 if k.endswith(".on") else getattr(rest, k, None)
            if before is not None and isinstance(before, (int, float)):
                col = np.where(local < -1e-9, float(before), col)
            if k.endswith(".on"):
                col = np.where(local > t.duration + 1e-9, 0.0, col)
            chans[k] = col
        meta = {"layers": [t.meta.get("name", f"take {i + 1}") for i, t in enumerate(tracks)]}
        return cls(times, chans, meta)

    def __repr__(self):
        return f"MotionTrack({len(self.times)} samples, {self.duration:.2f}s, {sorted(self.channels)})"

    def to_dict(self):
        names = sorted(self.channels)
        return {"format": self.FORMAT, "version": 1, "channels": names, "meta": self.meta,
                "frames": [[round(float(t), 4)] + [round(float(self.channels[n][i]), 5) for n in names]
                           for i, t in enumerate(self.times)]}

    @classmethod
    def from_dict(cls, d):
        frames = np.asarray(d["frames"], float).reshape(-1, len(d["channels"]) + 1)
        return cls(frames[:, 0], {n: frames[:, i + 1] for i, n in enumerate(d["channels"])}, d.get("meta"))

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict()))
        return Path(path)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))
