"""Idle motion: the small, never-quite-still movement of a tracked face.

Motion capture is never perfectly still. The head drifts and settles, the
eyes hop between fixations, the brows twitch, and a faint tremor rides on
top. A keyframed puppet has none of this, so it looks frozen between
moves. :class:`IdleMotion` adds it back as small offsets on the pose.

The motion is a deterministic function of time (seeded noise), so a scene
renders the same every time and can be scrubbed.
"""

from __future__ import annotations

import zlib
from dataclasses import asdict, dataclass, fields

import numpy as np

#: How far each channel wanders at ``amount=1`` (its RMS, in pose units:
#: head heights for x/y, degrees for tilt, -1..1 for the rest). Measured to
#: look like a person sitting still in front of a webcam.
CHANNELS = {
    "head_x": 0.004,
    "head_y": 0.002,
    "head_tilt": 0.6,
    "head_turn": 0.018,
    "head_nod": 0.035,
    "brow_left": 0.025,
    "brow_right": 0.025,
    "body_tilt": 0.2,
}

#: channels that move together: (shared source, share of it)
_COUPLED = {"brow_left": ("brows", 0.8), "brow_right": ("brows", 0.8),
            "head_turn": ("head_sway", 0.5), "head_x": ("head_sway", 0.5)}


@dataclass
class IdleSettings:
    """Settings for :meth:`Puppet.idle` (and ``[idle]`` in puppet.toml)."""

    #: overall size of the movement (1 = a person sitting still; 0 = none)
    amount: float = 1.0
    #: how fast it wanders (1 = natural; 2 = twice as restless)
    speed: float = 1.0
    #: a quicker wobble on top (share of the slow drift; 0 = none)
    tremor: float = 0.0
    #: how far the eyes hop between fixations (-1..1 gaze units; 0 = still eyes)
    gaze: float = 0.06
    #: average seconds the eyes rest before hopping
    fixation: float = 2.2
    #: a different seed gives a different (but repeatable) performance
    seed: int = 0
    enabled: bool = True

    @classmethod
    def keys(cls) -> list[str]:
        return [f.name for f in fields(cls)]

    def update(self, **values) -> "IdleSettings":
        bad = set(values) - set(self.keys())
        if bad:
            raise KeyError(f"unknown idle settings {sorted(bad)}; use {self.keys()}")
        for k, v in values.items():
            setattr(self, k, type(getattr(self, k))(v))
        return self

    def to_dict(self) -> dict:
        return asdict(self)


class _Noise:
    """Smooth band-limited noise with unit RMS: a few sines at random
    frequencies and phases, larger at the slow end (like 1/f drift)."""

    def __init__(self, rng: np.random.Generator, lo: float, hi: float, n: int):
        self.f = np.exp(rng.uniform(np.log(lo), np.log(hi), n))
        self.phase = rng.uniform(0, 2 * np.pi, n)
        a = self.f ** -0.5
        self.a = a / np.sqrt(np.sum(a * a) / 2)     # RMS of a sum of sines

    def __call__(self, t: float) -> float:
        return float(np.sum(self.a * np.sin(2 * np.pi * self.f * t + self.phase)))


class IdleMotion:
    """Pose offsets that make a still puppet look alive."""

    def __init__(self, settings: IdleSettings | None = None):
        self.settings = settings or IdleSettings()
        self._build()

    def _rng(self, name: str) -> np.random.Generator:
        return np.random.default_rng([self.settings.seed, zlib.crc32(name.encode())])

    def _build(self):
        names = set(CHANNELS) | {src for src, _ in _COUPLED.values()}
        self._slow = {n: _Noise(self._rng(n), 0.04, 0.3, 6) for n in names}
        self._fast = {n: _Noise(self._rng(n + ":tremor"), 1.0, 2.5, 3) for n in CHANNELS}
        self._seed_built = self.settings.seed
        self._fix_t: list[float] = [0.0]
        self._fix_xy: list[np.ndarray] = [np.zeros(2)]
        self._fix_rng = self._rng("gaze")

    def offsets(self, t: float) -> dict[str, float]:
        """Pose offsets at time ``t`` (seconds)."""
        s = self.settings
        if s.seed != self._seed_built:
            self._build()
        if not s.enabled or s.amount <= 0:
            return {}
        u = t * s.speed
        out = {}
        for name, rms in CHANNELS.items():
            v = self._slow[name](u)
            if name in _COUPLED:
                src, share = _COUPLED[name]
                v = share * self._slow[src](u) + np.sqrt(1 - share * share) * v
            if s.tremor:
                v += s.tremor * self._fast[name](u)
            out[name] = s.amount * rms * v
        if s.gaze > 0:
            gx, gy = self.gaze_at(u)
            out["gaze_x"], out["gaze_y"] = s.amount * gx, s.amount * gy
        return out

    def gaze_at(self, u: float) -> tuple[float, float]:
        """Saccades: the eyes rest, then hop (in about 60 ms) to a new point,
        mostly near the camera."""
        s = self.settings
        while self._fix_t[-1] <= u:                   # lay out fixations up to u
            hold = self._fix_rng.gamma(3.0, max(s.fixation, 0.05) / 3.0)
            r = s.gaze * np.sqrt(self._fix_rng.uniform()) * (1.6 if self._fix_rng.uniform() < 0.2 else 1.0)
            a = self._fix_rng.uniform(0, 2 * np.pi)
            self._fix_t.append(self._fix_t[-1] + hold)
            self._fix_xy.append(np.array([r * np.cos(a), 0.6 * r * np.sin(a)]))
        i = int(np.searchsorted(self._fix_t, u, side="right")) - 1
        k = np.clip((u - self._fix_t[i]) / 0.06, 0, 1)          # the hop itself
        k = k * k * (3 - 2 * k)
        prev = self._fix_xy[i - 1] if i > 0 else self._fix_xy[0]
        xy = prev + k * (self._fix_xy[i] - prev)
        return float(xy[0]), float(xy[1])
