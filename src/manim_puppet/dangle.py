"""Dangle: physics for parts that swing (hair, earrings, tails, tentacles).

Like Character Animator's Dangle behaviour. A dangle is a chain of points
(a limb's joints). Its root follows the layer it hangs from; every other
point is a mass that

* is pulled back towards the chain's drawn shape (``stiffness``),
* falls (``gravity``) and is pushed by ``wind``,
* loses speed (``damping``),
* keeps its distance from the point before it (the chain doesn't stretch),
* bends at most ``max_bend`` degrees away from its drawn angle at each
  joint (so it can't fold back on itself).

So the chain trails behind when the puppet moves, swings, and settles back
to its drawn shape. Units: lengths are the puppet's head heights, time is
seconds, and the defaults suit a head about 1 unit tall moving at speaking
pace.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields

import numpy as np

STEP = 1 / 240          # physics sub-step (seconds)
MAX_DT = 0.25           # a longer gap (a jump in a scene) just settles
MAX_SPEED = 12.0        # head heights per second: a sudden jump of the puppet can't whip the chain


@dataclass
class DangleSettings:
    #: how strongly each point returns to the drawn shape (1/s^2); higher is stiffer
    stiffness: float = 60.0
    #: how quickly swinging dies away (1/s); 0 swings for ever
    damping: float = 3.0
    #: downward pull, in head heights / s^2 (0: floats, like underwater)
    gravity: float = 4.0
    #: sideways push, head heights / s^2 (negative: to screen-left)
    wind: float = 0.0
    #: how much the wind gusts (0: steady, 1: comes and goes)
    gusts: float = 0.5
    #: stiffness is this many times higher at the root than at the tip
    root_stiffness: float = 3.0
    #: most a joint can bend away from its drawn angle (degrees)
    max_bend: float = 60.0
    #: turn the dangle off without removing it
    enabled: bool = True

    @classmethod
    def keys(cls) -> list[str]:
        return [f.name for f in fields(cls)]

    def update(self, **values) -> "DangleSettings":
        for k, v in values.items():
            if k not in self.keys():
                raise KeyError(f"unknown dangle setting {k!r}; use {', '.join(self.keys())}")
            setattr(self, k, bool(v) if k == "enabled" else float(v))
        return self

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in self.keys()}


@dataclass
class DangleChain:
    """The moving state of one dangle (rest coordinates, y up)."""

    rest: np.ndarray                         #: (n, 2) drawn joint positions, root first
    settings: DangleSettings
    scale: float = 1.0                       #: head height in rest units
    pos: np.ndarray | None = None
    vel: np.ndarray | None = None
    lengths: np.ndarray = field(init=False)
    phase: float = 0.0
    frame: np.ndarray | None = None          #: the root layer's transform at the last step

    def __post_init__(self):
        self.rest = np.asarray(self.rest, float)
        self.lengths = np.linalg.norm(np.diff(self.rest, axis=0), axis=1)

    def reset(self, frame: np.ndarray | None = None, settle: float = 2.0):
        """Snap to the drawn shape (moved by ``frame``, a 3x3 affine), then let it
        hang for ``settle`` seconds so it starts at rest rather than sagging."""
        self.pos = self._shape(frame)
        self.vel = np.zeros_like(self.pos)
        self.frame = None if frame is None else np.array(frame, float)
        if settle > 0 and self.settings.enabled:
            F = np.eye(3) if frame is None else frame
            for i in range(int(settle / MAX_DT)):
                self.step(MAX_DT, F, -settle + i * MAX_DT, _wind=False)
            self.vel[:] = 0.0

    def _shape(self, frame):
        if frame is None:
            return self.rest.copy()
        return self.rest @ frame[:2, :2].T + frame[:2, 2]

    def follow(self, points: np.ndarray):
        """Take over a pose set by something else (IK while pinned), at rest speed."""
        self.pos = np.asarray(points, float).copy()
        self.vel = np.zeros_like(self.pos)

    def step(self, dt: float, frame: np.ndarray, t: float, _wind: bool = True) -> np.ndarray:
        """Advance by ``dt`` seconds with the root's layer at ``frame``; returns positions."""
        if self.pos is None:
            self.reset(frame)
        s = self.settings
        if not s.enabled:
            self.reset(frame)
            return self.pos
        if dt <= 0:
            return self.pos
        dt = min(dt, MAX_DT)
        n = max(1, int(np.ceil(dt / STEP)))
        h = dt / n
        frame = np.asarray(frame, float)
        start = self.frame if self.frame is not None else frame
        self.frame = frame.copy()
        H = self.scale
        vmax = MAX_SPEED * H
        k = len(self.pos)
        # stiffer near the root, softer at the tip
        w = np.linspace(1.0, 0.0, k - 1) if k > 1 else np.ones(0)
        stiff = s.stiffness * (1.0 + (s.root_stiffness - 1.0) * w)
        lengths = self.lengths * np.sqrt(abs(np.linalg.det(frame[:2, :2])))  # the layer may be scaled
        for j in range(n):
            tj = t - dt + (j + 1) * h
            # the layer moved during this frame: move the root smoothly, not in one jump
            F = start + (frame - start) * ((j + 1) / n)
            R = F[:2, :2]
            rest_vec = np.diff(self.rest, axis=0) @ R.T   # drawn segments, turned with the layer
            gust = 1.0 + s.gusts * (0.6 * np.sin(1.3 * tj + self.phase) + 0.4 * np.sin(3.1 * tj))
            acc_const = np.array([s.wind * gust if _wind else 0.0, -s.gravity]) * H
            self.pos[0] = self.rest[0] @ R.T + F[:2, 2]
            self.vel[0] = 0.0
            # where each point would be if the chain kept its drawn bends from the point before
            want = self.pos[:-1] + rest_vec
            acc = stiff[:, None] * (want - self.pos[1:]) + acc_const
            self.vel[1:] += acc * h
            self.vel[1:] *= np.exp(-s.damping * h)
            prev = self.pos.copy()
            self.pos[1:] += self.vel[1:] * h
            limit = np.radians(s.max_bend)
            prev_dir = None
            for i in range(1, k):                        # keep lengths, limit bends
                d = self.pos[i] - self.pos[i - 1]
                ang = np.arctan2(d[1], d[0])
                r = rest_vec[i - 1]
                drawn = np.arctan2(r[1], r[0])
                if prev_dir is not None:                 # drawn bend, relative to the segment before
                    q = rest_vec[i - 2]
                    drawn = prev_dir + _wrap(drawn - np.arctan2(q[1], q[0]))
                dev = _wrap(ang - drawn)
                if abs(dev) > limit:
                    ang = drawn + np.sign(dev) * limit
                self.pos[i] = self.pos[i - 1] + lengths[i - 1] * np.array([np.cos(ang), np.sin(ang)])
                prev_dir = ang
            self.vel[1:] = (self.pos[1:] - prev[1:]) / h  # stay consistent with the constraint
            speed = np.linalg.norm(self.vel, axis=1, keepdims=True)
            self.vel *= np.minimum(1.0, vmax / np.maximum(speed, 1e-12))
        return self.pos


def _wrap(a):
    """An angle in (-pi, pi]."""
    return (a + np.pi) % (2 * np.pi) - np.pi
