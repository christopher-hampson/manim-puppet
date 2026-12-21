"""Manim animations that drive a :class:`~manim_puppet.Puppet`."""

from __future__ import annotations

import numpy as np
from manim import Animation, Mobject, linear, path_along_arc, smooth

from .puppet import Puppet
from .tracks import MotionTrack, Pose, VisemeTrack


class _PuppetAnimation(Animation):
    """Base: keeps the puppet's updater running and avoids copying it."""

    def __init__(self, puppet: Puppet, **kwargs):
        kwargs.setdefault("suspend_mobject_updating", False)
        super().__init__(puppet, **kwargs)
        self.puppet = puppet

    def create_starting_mobject(self) -> Mobject:
        return Mobject()

    def interpolate_mobject(self, alpha: float) -> None:
        self.apply(self.rate_func(alpha))
        self.puppet.render()

    def apply(self, alpha: float) -> None:  # pragma: no cover - abstract
        raise NotImplementedError


class SetPose(_PuppetAnimation):
    """Tween pose controls, e.g. ``SetPose(p, head_tilt=12, brow_left=1)``.

    A ``viseme`` switches at the start of the animation.
    """

    def __init__(self, puppet: Puppet, run_time: float = 0.5, rate_func=smooth, **values):
        bad = set(values) - set(Pose.numeric_fields()) - {"viseme"}
        if bad:
            raise TypeError(f"unknown pose fields: {sorted(bad)}")
        self.values = values
        super().__init__(puppet, run_time=run_time, rate_func=rate_func)

    def begin(self):
        self.start = {k: getattr(self.puppet.pose, k) for k in self.values if k != "viseme"}
        if "viseme" in self.values:
            self.puppet.pose.viseme = self.values["viseme"]
        super().begin()

    def apply(self, a):
        for k, v0 in self.start.items():
            setattr(self.puppet.pose, k, v0 + (self.values[k] - v0) * a)


class Reach(_PuppetAnimation):
    """Move a limb's end (hand, foot) to ``target`` with inverse kinematics.

    The limb stays pinned there afterwards; use :class:`ReleaseLimb` (or
    ``puppet.release(limb)``) to let it go.
    ``target`` may be a point or a mobject (its centre is used).
    """

    def __init__(self, puppet: Puppet, limb: str, target, path_arc: float = 0.0,
                 run_time: float = 1.0, rate_func=smooth, **kwargs):
        if limb not in puppet.limbs:
            raise KeyError(f"no limb {limb!r}; puppet has {sorted(puppet.limbs)}")
        self.limb = limb
        self.target = target
        self.path_arc = path_arc
        super().__init__(puppet, run_time=run_time, rate_func=rate_func, **kwargs)

    def _target_point(self):
        t = self.target
        return np.asarray(t.get_center() if isinstance(t, Mobject) else t, float)

    def begin(self):
        self.start_point = self.puppet.limb_end(self.limb)
        self.end_point = self._target_point()
        if len(self.end_point) == 2:
            self.end_point = np.append(self.end_point, 0.0)
        self.path = path_along_arc(self.path_arc)
        super().begin()

    def apply(self, a):
        p = self.path(self.start_point[None], self.end_point[None], a)[0]
        self.puppet.limb_targets[self.limb] = p


class ReleaseLimb(Reach):
    """Animate a limb back to its rest pose, then unpin it."""

    def __init__(self, puppet: Puppet, limb: str, **kwargs):
        super().__init__(puppet, limb, None, **kwargs)

    def _target_point(self):
        return self.puppet.limb_rest_end(self.limb)

    def finish(self):
        super().finish()
        self.puppet.release(self.limb)


class Perform(_PuppetAnimation):
    """Play lipsync and/or motion tracks as an ordinary animation.

    The run time defaults to the tracks' length. (For background playback
    while other animations run, use :meth:`Puppet.perform` instead.)

    It plays a take exactly as :meth:`Puppet.perform` does: with the puppet's
    strength and limits, tracked arms, dragged limbs and triggers. It plays on
    top of a background ``perform()``, and on top of the puppet's own pose
    (``SetPose``), which comes back when it ends. ``motion`` can be a list of
    takes recorded separately.
    """

    def __init__(self, puppet: Puppet, lipsync: VisemeTrack | None = None,
                 motion: MotionTrack | None = None, run_time: float | None = None, **kwargs):
        if isinstance(motion, (list, tuple)):
            motion = MotionTrack.layered(*motion)
        self.lipsync, self.motion = lipsync, motion
        self.duration = max(lipsync.duration if lipsync else 0, motion.duration if motion else 0)
        super().__init__(puppet, run_time=run_time or self.duration or 1.0, rate_func=linear, **kwargs)

    def begin(self):
        from .puppet import _Performance
        self.clip = _Performance(self.lipsync, self.motion, self.puppet.time, self.duration, False)
        self.puppet._clip = self.clip
        super().begin()

    def apply(self, a):
        # tracks play at their own speed; a longer run_time holds the last frame
        t = min(a * self.run_time, self.duration)
        self.clip.start = self.puppet.time - t
        self.puppet._clip = self.clip

    def finish(self):
        super().finish()
        if self.puppet._clip is self.clip:
            self.puppet._clip = None
        if not self.puppet._playing():
            self.puppet._perf_limbs, self.puppet._perf_swaps, self.puppet._perf_arms = {}, {}, {}
        self.puppet.render()
