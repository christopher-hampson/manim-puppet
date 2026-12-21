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
    """

    def __init__(self, puppet: Puppet, lipsync: VisemeTrack | None = None,
                 motion: MotionTrack | None = None, run_time: float | None = None, **kwargs):
        if isinstance(motion, (list, tuple)):
            motion = MotionTrack.layered(*motion)
        self.lipsync, self.motion = lipsync, motion
        dur = max(lipsync.duration if lipsync else 0, motion.duration if motion else 0)
        super().__init__(puppet, run_time=run_time or dur or 1.0, rate_func=linear, **kwargs)

    def begin(self):
        self.base = self.puppet.pose.copy()
        super().begin()

    def apply(self, a):
        t = a * self.run_time
        pose = self.base.copy()
        if self.motion is not None:
            pose.update(self.motion.sample(t, only=Pose.numeric_fields()))
        if self.lipsync is not None:
            pose.viseme = self.lipsync.at(t)
        self.puppet.pose = pose

    def finish(self):
        super().finish()
        self.puppet.pose = self.base
        self.puppet.render()
