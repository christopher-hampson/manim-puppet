"""manim-puppet: Character Animator-style puppets for Manim.

    from manim import *
    from manim_puppet import *
"""

# Group opacity: FadeIn/FadeOut and set_opacity fade a puppet (any group) as
# one picture, so its overlapping parts and hidden layers never show through.
# Importing it patches Manim; MANIM_GROUP_OPACITY=0 leaves Manim as it is.
from . import group_opacity
from .animations import Perform, ReleaseLimb, Reach, SetPose
from . import ik
from .lipsync import lipsync, lipsync_cached
from .naming import VISEMES
from .puppet import Limb, Puppet
from .svg_gradients import disable_svg_gradients, enable_svg_gradients
from .tracks import MotionTrack, Pose, VisemeTrack

__all__ = ["Puppet", "Limb", "Pose", "VisemeTrack", "MotionTrack", "VISEMES",
           "SetPose", "Reach", "ReleaseLimb", "Perform", "lipsync", "lipsync_cached",
           "enable_svg_gradients", "disable_svg_gradients"]
__version__ = "0.1.0"
