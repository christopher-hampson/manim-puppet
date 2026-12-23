"""Sam, the example avatar: every standard layer is recognised and animates."""

from pathlib import Path

import numpy as np
import pytest

from manim_puppet import Puppet

SAM = Path(__file__).parents[1] / "examples" / "assets" / "sam.pupp"


@pytest.fixture(scope="module")
def sam():
    return Puppet(SAM, breathing=False)


def _visible(p, name):
    return any(max(m.get_fill_opacities(), default=0) > 0 for m in p.layer(name))


def test_rig(sam):
    assert {"left_arm", "right_arm"} <= set(sam.limbs)
    assert len(sam.mouths) == 3
    assert {"Neutral", "Aa", "D", "Ee", "F", "L", "M", "Oh", "R", "S", "Uh", "W-Oo",
            "Smile", "Surprised"} <= set(sam.visemes)
    assert {"leftprofile", "frontal", "rightprofile"} <= set(sam.views)
    assert sam._breath and {"Jacket", "Lapel"} <= {sam.nodes[k].name for k in sam._breath["layers"]}


def test_views_and_visemes(sam):
    p = sam.copy()
    assert _visible(p, "Frontal") and not _visible(p, "Left Profile")
    p.set_pose(head_turn=-1)
    assert _visible(p, "Left Profile") and not _visible(p, "Frontal")
    p.set_pose(head_turn=1)
    assert _visible(p, "Right Profile")
    p.set_pose(head_turn=0, viseme="Oh")
    frontal_mouth = next(iter(p.mouths))
    shown = [c for c in p.nodes[frontal_mouth].children
             if p.nodes[c].name == "Oh" and any(max(m.get_fill_opacities(), default=0) > 0
                                                for m in p.tree.mobjects_of(c))]
    assert shown


def test_point_follows_the_arm(sam):
    p = sam.copy()
    p.set_swap("Right Hand", "Point")
    target = p.limb_rest_end("right_arm") + np.array([-1.0, 1.5, 0])
    p.pin("right_arm", target)
    assert np.linalg.norm(p.limb_end("right_arm") - target) < 0.05
