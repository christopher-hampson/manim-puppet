"""The Perform animation plays a take exactly as Puppet.perform does."""

from pathlib import Path

import numpy as np
import pytest

from manim_puppet import MotionTrack, Puppet, VisemeTrack
from manim_puppet.animations import Perform

SAM = Path(__file__).parents[1] / "examples" / "assets" / "sam.pupp"


@pytest.fixture
def sam():
    p = Puppet(SAM, strength={"head_x": 0.5, "arms": 0.5}, limits={"head_tilt": 5, "head_x": None})
    p.auto_blink(False)
    return p


def _take(p):
    swap = sorted(p.swap_sets)[0]
    return MotionTrack([0, 1, 2], {
        "head_x": [0, 0.4, 0.4], "head_tilt": [0, 20, 20],
        "arm.screen_left.x": [-0.4, -0.6, -0.6], "arm.screen_left.y": [0.2, 0.5, 0.5],
        "arm.screen_left.on": [1, 1, 1],
        f"swap.{swap}": [0, 1, 1],
    }), swap


def _state(p):
    p.render()
    pose = p.effective_pose()
    return (pose.head_x, pose.head_tilt, pose.viseme,
            {k: tuple(np.round(v[0], 4)) for k, v in p._perf_arms.items()},
            dict(p._perf_swaps), np.round(p.get_center(), 4).tolist())


def _via_perform(p, motion, lipsync, t):
    p.perform(lipsync=lipsync, motion=motion)
    p._performance.start = p.time - t
    return _state(p)


def _via_animation(p, motion, lipsync, t):
    anim = Perform(p, lipsync=lipsync, motion=motion)
    anim.begin()
    anim.interpolate(t / anim.run_time)
    return anim, _state(p)


def test_perform_animation_matches_perform(sam):
    motion, swap = _take(sam)
    lips = VisemeTrack([(0.0, "Neutral"), (0.8, "Aa"), (1.6, "M")])
    expected = _via_perform(sam, motion, lips, 1.2)
    sam.stop()
    anim, got = _via_animation(sam, motion, lips, 1.2)
    assert got[:3] == expected[:3]
    assert got[0] == pytest.approx(0.2)            # strength 0.5
    assert got[1] == pytest.approx(5)              # limit
    assert got[2] == "Aa"
    assert got[3] == expected[3] and got[3]        # the tracked arm moves
    assert got[4] == expected[4] and got[4]        # and the trigger shows
    anim.finish()


def test_perform_animation_restores_the_pose(sam):
    motion, _ = _take(sam)
    sam.set_pose(head_turn=0.3)
    anim, _ = _via_animation(sam, motion, None, 1.5)
    anim.finish()
    pose = sam.effective_pose()
    assert pose.head_turn == pytest.approx(0.3) and pose.head_x == 0
    assert sam._perf_arms == {} and sam._perf_swaps == {} and sam._clip is None


def test_perform_animation_on_top_of_a_background_performance(sam):
    motion, _ = _take(sam)
    lips = VisemeTrack([(0.0, "Oh")], duration=5)
    sam.perform(lipsync=lips)                                # background lip sync
    anim, (head_x, _, viseme, arms, *_ ) = _via_animation(sam, motion, None, 1.0)
    assert viseme == "Oh" and head_x == pytest.approx(0.2) and arms
    anim.finish()
    assert sam._performance is not None and sam.effective_pose().viseme == "Oh"


def test_perform_animation_takes_a_list(sam):
    face = MotionTrack([0, 1], {"head_x": [0, 0.4]})
    arms = MotionTrack([0, 1], {"arm.screen_left.x": [-0.5, -0.5], "arm.screen_left.y": [0, 0],
                                "arm.screen_left.on": [1, 1]})
    anim, (head_x, _, _, arms_now, *_) = _via_animation(sam, [face, arms], None, 1.0)
    assert head_x == pytest.approx(0.2) and arms_now
    anim.finish()


def test_longer_run_time_holds_the_last_frame(sam):
    motion = MotionTrack([0, 1], {"head_x": [0, 0.4]})
    anim = Perform(sam, motion=motion, run_time=3)
    anim.begin()
    anim.interpolate(0.9)
    assert sam.effective_pose().head_x == pytest.approx(0.2)
    anim.finish()
