"""Arm tracking: pose landmarks -> arm.* channels -> puppet arms."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from manim_puppet import MotionTrack, Puppet
from manim_puppet.mocap import ARM_CHANNELS, ArmSolver

SAM = Path(__file__).parents[1] / "examples" / "assets" / "sam.pupp"
W, H = 1000, 1000


@pytest.fixture(scope="module")
def sam():
    return Puppet(SAM, breathing=False)


def _landmarks(joints: dict[int, tuple[float, float]], visibility=1.0):
    """33 pose landmarks in normalised image coordinates (y down)."""
    lm = [SimpleNamespace(x=0.5, y=0.5, visibility=visibility) for _ in range(33)]
    for i, (x, y) in joints.items():
        lm[i] = SimpleNamespace(x=x / W, y=y / H, visibility=visibility)
    return lm


# Performer's left arm (11, 13, 15) shows on the image's right; arm length 200 px.
STRAIGHT_OUT = {11: (550, 400), 13: (650, 400), 15: (750, 400),   # stretched sideways
                12: (450, 400), 14: (450, 500), 16: (450, 600)}   # hanging down


def test_solver_normalises_by_arm_length():
    solver = ArmSolver(mirror=False)
    v = solver.solve(ArmSolver.measure(_landmarks(STRAIGHT_OUT), W, H))
    assert set(v) == set(ARM_CHANNELS)
    # screen_right: the performer's left arm, straight out to the right.
    assert v["arm.screen_right.x"] == pytest.approx(1.0)
    assert v["arm.screen_right.y"] == pytest.approx(0.0)
    assert v["arm.screen_right.ex"] == pytest.approx(0.5)
    # screen_left hangs down: y is up, so negative.
    assert v["arm.screen_left.x"] == pytest.approx(0.0)
    assert v["arm.screen_left.y"] == pytest.approx(-1.0)
    assert v["arm.screen_left.on"] == v["arm.screen_right.on"] == 1.0


def test_solver_keeps_longest_arm_length():
    solver = ArmSolver(mirror=False)
    solver.solve(ArmSolver.measure(_landmarks(STRAIGHT_OUT), W, H))
    bent = {**STRAIGHT_OUT, 15: (650, 300)}                 # forearm up: wrist 141 px away
    v = solver.solve(ArmSolver.measure(_landmarks(bent), W, H))
    assert v["arm.screen_right.x"] == pytest.approx(0.5)
    assert v["arm.screen_right.y"] == pytest.approx(0.5)
    short = {**STRAIGHT_OUT, 13: (600, 400), 15: (650, 400)}  # pointing at the camera: looks short
    assert solver.solve(ArmSolver.measure(_landmarks(short), W, H))["arm.screen_right.x"] \
        == pytest.approx(0.5)
    solver.reset_calibration()                              # forgets the 200 px arm
    v = solver.solve(ArmSolver.measure(_landmarks(short), W, H))
    assert v["arm.screen_right.x"] == pytest.approx(100 / 110)  # floor: 1.1 x shoulder width


def test_solver_mirror_swaps_sides():
    v = ArmSolver(mirror=True).solve(ArmSolver.measure(_landmarks(STRAIGHT_OUT), W, H))
    # Mirrored, the stretched arm shows on screen-left and points left.
    assert v["arm.screen_left.x"] == pytest.approx(-1.0)
    assert v["arm.screen_right.y"] == pytest.approx(-1.0)


def test_solver_visibility_and_no_pose():
    v = ArmSolver().solve(ArmSolver.measure(_landmarks(STRAIGHT_OUT, visibility=0.2), W, H))
    assert v["arm.screen_left.on"] == v["arm.screen_right.on"] == 0.0
    assert ArmSolver().solve([]) == {"arm.screen_left.on": 0.0, "arm.screen_right.on": 0.0}


def _shoulder_and_length(p, limb):
    lb = p.limbs[limb]
    return np.asarray(lb.rest_joints[0], float), p._arm_length(lb)


def _end_rest(p, limb):
    return p.to_rest(p.limb_end(limb))[:2]


def _live_shoulder(p, limb):
    """Where the shoulder is now: it lifts as the arm rises, and reach is measured from it."""
    return np.asarray(p._solutions[limb][0][0], float)


def test_puppet_arm_sides(sam):
    sides = sam.arm_sides()
    assert set(sides) == {"screen_left", "screen_right"}
    assert set(sides.values()) == {"left_arm", "right_arm"}
    left = sam.limbs[sides["screen_left"]].rest_joints[0][0]
    right = sam.limbs[sides["screen_right"]].rest_joints[0][0]
    assert left < right


def test_track_arms_reaches_target(sam):
    p = sam.copy()
    limb = p.arm_sides()["screen_left"]
    shoulder, L = _shoulder_and_length(p, limb)
    p.track_arms({"arm.screen_left.x": -0.6, "arm.screen_left.y": 0.3,
                  "arm.screen_left.ex": -0.4, "arm.screen_left.ey": -0.1,
                  "arm.screen_left.on": 1.0})
    end = _end_rest(p, limb)
    assert np.allclose(end, _live_shoulder(p, limb) + np.array([-0.6, 0.3]) * L, atol=0.02 * L)
    assert np.linalg.norm(_live_shoulder(p, limb) - shoulder) < 0.1 * L
    other = p.arm_sides()["screen_right"]
    assert other not in p.all_limb_targets()                # its "on" flag is missing

    p.track_arms(None)
    p.render()
    assert not p.all_limb_targets()


def test_elbow_side_follows_performer(sam):
    p = sam.copy()
    limb = p.arm_sides()["screen_left"]
    shoulder, L = _shoulder_and_length(p, limb)
    wrist = (0.0, -0.6)                                     # forearm folded, elbow out
    sides = {}
    for name, ex in (("out", -0.4), ("in", 0.4)):
        p.track_arms({"arm.screen_left.x": wrist[0], "arm.screen_left.y": wrist[1],
                      "arm.screen_left.ex": ex, "arm.screen_left.ey": -0.3,
                      "arm.screen_left.on": 1.0})
        p.render()
        elbow = p._solutions[limb][0][1][:2]
        sides[name] = np.sign(elbow[0] - shoulder[0])
    assert sides["out"] == -1 and sides["in"] == 1


def test_strength_and_pins(sam):
    p = sam.copy()
    limb = p.arm_sides()["screen_right"]
    rest = _end_rest(p, limb)
    values = {"arm.screen_right.x": 0.7, "arm.screen_right.y": 0.5,
              "arm.screen_right.ex": 0.5, "arm.screen_right.ey": 0.0, "arm.screen_right.on": 1.0}
    p.set_strength(arms=0).track_arms(values).render()
    assert np.allclose(_end_rest(p, limb), rest, atol=0.02)  # rest pose (reach capped at 99.9%)

    p.set_strength(arms=1).render()
    assert not np.allclose(_end_rest(p, limb), rest, atol=1e-2)
    target = p.limb_rest_end(limb) + np.array([0.1, 0.2, 0.0])
    p.pin(limb, target)
    assert np.allclose(p.limb_end(limb), target, atol=1e-2)


def test_recorded_arm_channels_play(sam):
    p = sam.copy()
    limb = p.arm_sides()["screen_left"]
    _, L = _shoulder_and_length(p, limb)
    t = [0.0, 1.0, 2.0]
    take = MotionTrack(t, {"arm.screen_left.x": [-0.2, -0.8, -0.8],
                           "arm.screen_left.y": [-0.5, 0.0, 0.0],
                           "arm.screen_left.ex": [-0.2, -0.4, -0.4],
                           "arm.screen_left.ey": [-0.3, 0.0, 0.0],
                           "arm.screen_left.on": [1.0, 1.0, 0.0]})
    p.perform(motion=take)
    p.update(1.0)
    end = _end_rest(p, limb)
    assert np.allclose(end, _live_shoulder(p, limb) + np.array([-0.8, 0.0]) * L, atol=0.02 * L)
    p.update(1.5)                                           # "on" drops: back to rest
    assert limb not in p.all_limb_targets()


def test_studio_saves_arm_channels(tmp_path):
    pytest.importorskip("PIL")
    from manim_puppet.studio import Studio

    s = Studio(SAM, camera=None, microphone=False, takes=tmp_path, size=160,
               history_cache=tmp_path / "undo")
    try:
        rows = [{"t": 0.1 * i, "head_turn": 0.0, "arm.screen_left.x": -0.5,
                 "arm.screen_left.on": 1.0} for i in range(5)]
        rows[2].pop("arm.screen_left.x")                     # a dropout holds the last value
        s._save_take(rows, None, None)
        saved = list(tmp_path.glob("*.motion.json"))
        assert len(saved) == 1
        take = MotionTrack.load(saved[0])
        assert np.allclose(take.channels["arm.screen_left.x"], -0.5)
    finally:
        s.close()
