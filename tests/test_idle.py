"""Idle motion: small, repeatable, mocap-like movement."""

from pathlib import Path

import numpy as np
import pytest

from manim_puppet import MotionTrack, Puppet
from manim_puppet.idle import CHANNELS, IdleMotion, IdleSettings

SAM = Path(__file__).parents[1] / "examples" / "assets" / "sam.pupp"


def _series(p, names, seconds=10, fps=30, start=0.0):
    out = []
    for i in range(int(seconds * fps)):
        p.time = start + i / fps
        pose = p.effective_pose()
        out.append([getattr(pose, n) for n in names])
    return np.array(out)


def test_off_by_default():
    p = Puppet(SAM)
    assert not p.idle_settings["on"]
    v = _series(p, ["head_tilt", "gaze_x"], seconds=2)
    assert np.all(v == 0)


def test_small_smooth_and_repeatable():
    a = IdleMotion(IdleSettings(seed=3))
    b = IdleMotion(IdleSettings(seed=3))
    t = np.arange(0, 20, 1 / 30)
    va = np.array([[a.offsets(x)[k] for k in CHANNELS] for x in t])
    vb = np.array([[b.offsets(x)[k] for k in CHANNELS] for x in t[::-1]])[::-1]   # any order
    assert np.allclose(va, vb)
    rms = va.std(axis=0)
    for i, k in enumerate(CHANNELS):
        assert 0.4 * CHANNELS[k] < rms[i] < 2.0 * CHANNELS[k], k
    # mostly slow: frame-to-frame steps are small next to the range covered
    steps = np.abs(np.diff(va, axis=0)).mean(axis=0)
    assert np.all(steps < 0.15 * (va.max(axis=0) - va.min(axis=0)))
    c = IdleMotion(IdleSettings(seed=4))
    assert not np.isclose(c.offsets(5.0)["head_tilt"], a.offsets(5.0)["head_tilt"])


def test_saccades_hold_then_hop():
    m = IdleMotion(IdleSettings(gaze=0.2, fixation=1.0))
    t = np.arange(0, 30, 1 / 100)
    g = np.array([m.gaze_at(x) for x in t])
    moving = np.linalg.norm(np.diff(g, axis=0), axis=1) > 1e-6
    assert 0.02 < moving.mean() < 0.15             # still most of the time
    hops = np.sum(np.diff(moving.astype(int)) == 1)
    assert 15 <= hops <= 50                         # about one per fixation
    assert np.abs(g).max() < 0.4


def test_kwarg_method_and_settings():
    p = Puppet(SAM, idle={"amount": 0.5, "seed": 2})
    assert p.idle_settings["amount"] == 0.5 and p.idle_settings["on"]
    small = _series(p, ["head_tilt"]).std()
    p.idle(amount=1.0)
    big = _series(p, ["head_tilt"]).std()          # the same moments, at twice the amount
    assert big == pytest.approx(2 * small, rel=0.05)
    with pytest.raises(KeyError, match="unknown idle settings"):
        p.idle(wobble=1)


def test_eases_out_and_in():
    p = Puppet(SAM, idle=True)
    p.time = 5.0
    p.idle(False)
    assert not p.idle_settings["on"]
    p.time = 5.0 + p.IDLE_FADE / 2
    assert 0 < p._idle_weight() < 1                # easing, no jump
    p.time = 5.0 + p.IDLE_FADE + 0.01
    assert p._idle_weight() == 0
    assert np.all(_series(p, ["head_tilt", "gaze_x"], seconds=1, start=p.time) == 0)
    p.idle()
    assert p._idle_weight() == 0                   # starts from where it was


def test_takes_drive_their_own_channels():
    p = Puppet(SAM, idle=True, limits={"head_tilt": None})
    take = MotionTrack([0, 10], {"head_tilt": [5, 5]})
    p.perform(motion=take)
    v = _series(p, ["head_tilt", "gaze_x"], seconds=3)
    assert np.allclose(v[:, 0], 5.0 * p.strength.get("head_tilt", 1.0))   # the take, untouched
    assert v[:, 1].std() > 0                                               # the rest still lives


def test_from_puppet_toml(tmp_path):
    import shutil
    b = tmp_path / "Sam.pupp"
    shutil.copytree(SAM, b)
    (b / "puppet.toml").write_text((b / "puppet.toml").read_text() + "\n[idle]\namount = 0.6\nspeed = 1.3\n")
    p = Puppet(b)
    assert p.idle_settings["on"] and p.idle_settings["amount"] == 0.6
    assert not Puppet(b, idle=False).idle_settings["on"]
    assert Puppet(b, idle={"speed": 2}).idle_settings == {**p.idle_settings, "speed": 2.0}
