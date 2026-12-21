"""Dangle physics: chains that swing, trail and settle."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from manim_puppet import Puppet
from manim_puppet.dangle import DangleChain, DangleSettings

ASSETS = Path(__file__).parents[1] / "examples" / "assets"
OLLIE = ASSETS / "ollie.pupp"
SAM = ASSETS / "sam.pupp"
STRAIGHT = np.array([[0, 0], [0, -1], [0, -2], [0, -3]], float)


def _moved(x):
    F = np.eye(3)
    F[0, 2] = x
    return F


def test_chain_hangs_trails_and_settles():
    c = DangleChain(STRAIGHT, DangleSettings(), scale=1.0)
    c.reset(np.eye(3))
    assert np.allclose(c.pos, STRAIGHT, atol=1e-6)      # a straight chain hangs as drawn
    t = 0.0
    tips = []
    for i in range(150):                                 # the root slides 1 unit over 0.5 s
        t += 1 / 30
        tips.append(c.step(1 / 30, _moved(min(1.0, t / 0.5)), t)[-1, 0])
    assert tips[10] < 0.8                                # the tip lags behind...
    assert max(tips) > 1.05                              # ...overshoots...
    assert abs(tips[-1] - 1.0) < 0.03                    # ...and settles under the root
    seg = np.linalg.norm(np.diff(c.pos, axis=0), axis=1)
    assert np.allclose(seg, 1.0, atol=1e-6)              # never stretches


def test_bend_limit_stops_folding():
    c = DangleChain(STRAIGHT, DangleSettings(max_bend=30, stiffness=5, damping=1), scale=1.0)
    c.reset(np.eye(3))
    t = 0.0
    worst = 0.0
    for i in range(60):                                  # yank the root sideways and back
        t += 1 / 30
        c.step(1 / 30, _moved(2.0 * np.sin(8 * t)), t)
        d = np.diff(c.pos, axis=0)
        ang = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
        bends = (np.diff(ang) + 180) % 360 - 180
        worst = max(worst, np.abs(bends).max())
    assert worst <= 30.5


def test_wind_and_disabled():
    windy = DangleChain(STRAIGHT, DangleSettings(wind=3, gusts=0, stiffness=10), scale=1.0)
    calm = DangleChain(STRAIGHT, DangleSettings(wind=3, enabled=False), scale=1.0)
    t = 0.0
    for i in range(90):
        t += 1 / 30
        windy.step(1 / 30, np.eye(3), t)
        calm.step(1 / 30, np.eye(3), t)
    assert windy.pos[-1, 0] > 0.1                        # blown to screen-right
    assert np.allclose(calm.pos, STRAIGHT)
    with pytest.raises(KeyError):
        DangleSettings().update(bounce=1)


@pytest.fixture(scope="module")
def ollie():
    return Puppet(OLLIE, breathing=False)


def _deviation(p, name):
    c, lb = p.dangles[name], p.limbs[name]
    F = p._last_world[lb.parent]
    return float(np.abs(c.pos - (c.rest @ F[:2, :2].T + F[:2, 2])).max())


def test_puppet_tentacles_trail(ollie):
    p = ollie.copy()
    assert set(p.dangles) == {f"{s}_{i}" for s in ("front", "back") for i in range(1, 5)}
    for _ in range(30):
        p.update(1 / 30)
    idle = _deviation(p, "front_2")
    assert idle < 0.3                                     # drifting near the drawn shape
    trail = 0.0
    for i in range(12):                                   # swim up quickly
        p.set_pose(body_y=0.6 * (i + 1) / 12)
        p.update(1 / 30)
        trail = max(trail, _deviation(p, "front_2"))
    assert trail > idle + 0.1                             # trailing
    for _ in range(150):
        p.update(1 / 30)
    assert _deviation(p, "front_2") < 0.3                 # back to drifting


def test_reach_then_dangle_again(ollie):
    p = ollie.copy()
    p.update(1 / 30)
    target = p.limb_end("front_1") + np.array([-0.8, 0.8, 0])
    p.pin("front_1", target)
    p.update(1 / 30)
    assert np.allclose(p.limb_end("front_1"), target, atol=0.05)   # IK holds it
    held = p.limb_end("front_1").copy()
    p.release("front_1")
    p.update(1 / 30)
    assert np.linalg.norm(p.limb_end("front_1") - held) < 0.3      # no jump on letting go
    for _ in range(120):
        p.update(1 / 30)
    assert _deviation(p, "front_1") < 0.3


def test_dangle_api_and_determinism(ollie):
    a, b = ollie.copy(), ollie.copy()
    a.dangle("back_2", wind=2.0)
    b.dangle("back_2", wind=2.0)
    for _ in range(20):
        a.update(1 / 30)
        b.update(1 / 30)
    assert np.allclose(a.dangles["back_2"].pos, b.dangles["back_2"].pos)
    a.dangle("back_2", enabled=False).update(1 / 30)
    assert _deviation(a, "back_2") < 1e-6 or "back_2" not in a._solutions
    with pytest.raises(KeyError):
        a.dangle("no_such_limb")


def test_dangle_from_config(tmp_path):
    bundle = tmp_path / "Sam.pupp"
    shutil.copytree(SAM, bundle)
    toml = bundle / "puppet.toml"
    toml.write_text(toml.read_text() + '\n[dangle.lapel]\nsegments = ["Lapel"]\ngravity = 8\n')
    p = Puppet(bundle, breathing=False)
    assert "lapel" in p.dangles and p.dangles["lapel"].settings.gravity == 8
    p.update(1 / 30)
    assert "lapel" in p._solutions

    toml.write_text(toml.read_text() + '\n[dangle.left_arm]\nbounce = 2\n')
    with pytest.raises(ValueError, match="unknown settings"):
        Puppet(bundle)
