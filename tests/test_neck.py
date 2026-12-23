"""The head stays on the neck: body poses carry the head, and the neck bends to meet it."""

import numpy as np
import pytest

from manim_puppet import Puppet

# Head and Body side by side (not nested), with the neck drawn as part of the
# body, as Character Animator puppets often are. SVG y runs down.
FIGURE = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 200">
<g id="Body">
  <rect id="Torso" x="20" y="100" width="60" height="100" fill="#a87"/>
  <rect id="Neck" x="42" y="70" width="16" height="35" fill="#fc9"/>
</g>
<g id="Head"><circle cx="50" cy="45" r="35" fill="#fc9"/></g>
</svg>"""


@pytest.fixture
def figure(tmp_path):
    svg = tmp_path / "figure.svg"
    svg.write_text(FIGURE)
    p = Puppet(svg, breathing=False, limits={"head_x": None, "head_tilt": None, "body_tilt": None})
    p.auto_blink(False)
    return p


def _shape(p, name):
    inside = set(p.tree.descendants(p.find(name)))
    return next(m for m in p._leaves if m._pp_owner in inside)


def _neck_top(p):
    """Where the top centre of the neck is drawn, and where the head would put that point."""
    neck = _shape(p, "Neck")
    rest = neck._pp_rest[:, :2]
    i = np.argsort(-rest[:, 1])[:2]                       # the two top corners
    drawn = neck.points[i, :2].mean(axis=0)
    r = np.r_[rest[i].mean(axis=0), 1.0]
    on_head = (p.placement() @ p._last_world[p.roles["head"]] @ r)[:2]
    return drawn, on_head


def _neck_bottom(p):
    neck = _shape(p, "Neck")
    rest = neck._pp_rest[:, :2]
    i = np.argsort(rest[:, 1])[:2]
    drawn = neck.points[i, :2]
    on_body = (p.placement() @ p._last_world[p.roles["body"]] @ np.c_[rest[i], np.ones(2)].T)[:2].T
    return drawn, on_body


def test_body_pose_carries_the_head(figure):
    p = figure
    p.set_pose(body_tilt=12, body_x=0.2)
    assert np.allclose(p._last_world[p.roles["head"]], p._last_world[p.roles["body"]])
    drawn, on_head = _neck_top(p)
    assert np.allclose(drawn, on_head, atol=1e-6)


@pytest.mark.parametrize("pose", [dict(head_x=0.15), dict(head_tilt=25),
                                  dict(head_x=-0.1, head_tilt=-15, body_tilt=8)])
def test_neck_bends_to_meet_the_head(figure, pose):
    p = figure
    p.set_pose(**pose)
    drawn, on_head = _neck_top(p)
    assert np.allclose(drawn, on_head, atol=1e-6)          # the top goes with the head
    drawn, on_body = _neck_bottom(p)
    assert np.allclose(drawn, on_body, atol=1e-6)          # the bottom stays on the body
    # and without the fix the top would have been left behind
    assert np.linalg.norm(_neck_top(p)[1] - on_body.mean(axis=0)) > 0


def test_neck_can_be_turned_off(tmp_path):
    svg = tmp_path / "figure.svg"
    svg.write_text(FIGURE)
    (tmp_path / "figure.toml").write_text('svg = "figure.svg"\n[body]\nneck = 0\n')
    p = Puppet(tmp_path / "figure.toml", breathing=False, limits={"head_x": None})
    assert p._neck == []


# The same figure with a chest that follows the head and leans from the hips.
LEANING = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 200">
<g id="Body"><g id="Chest">
  <rect id="Torso" x="20" y="100" width="60" height="100" fill="#a87"/>
  <rect id="Neck" x="42" y="70" width="16" height="35" fill="#fc9"/>
</g></g>
<g id="Head"><circle cx="50" cy="45" r="35" fill="#fc9"/></g>
</svg>"""


@pytest.fixture
def leaning(tmp_path):
    (tmp_path / "figure.svg").write_text(LEANING)
    (tmp_path / "figure.toml").write_text('svg = "figure.svg"\n[breathe]\nlayer = "Chest"\n')
    p = Puppet(tmp_path / "figure.toml", breathing=False,
               limits={"head_x": None, "head_y": None, "head_tilt": None})
    p.auto_blink(False)
    assert p._neck and p._body_keys
    return p


def _gap(p):
    """How far the head's pivot is from where the shoulders hold it, in head heights."""
    piv = p.pivot(p.roles["head"])[:2]
    on_head = (p._last_world[p.roles["head"]] @ np.r_[piv, 1.0])[:2]
    held = p._sway_points(piv[None])[0]
    return np.linalg.norm(on_head - held) / p.head_size


def test_head_rides_the_shoulders_as_they_lean(leaning):
    p = leaning
    p.set_body(follow=0, follow_tilt=0.4, lag=0, neck_stretch=0)
    p.set_pose(head_tilt=20)
    piv = p.pivot(p.roles["head"])[:2]
    assert np.linalg.norm(p._sway_points(piv[None])[0] - piv) > 0.05 * p.head_size   # the shoulders swung
    assert _gap(p) < 1e-9                                                            # and the head came along


def test_neck_stretch_limits_how_far_the_head_gets(leaning):
    p = leaning
    p.set_body(follow=0.45, lag=0, neck_stretch=0)
    p.set_pose(head_x=0.5)
    assert 0.27 < _gap(p) < 0.3          # unlimited: about the part the body does not follow (0.55 x 0.5)
    p.set_body(neck_stretch=0.05)
    assert 0.04 < _gap(p) <= 0.05                         # eased up to the limit
    drawn, on_head = _neck_top(p)
    assert np.allclose(drawn, on_head, atol=1e-6)         # and the neck still meets the head


def test_small_head_moves_are_not_limited(leaning):
    p = leaning
    p.set_body(follow=0, lag=0, neck_stretch=0.05)
    p.set_pose(head_x=0.02, head_y=-0.01)
    assert _gap(p) == pytest.approx(np.hypot(0.02, 0.01))
