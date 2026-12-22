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
