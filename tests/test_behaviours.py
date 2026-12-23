"""SVG gradients, Illustrator opacity, movement limits/strength, breathing."""

from pathlib import Path

import numpy as np
import pytest

from manim_puppet import MotionTrack, Puppet
from manim_puppet.ch_import import AIParser, to_svg
from manim_puppet.svg_tree import LayeredSVG

EXAMPLES = Path(__file__).parents[1] / "examples"
SAM = EXAMPLES / "assets" / "sam.pupp"

GRADIENT_SVG = """<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
  viewBox="0 0 100 100">
  <defs>
    <linearGradient id="stops"><stop offset="0" stop-color="#ff0000"/>
      <stop offset="1" stop-color="#0000ff"/></linearGradient>
    <linearGradient id="lr" xlink:href="#stops" x1="0" y1="0" x2="1" y2="0"/>
    <radialGradient id="glow" gradientUnits="userSpaceOnUse" cx="10" cy="50" r="80">
      <stop offset="0" stop-color="#000000"/>
      <stop offset="1" stop-color="#000000" stop-opacity="0"/></radialGradient>
  </defs>
  <rect id="box" x="0" y="0" width="40" height="40" fill="url(#lr)"/>
  <rect id="shade" x="50" y="50" width="40" height="40" fill="url(#glow)"/>
</svg>"""


def _pixels(mob, px=200, units=4.0):
    """``mob`` drawn on white, ``units`` across, as an RGB array (any Manim version)."""
    from manim import tempconfig
    from manim_puppet.svg_gradients import PAINTS

    with tempconfig({"pixel_width": px, "pixel_height": px, "frame_width": units,
                     "frame_height": units, "background_color": "#ffffff"}):
        if PAINTS:
            return np.asarray(mob.get_image().convert("RGB"), dtype=float)
        from manim import Camera   # Manim 0.22's get_image() does not import it

        cam = Camera()
        cam.capture_mobject(mob)
        return cam.pixel_array[:, :, :3].astype(float)


def test_svg_gradients_are_drawn(tmp_path):
    f = tmp_path / "g.svg"
    f.write_text(GRADIENT_SVG)
    svg = LayeredSVG(f, height=4)
    svg.move_to([0, 0, 0])
    img = _pixels(svg)                                    # the art spans svg 0..90

    def at(x, y):
        return img[round(y * 200 / 90), round(x * 200 / 90)]

    assert at(1, 20)[0] > 230 and at(1, 20)[2] < 30       # red on the left
    assert at(39, 20)[2] > 230 and at(39, 20)[0] < 30     # blue on the right
    mid = at(20, 20)
    assert 100 < mid[0] < 160 and 100 < mid[2] < 160      # halfway between
    assert abs(at(20, 2)[0] - at(20, 38)[0]) < 6          # nothing changes up and down
    # the radial glow fades away from its centre at svg (10, 50), radius 80
    shade = [at(x, 52)[0] for x in (52, 70, 88)]
    assert shade[0] < shade[1] < shade[2]
    assert 110 < shade[0] < 160 and shade[2] > 240


RADIAL_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
  <defs><radialGradient id="spot" gradientUnits="userSpaceOnUse"
      gradientTransform="matrix(30 0 0 15 50 50)" cx="0" cy="0" r="1">
    <stop offset="0.5" stop-color="#000000"/>
    <stop offset="1" stop-color="#000000" stop-opacity="0"/></radialGradient></defs>
  <rect id="r" x="0" y="0" width="100" height="100" fill="url(#spot)"/>
</svg>"""


def test_radial_gradients_are_painted_exactly(tmp_path):
    """SVG gradients are painted exactly, ellipse transform included."""
    f = tmp_path / "r.svg"
    f.write_text(RADIAL_SVG)
    svg = LayeredSVG(f, height=4)
    svg.move_to([0, 0, 0])
    px = _pixels(svg)[:, :, 0]                            # 2 px per svg unit

    def at(x, y):
        return px[round(2 * y), round(2 * x)]

    assert at(50, 50) < 10 and at(62, 50) < 10           # solid inside half the radius
    assert 90 < at(72, 50) < 170                         # halfway through the fade (x radius 30)
    assert at(50, 61) > 90                               # y radius is only 15
    assert at(85, 50) > 250 and at(5, 5) > 250           # fully transparent outside


def test_gradients_turn_with_their_shape(tmp_path):
    """A rotated shape carries its gradient: the wide ellipse stands upright."""
    from manim import PI

    f = tmp_path / "r.svg"
    f.write_text(RADIAL_SVG)
    svg = LayeredSVG(f, height=4)
    svg.move_to([0, 0, 0]).rotate(PI / 2)
    px = _pixels(svg)[:, :, 0]

    def at(x, y):
        return px[round(2 * y), round(2 * x)]

    assert 90 < at(50, 72) < 170 and 90 < at(50, 28) < 170   # long axis now vertical
    assert at(61, 50) > 90 and at(39, 50) > 90               # short axis horizontal
    assert at(50, 50) < 10


def test_subdivided_shapes_keep_exact_gradients(tmp_path):
    """Mesh layers split curves so they can bend; the gradient stays exact."""
    from manim_puppet.deform import split_counts, subdivide
    from manim_puppet.svg_gradients import resplit_gradient

    f = tmp_path / "r.svg"
    f.write_text(RADIAL_SVG)
    svg = LayeredSVG(f, height=4)
    svg.move_to([0, 0, 0])
    before = _pixels(svg)
    m = svg.nodes["r"].mobjects[0]
    counts = split_counts(m.points, 0.3)
    m.points = subdivide(m.points, 0, counts)
    resplit_gradient(m, lambda ref: subdivide(ref, 0, counts))
    assert len(m.points) > 4 * len(counts)
    assert np.abs(_pixels(svg) - before).max() <= 3


def test_illustrator_radials_use_the_unit_circle():
    """Bm maps the unit gradient; Bg's own origin/length are another frame."""
    text = ("%AI5_BeginGradient: (g)\n(g) 1 2 Bd\n[\n%_0 0 0 1 0 0 0 2 1 6 50 0 Bs\n"
            "%_0 0 0 1 0 0 0 2 0 6 50 100 Bs\nBD\n%AI5_EndGradient\n"
            "%AI5_BeginLayer\n(L) Ln\n0 0 m\n10 0 L\n10 10 L\nBb\n0 0 0 0 Bh\n"
            "1 (g) 0.5 1.2 0 2.2 1 0 0 1 900 -40 1 Bg\n5 0 0 5 5 5 Bm\nf\n"
            "0 BB\nLB\n%AI5_EndLayer--\n")
    from manim_puppet.ch_import import parse_gradients

    svg = to_svg(AIParser(text).parse(), parse_gradients(text))
    assert 'cx="0" cy="0" r="1"' in svg
    assert "matrix(5 -0 0 -5 5 -5)" in svg


def test_illustrator_opacity_is_kept():
    text = ("%AI5_BeginLayer\n(L) Ln\n0 0.2 1 0 0 Xy\n0 0 0 0 0 0 0 Xa\n0 0 m\n10 0 L\n10 10 L\nf\n"
            "%_/ArtDictionary :\n%_/XMLUID : (shadow) ; (AI10_ArtUID) ,\n%_;\n%_\nLB\n%AI5_EndLayer--\n")
    svg = to_svg(AIParser(text).parse(), {})
    assert 'fill-opacity="0.200"' in svg


@pytest.fixture(scope="module")
def sam():
    return Puppet(SAM, breathing=False)


def _head_top(p):
    return max(m.points[:, 1].max() for m in p.layer("+Frontal") if len(m.points))


def test_limits_clamp_every_source(sam):
    p = sam.copy()
    p.set_pose(head_x=1.0, head_y=-1.0, head_tilt=90)
    assert p.effective_pose().head_x == pytest.approx(p.limits["head_x"])
    assert p.effective_pose().head_y == pytest.approx(-p.limits["head_y"])
    assert p.effective_pose().head_tilt == pytest.approx(p.limits["head_tilt"])
    p.set_limits(head_x=None)
    assert p.effective_pose().head_x == pytest.approx(1.0)


def test_strength_scales_takes_only(sam):
    p = sam.copy()
    p.set_limits(head_turn=None)
    take = MotionTrack([0, 10], {"head_turn": [1.0, 1.0]})
    p.set_strength(head_turn=0.5)
    p.perform(motion=take)
    assert p.effective_pose().head_turn == pytest.approx(0.5)
    p.stop()
    p.set_pose(head_turn=1.0)                 # posing by hand is not scaled
    assert p.effective_pose().head_turn == pytest.approx(1.0)


def test_view_threshold(sam):
    p = sam.copy()
    vis = lambda name: any(max(m.get_fill_opacities(), default=0) > 0 for m in p.layer(name))
    p.ranges["view_threshold"] = 0.9
    p.set_pose(head_turn=-0.8)
    assert vis("+Frontal")
    p.set_pose(head_turn=-1.0)
    assert vis("+Left Profile")


def test_breathing_lifts_head_and_scales_chest(sam):
    p = sam.copy()
    assert p._breath and set(p.nodes[k].name for k in p._breath["layers"]) >= {"Jacket", "Lapel"}
    jacket = lambda: np.vstack([m.points for m in p.layer("Jacket") if len(m.points)])
    j0, h0 = jacket(), _head_top(p)
    p.set_pose(breathe=1)
    j1, h1 = jacket(), _head_top(p)
    height = j0[:, 1].max() - j0[:, 1].min()
    assert j1[:, 1].min() == pytest.approx(j0[:, 1].min(), abs=1e-6)       # waist stays put
    assert (j1[:, 1].max() - j1[:, 1].min()) / height == pytest.approx(1 + p.ranges["breathe"], rel=1e-3)
    assert h1 - h0 == pytest.approx(height * p.ranges["breathe"], rel=0.05)  # head rides on top


def test_auto_breathing_cycles():
    p = Puppet(SAM)
    assert p._breathing and p.breath_rate == 13
    period = 60 / p.breath_rate
    values = []
    for t in np.linspace(0, period, 9):
        p.time = t
        values.append(p.effective_pose().breathe)
    assert values[0] == pytest.approx(0, abs=1e-9) and values[4] == pytest.approx(1, abs=1e-3)
    assert values[-1] == pytest.approx(0, abs=1e-6)


def _pts(p, name):
    return np.vstack([m.points[:, :2] for k in p.tree.descendants(name)
                      for m in p.nodes[k].mobjects if len(m.points)])


def test_body_follows_head_and_bends_from_hips():
    p = Puppet(SAM)
    p.clear_updaters()
    p.breathing(False)
    p.set_body(follow=0.5, follow_tilt=0.4, lag=0, shoulder_lift=0)
    p.set_pose()
    rest = _pts(p, "Jacket")
    legs_rest = _pts(p, "Legs")
    p.set_pose(head_x=0.06, head_tilt=12)
    moved = _pts(p, "Jacket")
    d = np.linalg.norm(moved - rest, axis=1)
    low = rest[:, 1] < rest[:, 1].min() + 0.05
    high = rest[:, 1] > rest[:, 1].max() - 0.3
    assert d[low].max() < 1e-3                  # hem pinned at the hips
    assert d[high].mean() > 0.05                # shoulders follow the head
    assert np.allclose(_pts(p, "Legs"), legs_rest)
    # arms ride the shoulders, so the sleeve stays attached
    root_now = p.limb_end("left_arm")
    p.set_body(follow=0, follow_tilt=0)
    assert np.linalg.norm(root_now - p.limb_end("left_arm")) > 0.02


def test_body_lag_trails_then_settles():
    p = Puppet(SAM)
    p.clear_updaters()
    p.breathing(False)
    p.set_body(follow=0.5, follow_tilt=0.4, lag=0.15)
    p.set_pose()
    p.pose.head_tilt = 12                        # like SetPose: no snap
    p._tick(1 / 30)
    early = p._sway[2]
    for _ in range(60):
        p._tick(1 / 30)
    target = np.radians(0.4 * 12)
    assert 0 < early < 0.6 * target
    assert abs(p._sway[2] - target) < 0.02 * target


def test_shoulder_lifts_with_raised_arm():
    p = Puppet(SAM)
    p.clear_updaters()
    p.breathing(False)
    p.set_body(follow=0, follow_tilt=0, follow_turn=0, shoulder_lift=0.08)
    up = p.limb_rest_end("right_arm") + np.array([0, 2.5, 0])
    p.pin("right_arm", up)
    assert "right_arm" in p._lifts and p._lifts["right_arm"][1][1] > 0
    lifted = _pts(p, "Jacket")
    p.set_body(shoulder_lift=0)
    flat = _pts(p, "Jacket")
    assert (lifted[:, 1] - flat[:, 1]).max() > 0.02
    p.pin("right_arm", p.limb_rest_end("right_arm"))
    assert not p._lifts                           # hanging arm: no shrug


def _brow_ends(p, role):
    pts = np.vstack([m.points[:, :2] for k in p._keys(role)[:1]
                     for kk in p.tree.descendants(k) for m in p.nodes[kk].mobjects if len(m.points)])
    left, right = pts[np.argmin(pts[:, 0])], pts[np.argmax(pts[:, 0])]
    return left, right


def test_brow_angle_tilts_inner_ends():
    p = Puppet(SAM, breathing=False)
    p.clear_updaters()
    rl, rr = _brow_ends(p, "right_eyebrow")     # puppet's right brow: screen-left, inner end at +x
    ll, lr = _brow_ends(p, "left_eyebrow")
    p.set_pose(brow_angle_left=1, brow_angle_right=1)       # worried: inner ends up
    wl, wr = _brow_ends(p, "right_eyebrow")
    assert wr[1] - wl[1] > rr[1] - rl[1] + 0.02
    wl2, wr2 = _brow_ends(p, "left_eyebrow")
    assert wl2[1] - wr2[1] > ll[1] - lr[1] + 0.02
    p.set_pose(brow_angle_left=0, brow_angle_right=0, brow_left=-1, brow_right=-1)  # frown tilts too
    fl, fr = _brow_ends(p, "right_eyebrow")
    assert fr[1] - fl[1] < rr[1] - rl[1] - 0.02


def test_hand_swaps():
    p = Puppet(SAM, breathing=False)
    for hand in ("Right Hand", "Left Hand"):
        assert p.swap_options(hand) == ["Open", "Fist", "Point"]
    p.set_swap("Left Hand", "Point")

    def shown(name):
        k = p._swap_key(name)
        return [p.nodes[c].name for c in p.nodes[k].children
                if any(m.get_fill_opacities()[0] > 0 for kk in p.tree.descendants(c)
                       for m in p.nodes[kk].mobjects if len(m.points))]
    assert shown("Left Hand") == ["Point"] and shown("Right Hand") == ["Open"]


def test_mocap_brow_tilt_from_blendshapes():
    from manim_puppet.mocap import FaceSolver
    base = {"nose_x": 0, "nose_y": 0, "face_h": 100, "roll": 0, "yaw": 0, "pitch": 0,
            "brow_l": 0, "brow_r": 0, "tilt_l": 0, "tilt_r": 0, "blink_l": 0, "blink_r": 0,
            "gaze_x": 0, "gaze_y": 0, "jaw": 0, "smile": 0}
    for mirror in (True, False):
        f = FaceSolver(mirror=mirror)
        f.add_calibration(base)
        out = f.solve({**base, "tilt_l": 0.3, "tilt_r": -0.2})   # subject's left worried, right cross
        worried, cross = ("brow_angle_left", "brow_angle_right") if mirror else ("brow_angle_right", "brow_angle_left")
        assert out[worried] > 0.5 and out[cross] < -0.3
