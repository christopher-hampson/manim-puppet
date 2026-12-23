from pathlib import Path

import numpy as np
import pytest

from manim_puppet import MotionTrack, Puppet, VisemeTrack, ik
from manim_puppet.lipsync import analyze_builtin, frames_to_track
from manim_puppet.naming import canonical_viseme, decode_name, norm

ASSETS = Path(__file__).parents[1] / "examples" / "assets"


SAM = ASSETS / "sam.pupp"

# A tiny puppet with only a few mouth shapes, to test viseme fallbacks.
MINI = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
<g id="Head"><circle cx="50" cy="50" r="40" fill="#fc9"/>
<g id="Mouth"><g id="Neutral"><path d="M40 70 L60 70" stroke="#000"/></g>
<g id="Oh" data-hidden="1"><circle cx="50" cy="70" r="6"/></g></g></g></svg>"""


@pytest.fixture(scope="module")
def sam():
    return Puppet(SAM, breathing=False)


def test_naming():
    assert decode_name("Left_x20_Eyebrow_1_") == "Left Eyebrow"
    assert norm("+Left_Eye-brow") == "lefteyebrow"
    assert canonical_viseme("ah") == "Aa"
    assert canonical_viseme("W-Oo") == canonical_viseme("oo") == "W-Oo"


def test_roles_and_limbs(sam):
    for role in ("head", "mouth", "left_pupil", "right_blink", "left_eyebrow"):
        assert role in sam.roles
    assert set(sam.limbs) == {"left_arm", "right_arm"}
    assert {"Neutral", "Aa", "Ee", "Oh", "M", "W-Oo"} <= set(sam.visemes)


def _visible(sam, key):
    return all(m._pp_visible for m in sam.tree.mobjects_of(key))


def test_viseme_swap(sam):
    sam.set_pose(viseme="Aa")
    assert _visible(sam, sam.visemes["Aa"])
    assert not _visible(sam, sam.visemes["Neutral"])
    sam.reset_pose()


def test_missing_viseme_falls_back(tmp_path):
    svg = tmp_path / "mini.svg"
    svg.write_text(MINI)
    p = Puppet(svg)
    p.set_pose(viseme="Surprised")  # missing -> fallback to Oh
    assert _visible(p, p.visemes["Oh"])


def test_blink_and_gaze(sam):
    pupil = sam.tree.mobjects_of(sam.roles["left_pupil"])[0]
    x0 = pupil.get_center()[0]
    sam.set_pose(gaze_x=1)
    assert pupil.get_center()[0] > x0
    sam.set_pose(blink_left=1)
    assert _visible(sam, sam.roles["left_blink"])
    assert not _visible(sam, sam.roles["left_pupil"])
    sam.reset_pose()


def test_render_is_stateless(sam):
    pts = [m.points.copy() for m in sam._leaves]
    sam.set_pose(head_tilt=30, brow_left=1, body_tilt=10)
    sam.reset_pose()
    for a, m in zip(pts, sam._leaves):
        np.testing.assert_allclose(a, m.points, atol=1e-9)


def test_placement_follows_manim_transforms():
    p = Puppet(SAM, breathing=False)
    p.shift([2, 1, 0]).scale(0.5).rotate(0.3)
    before = [m.points.copy() for m in p._leaves]
    p.render()  # re-render must keep the user's placement
    for a, m in zip(before, p._leaves):
        np.testing.assert_allclose(a, m.points, atol=1e-6)


def test_two_bone_ik():
    j = ik.solve_two_bone([0, 0], 1.0, 1.0, [1.2, 0.5], bend=1)
    np.testing.assert_allclose(j[-1], [1.2, 0.5], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(j[1] - j[0]), 1.0)
    # bend sign picks the side of the elbow
    j2 = ik.solve_two_bone([0, 0], 1.0, 1.0, [1.2, 0.5], bend=-1)
    cross = lambda a, b: a[0] * b[1] - a[1] * b[0]
    assert cross(j[2] - j[0], j[1] - j[0]) * cross(j2[2] - j2[0], j2[1] - j2[0]) < 0


def test_fabrik_reaches():
    rest = np.array([[0, 0], [1, 0], [2, 0], [3, 0]], float)
    sol = ik.solve_chain(rest, [1.5, 1.5])
    np.testing.assert_allclose(sol[-1], [1.5, 1.5], atol=1e-3)
    np.testing.assert_allclose(np.linalg.norm(np.diff(sol, axis=0), axis=1), 1.0, atol=1e-6)


def test_puppet_pin(sam):
    target = sam.to_scene(sam.handle_position("Left Shoulder")) + np.array([0.6, 0.6, 0])
    sam.pin("left_arm", target)
    np.testing.assert_allclose(sam.limb_end("left_arm")[:2], target[:2], atol=1e-6)
    sam.release()


def test_tracks_roundtrip(tmp_path):
    v = VisemeTrack([(0, "aa"), (0.5, "M"), (1.0, "oh")], duration=1.5)
    assert v.at(0.1) == "Aa" and v.at(0.7) == "M" and v.at(2) == "Neutral"
    assert VisemeTrack.load(v.save(tmp_path / "v.json")).keys == v.keys
    m = MotionTrack([0, 1, 2], {"head_tilt": [0, 10, 0]})
    assert m.sample(0.5)["head_tilt"] == pytest.approx(5)
    m2 = MotionTrack.load(m.save(tmp_path / "m.json"))
    np.testing.assert_allclose(m2.channels["head_tilt"], [0, 10, 0])


def test_min_hold_merges_short_shapes():
    labels = ["Aa"] * 10 + ["S"] * 2 + ["Aa"] * 10
    assert frames_to_track(labels).visemes == ["Aa"]


def test_lipsync_on_speech():
    track = analyze_builtin(ASSETS / "sam.pupp" / "audio" / "hello.mp3")
    assert track.duration == pytest.approx(10.47, abs=0.1)
    assert track.at(0.01) != "Neutral"           # speech starts immediately
    assert len(set(track.visemes)) >= 4
    assert track.at(track.duration - 0.05) == "Neutral"


def test_performance_clock():
    p = Puppet(SAM, breathing=False)
    v = VisemeTrack([(0, "Neutral"), (0.5, "Oh")], duration=1.0)
    p.perform(lipsync=v)
    p.update(0.6)
    assert _visible(p, p.visemes["Oh"])
    p.update(0.6)  # past the end -> back to neutral
    assert _visible(p, p.visemes["Neutral"])


def test_still_shapes_keep_their_points():
    """Only shapes that moved get new points, so renderers can reuse the rest."""
    p = Puppet(SAM, breathing=False)
    p.render()
    brow = {id(m) for k, n in p.nodes.items() if n.name == "Left Eyebrow"   # one per head view
            for m in p.tree.mobjects_of(k)}
    before = {id(m): m.points for m in p._leaves}
    p.render()                                         # nothing changed
    assert all(m.points is before[id(m)] for m in p._leaves)
    p.set_pose(brow_left=1.0)                          # only the left brow moves
    moved = {id(m) for m in p._leaves if m.points is not before[id(m)]}
    assert moved and moved <= brow
    p.shift([1, 0, 0]).render()                        # Manim moves the whole puppet
    assert all(m.points is not before[id(m)] for m in p._leaves if len(m.points))
