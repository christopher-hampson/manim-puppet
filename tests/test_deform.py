from pathlib import Path

import numpy as np
import pytest

from manim_puppet import Puppet
from manim_puppet.deform import ARAP, GridMesh, rasterize, subdivide

ASSETS = Path(__file__).parents[1] / "examples" / "assets"


@pytest.fixture(scope="module")
def ollie():
    p = Puppet(ASSETS / "ollie.pupp", breathing=False)
    for name in p.dangles:  # these tests are about IK and the mesh: no physics
        p.dangle(name, enabled=False)
    return p.render()


def _square_mesh():
    sq = np.array([[0, 0, 0], [0, 0, 0], [2, 0, 0], [2, 0, 0], [2, 0, 0], [2, 0, 0], [2, 1, 0], [2, 1, 0],
                   [2, 1, 0], [2, 1, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0], [0, 0, 0], [0, 0, 0]], float)
    mask = rasterize([(sq, True, 0)], np.array([-0.5, -0.5]), 0.025, (120, 80))
    return GridMesh(mask, np.array([-0.5, -0.5]), 0.1)


def test_mesh_weights_reproduce_points():
    mesh = _square_mesh()
    pts = np.random.default_rng(1).uniform([-0.2, -0.2], [2.2, 1.2], (200, 2))
    np.testing.assert_allclose(mesh.weights(pts) @ mesh.vertices, pts, atol=1e-9)


def test_arap_rest_is_fixed_point_and_rigid_motion_is_exact():
    mesh = _square_mesh()
    c = np.array([[0.1, 0.5], [1.9, 0.5], [1.0, 0.9]])
    arap = ARAP(mesh.vertices, mesh.triangles, mesh.weights(c))
    np.testing.assert_allclose(arap.solve(c), mesh.vertices, atol=1e-6)
    a = 0.7
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    arap.reset()
    out = arap.solve(c @ R.T + [3, 1], iterations=30)
    np.testing.assert_allclose(out, mesh.vertices @ R.T + [3, 1], atol=1e-4)


def test_subdivide_keeps_shape():
    line = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], float)
    out = subdivide(line, 0.5)
    assert len(out) == 4 * 6
    np.testing.assert_allclose(out[0], line[0]) and np.testing.assert_allclose(out[-1], line[-1])


TENTACLES = [f"front_{i}" for i in range(1, 5)] + [f"back_{i}" for i in range(1, 5)]


def _root(p, limb):
    return p.to_scene(np.array([*p.limbs[limb].rest_joints[0], 0.0]))


def test_mesh_limbs_detected(ollie):
    assert set(ollie.limbs) == set(TENTACLES)
    for name in TENTACLES:
        assert ollie.limbs[name].mesh is not None
        assert len(ollie.limbs[name].rest_joints) == 5
    assert ollie.nodes[ollie.limbs["front_1"].mesh].name == "Front Tentacle 1"
    # the four back tentacles are drawn in one layer and share its mesh
    assert {ollie.nodes[ollie.limbs[f"back_{i}"].mesh].name for i in range(1, 5)} == {"Back Tentacles"}


def test_mesh_limb_reaches_and_restores(ollie):
    leaves = ollie.tree.mobjects_of(ollie.find("Front Tentacle 1"))
    before = [m.points.copy() for m in leaves]
    target = _root(ollie, "front_1") + np.array([-1.2, 0.8, 0])
    ollie.pin("front_1", target)
    np.testing.assert_allclose(ollie.limb_end("front_1")[:2], target[:2], atol=1e-6)
    moved = max(np.abs(m.points - b).max() for m, b in zip(leaves, before))
    assert moved > 0.5
    ollie.release()
    for m, b in zip(leaves, before):
        np.testing.assert_allclose(m.points, b, atol=1e-9)


def test_shared_mesh_bends_one_tentacle_only(ollie):
    """Pinning one back tentacle leaves the other three in that layer where they were."""
    layer = ollie.find("Back Tentacles")
    art = [m for m in ollie.tree.mobjects_of(layer) if m._pp_fill[:, 3].max() > 0]
    before = [m.points.copy() for m in art]
    ollie.pin("back_4", _root(ollie, "back_4") + np.array([1.4, 1.0, 0]))
    after = [m.points.copy() for m in art]
    ollie.release()
    others = [ollie.to_scene(np.array([*ollie.limbs[f"back_{i}"].rest_joints[-1], 0.0])) for i in (1, 2)]
    far = 0
    for b, a in zip(before, after):
        near_other = np.min([np.linalg.norm(b - o, axis=1) for o in others], axis=0) < 0.6
        if near_other.any():
            far = max(far, np.linalg.norm(a - b, axis=1)[near_other].max())
    assert far < 0.02 * 6.5  # under 2% of the puppet's height


def test_tentacle_bends_the_way_it_is_drawn(ollie):
    """A long chain curves one way along its length, like the drawn curl.

    FABRIK alone can fold a tentacle into an S, or put the whole bend at the root.
    """
    from manim_puppet import ik
    rest = ollie.limbs["front_4"].rest_joints
    length = np.linalg.norm(np.diff(rest, axis=0), axis=1).sum()
    for off in ([0.5, 0.3], [-0.2, -0.2], [0.5, -0.4]):
        target = rest[0] + np.array(off) * length
        sol = ik.solve_chain(rest, target)
        np.testing.assert_allclose(sol[-1], target, atol=1e-6)
        d = np.diff(sol, axis=0)
        turn = np.degrees(np.diff(np.unwrap(np.arctan2(d[:, 1], d[:, 0]))))
        assert (turn > -5).all()   # the drawn curl turns this way at rest
        assert turn.max() < 120


def test_copy_and_deform_config(tmp_path):
    p = Puppet(ASSETS / "ollie.pupp").copy()
    p.pin("front_2", _root(p, "front_2") + np.array([0.4, -0.4, 0]))
    cfg = tmp_path / "sam.toml"
    cfg.write_text(f'svg = "{(ASSETS / "sam.pupp" / "artwork.svg").as_posix()}"\n[deform]\nlayers = ["Left Arm"]\n')
    sam = Puppet(cfg, breathing=False)
    assert sam.limbs["left_arm"].mesh == sam.find("Left Arm")
    assert sam.limbs["right_arm"].mesh is None  # still rigid segments
