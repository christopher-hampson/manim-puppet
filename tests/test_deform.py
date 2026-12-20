from pathlib import Path

import numpy as np
import pytest

from manim_puppet import Puppet
from manim_puppet.deform import ARAP, GridMesh, rasterize, subdivide

ASSETS = Path(__file__).parents[1] / "examples" / "assets"


def _rel(p, handle, v):
    return p.to_scene(p.handle_position(handle)) + np.array([*v, 0.0])


@pytest.fixture(scope="module")
def noodle():
    return Puppet(ASSETS / "noodle.svg", height=4)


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


def test_mesh_limbs_detected(noodle):
    for name in ("left_arm", "right_arm", "left_leg", "right_leg"):
        assert noodle.limbs[name].mesh is not None
    assert noodle.nodes[noodle.limbs["right_arm"].mesh].name == "Body"  # arm drawn into the body


def test_mesh_limb_reaches_and_restores(noodle):
    leaves = noodle.tree.mobjects_of(noodle.find("Left Arm"))
    before = [m.points.copy() for m in leaves]
    target = _rel(noodle, "Left Shoulder", (0.6, 0.5))
    noodle.pin("left_arm", target)
    np.testing.assert_allclose(noodle.limb_end("left_arm")[:2], target[:2], atol=1e-6)
    moved = max(np.abs(m.points - b).max() for m, b in zip(leaves, before))
    assert moved > 0.3
    noodle.release()
    for m, b in zip(leaves, before):
        np.testing.assert_allclose(m.points, b, atol=1e-9)


def test_body_mesh_keeps_torso_still(noodle):
    body = noodle.find("Body")
    torso = max((m for m in noodle.tree.mobjects_of(body) if m._pp_fill[:, 3].max() > 0),
                key=lambda m: np.ptp(m._pp_rest[:, 0]))
    before = torso.points.copy()
    shoulder = noodle.to_scene(noodle.handle_position("Right Shoulder"))
    noodle.pin("right_arm", shoulder + np.array([-0.8, 0.3, 0]))
    moved = np.linalg.norm(torso.points - before, axis=1)
    noodle.release()
    far = np.linalg.norm(before - shoulder, axis=1) > 0.7  # away from where the arm joins
    assert moved[far].max() < 0.02 * 4  # under 2% of the puppet's height


def test_copy_and_deform_config(tmp_path):
    p = Puppet(ASSETS / "noodle.svg").copy()
    p.pin("left_leg", _rel(p, "Left Hip", (0.4, -0.4)))
    cfg = tmp_path / "blob.toml"
    cfg.write_text(f'svg = "{(ASSETS / "blob.svg").as_posix()}"\n[deform]\nlayers = ["Left Arm"]\n')
    blob = Puppet(cfg)
    assert blob.limbs["left_arm"].mesh == blob.find("Left Arm")
    assert blob.limbs["right_arm"].mesh is None  # still rigid segments
