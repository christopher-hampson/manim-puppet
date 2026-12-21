"""The rigging editor: handles, limbs and dangles written to puppet.toml."""

import shutil
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest

from manim_puppet import Puppet

SAM = Path(__file__).parents[1] / "examples" / "assets" / "sam.pupp"


@pytest.fixture
def studio(tmp_path):
    pytest.importorskip("PIL")
    from manim_puppet.studio import Studio

    bundle = tmp_path / "Sam.pupp"
    shutil.copytree(SAM, bundle)
    s = Studio(bundle, camera=None, microphone=False, size=160, takes=tmp_path / "takes",
               history_cache=tmp_path / "undo")
    s.start()
    yield s
    s.close()


def _reloaded(studio, version, timeout=30):
    t0 = time.time()
    while studio.rig_version == version and time.time() - t0 < timeout:
        time.sleep(0.05)
    assert studio.rig_version != version, "the puppet did not reload"


def test_rig_info(studio):
    rig = studio.rig
    assert {"Left Elbow", "Right Wrist", "Neck Origin"} <= set(rig["handles"])
    assert rig["limbs"]["left_arm"]["standard"] and len(rig["limbs"]["left_arm"]["joints"]) == 3
    names = [l["name"] for l in rig["layers"]]
    assert "Jacket" in names and "Lapel" in names
    x, y = rig["handles"]["Left Elbow"]["at"]
    assert 0 < x < 1 and 0 < y < 1


def test_move_handle_and_undo(studio):
    toml = studio.settings_path
    before = toml.read_bytes()
    x, y = studio.rig["handles"]["Left Elbow"]["at"]
    old = studio.rig["limbs"]["left_arm"]["joints"][1]
    v = studio.rig_version
    studio.rig_move_handle("Left Elbow", x + 0.03, y)
    _reloaded(studio, v)
    new = studio.rig["limbs"]["left_arm"]["joints"][1]
    assert new[0] == pytest.approx(old[0] + 0.03, abs=1e-3) and new[1] == pytest.approx(old[1], abs=1e-3)
    assert studio.rig["handles"]["Left Elbow"]["moved"]
    assert "Left Elbow" in tomllib.loads(toml.read_text())["rig"]["handles"]

    v = studio.rig_version
    studio.undo()
    _reloaded(studio, v)
    assert toml.read_bytes() == before
    assert studio.rig["limbs"]["left_arm"]["joints"][1] == pytest.approx(old, abs=1e-4)


def test_new_limb_with_added_handles_dangles(studio):
    box = next(l["box"] for l in studio.rig["layers"] if l["name"] == "Lapel")
    cx = (box[0] + box[2]) / 2
    for name, y in (("Lapel Top", box[1] + 0.01), ("Lapel Tip", box[3] - 0.01)):
        v = studio.rig_version
        studio.rig_add_handle(name, "Lapel", cx, y)
        _reloaded(studio, v)
    assert studio.rig["handles"]["Lapel Tip"]["added"]

    v = studio.rig_version
    studio.rig_set_limb("lapel", ["Lapel Top", "Lapel Tip"], segments=["Lapel"])
    _reloaded(studio, v)
    assert studio.rig["limbs"]["lapel"]["custom"] and studio.rig["limbs"]["lapel"]["segments"] == ["Lapel"]

    v = studio.rig_version
    studio.rig_set_dangle("lapel", {"gravity": 6.0, "stiffness": 30.0})
    _reloaded(studio, v)
    assert studio.rig["limbs"]["lapel"]["dangle"]["gravity"] == 6.0

    # the bundle works outside the studio too
    p = Puppet(studio.puppet_path)
    assert "lapel" in p.dangles and p.handle_position("Lapel Tip") is not None

    v = studio.rig_version
    studio.rig_remove_limb("lapel")
    _reloaded(studio, v)
    assert "lapel" not in studio.rig["limbs"]
    assert "dangle" not in tomllib.loads(studio.settings_path.read_text())


def test_broken_changes_are_refused(studio):
    before = studio.settings_path.read_bytes()
    with pytest.raises(ValueError, match="break the rig"):
        studio.rig_set_limb("tail", ["No Such Handle", "Left Wrist"])
    with pytest.raises(ValueError):
        studio.rig_set_limb("tail", ["Left Wrist"])
    with pytest.raises(ValueError, match="already"):
        studio.rig_add_handle("Left Elbow", "Jacket", 0.5, 0.5)
    with pytest.raises(ValueError, match="unknown dangle"):
        studio.rig_set_dangle("left_arm", {"bounce": 1})
    assert studio.settings_path.read_bytes() == before


def test_rig_mode_holds_rest(studio):
    studio.set_rig_mode(True)
    assert studio.status()["rig_mode"]
    studio.set_rig_mode(False)


def test_toml_round_trip(tmp_path):
    from manim_puppet.studio.engine import remove_toml_table, update_toml_tables

    f = tmp_path / "p.toml"
    f.write_text("format = 1\n\n# arms\n[limbs.tail]\nsegments = []\n\n[strength]\nhead_x = 0.5\n")
    update_toml_tables(f, {"rig.handles": {"Left Elbow": [0.1, 0.2], "Tip": {"at": [0.3, 0.4], "layer": "Tail"}},
                           "limbs.tail": {"segments": ["A", "B"], "joints": ["J0", "J1"], "effector": "E"}})
    d = tomllib.loads(f.read_text())
    assert d["rig"]["handles"]["Left Elbow"] == [0.1, 0.2]
    assert d["rig"]["handles"]["Tip"] == {"at": [0.3, 0.4], "layer": "Tail"}
    assert d["limbs"]["tail"]["segments"] == ["A", "B"] and d["strength"]["head_x"] == 0.5
    remove_toml_table(f, "limbs.tail")
    d = tomllib.loads(f.read_text())
    assert "limbs" not in d and d["strength"]["head_x"] == 0.5 and "# arms" in f.read_text()
    assert np.isclose(d["rig"]["handles"]["Tip"]["at"][0], 0.3)
