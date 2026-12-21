"""Layered takes (face and arms recorded separately) and studio undo / redo."""

import json
import shutil
import time
from pathlib import Path

import numpy as np
import pytest

from manim_puppet import MotionTrack, Puppet
from manim_puppet.cli import main

SAM = Path(__file__).parents[1] / "examples" / "assets" / "sam.pupp"

FACE = MotionTrack([0, 1, 2], {"head_x": [0, 0.1, 0.2], "head_turn": [0, 0.5, 0]}, {"name": "Face"})
ARMS = MotionTrack([0, 0.5, 1], {"arm.screen_left.x": [-0.5, -0.6, -0.7],
                                 "arm.screen_left.y": [0, 0, 0],
                                 "arm.screen_left.on": [1, 1, 1]}, {"name": "Arms"})


# ---------------------------------------------------------------- tracks
def test_layered_keeps_both_takes():
    both = MotionTrack.layered(FACE, ARMS)
    assert set(both.channels) == set(FACE.channels) | set(ARMS.channels)
    assert both.meta["layers"] == ["Face", "Arms"]
    assert both.duration == pytest.approx(2.0, abs=0.01)
    v = both.sample(0.5)
    assert v["head_x"] == pytest.approx(0.05) and v["arm.screen_left.x"] == pytest.approx(-0.6)
    later = both.sample(1.5)                       # the arms take has ended
    assert later["head_x"] == pytest.approx(0.15)
    assert later["arm.screen_left.on"] == 0.0      # so the arm eases back to rest


def test_layered_refuses_to_overwrite():
    with pytest.raises(ValueError, match="both record head_turn, head_x"):
        MotionTrack.layered(FACE, FACE.scaled(head_x=2))
    v = MotionTrack.layered(FACE, FACE.scaled(head_x=2), replace=True).sample(1)
    assert v["head_x"] == pytest.approx(0.2)
    v = MotionTrack.layered(FACE, FACE.scaled(head_x=2).without("head_turn"), replace=True).sample(1)
    assert v["head_turn"] == pytest.approx(0.5)


def test_without_only_and_starts():
    assert set(ARMS.without("arm.").channels) == set()
    assert set(FACE.only("head_x").channels) == {"head_x"}
    late = MotionTrack.layered(FACE, ARMS, starts=[0, 1.0])
    assert late.sample(0.5)["arm.screen_left.on"] == 0.0    # not started yet
    assert late.sample(1.5)["arm.screen_left.x"] == pytest.approx(-0.6)


# ---------------------------------------------------------------- puppet
@pytest.fixture(scope="module")
def sam():
    return Puppet(SAM, breathing=False)


def test_perform_list_and_layer(sam):
    p = sam.copy()
    p.perform(motion=[FACE, ARMS])
    p.update(0.5)
    assert p.effective_pose().head_turn == pytest.approx(0.25 * p.strength.get("head_turn", 1.0))
    assert p.arm_sides()["screen_left"] in p.all_limb_targets()

    q = sam.copy()
    q.perform(motion=FACE)
    q.update(1.0)
    q.perform(motion=ARMS, layer=True)                       # arms start now, face carries on
    assert q.effective_pose().head_turn != 0
    assert q.arm_sides()["screen_left"] in q.all_limb_targets()
    with pytest.raises(ValueError, match="both record"):
        q.perform(motion=FACE, layer=True)
    q.update(1.2)                                            # arms take (1 s) is over
    assert q.arm_sides()["screen_left"] not in q.all_limb_targets()


def test_cli_layer(tmp_path, capsys):
    a, b, out = tmp_path / "face.motion.json", tmp_path / "arms.motion.json", tmp_path / "both.motion.json"
    FACE.save(a)
    ARMS.save(b)
    main(["layer", str(a), str(b), "-o", str(out)])
    assert set(MotionTrack.load(out).channels) == set(FACE.channels) | set(ARMS.channels)
    with pytest.raises(SystemExit, match="exists"):
        main(["layer", str(a), str(b), "-o", str(out)])
    with pytest.raises(SystemExit, match="both record"):
        main(["layer", str(a), str(a), "-o", str(tmp_path / "x.motion.json")])


# ---------------------------------------------------------------- studio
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


def _wait(cond, timeout=20):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.05)
    return False


def _rows(n=10, **chans):
    return [{"t": i / 30, **chans} for i in range(n)]


def test_undo_settings(studio):
    start = studio.settings["face"]["head_turn"]
    for v in (0.9, 0.7, 0.5):                     # one slider drag
        studio.set_setting("face.head_turn", v)
    studio.set_setting("mirror", False)
    assert studio.undo() == "change mirror"
    assert studio.settings["mirror"] is True
    assert studio.undo() == "change face.head_turn"
    assert studio.settings["face"]["head_turn"] == start
    assert studio.undo() is None
    studio.redo()
    assert studio.settings["face"]["head_turn"] == 0.5


def test_undo_delete_rename_and_record(studio):
    studio._save_take(_rows(head_x=0.1), None, [])
    take = studio.takes()[-1]["id"]
    files = {f.name: f.read_bytes() for f in studio.take_files(take).values()}

    studio.rename_take(take, "Keeper")
    studio.delete_take(take)
    assert not studio.takes()
    studio.undo()                                  # the delete
    assert {f.name: f.read_bytes() for f in studio.take_files(take).values()} \
        == {**files, f"{take}.motion.json": studio.take_files(take)["motion"].read_bytes()}
    assert studio.takes()[-1]["name"] == "Keeper"
    studio.undo()                                  # the rename
    assert studio.takes()[-1]["name"] == "Take 1"
    studio.redo()
    studio.redo()
    assert not studio.takes()
    studio.undo()

    studio._save_take(_rows(head_x=0.2), None, [])
    assert [t["name"] for t in studio.takes()] == ["Keeper", "Take 2"]
    studio.undo()                                  # the recording
    assert [t["name"] for t in studio.takes()] == ["Keeper"]
    studio._save_take(_rows(head_x=0.3), None, [])  # numbering skips the undone take 2
    assert [t["name"] for t in studio.takes()] == ["Keeper", "Take 3"]
    assert studio.redo() is None                   # a new change clears redo


def test_undo_save_settings(studio):
    toml = studio.settings_path
    before = toml.read_bytes()
    studio.set_setting("face.head_turn", 0.3)
    studio.save_settings_to_puppet()
    assert toml.read_bytes() != before
    studio.undo()
    assert toml.read_bytes() == before
    studio.redo()
    assert b"head_turn = 0.3" in toml.read_bytes()


def test_record_layer_over_take(studio):
    studio.set_setting("countdown", 0)
    studio._save_take(_rows(30, head_x=0.1, head_turn=0.4), None, [])
    base = studio.takes()[-1]["id"]
    base_bytes = studio.take_files(base)["motion"].read_bytes()

    for g in ("face", "eyebrows", "gaze", "blink", "mouth", "lipsync", "dragger", "triggers"):
        studio.set_setting(f"arm.{g}", False)
    studio.set_setting("arms.enabled", True)
    studio.set_layer_base(base)
    with studio._lock:
        studio.arms_raw = {"arm.screen_left.x": -0.8, "arm.screen_left.y": 0.1,
                           "arm.screen_left.ex": -0.4, "arm.screen_left.ey": 0.0,
                           "arm.screen_left.on": 1.0}
        studio.arms_found = True
    studio.record()
    assert _wait(lambda: studio.state == "recording")
    assert studio.status()["layering"]["base"] == base
    time.sleep(0.5)
    studio.stop()
    assert _wait(lambda: len(studio.takes()) == 2)

    assert studio.take_files(base)["motion"].read_bytes() == base_bytes   # untouched
    new = studio.takes()[-1]
    assert new["layered_over"] == "Take 1" and {"face", "arms"} <= set(new["kinds"])
    track = MotionTrack.load(studio.take_files(new["id"])["motion"])
    assert track.sample(0.2)["head_turn"] == pytest.approx(0.4)
    assert track.sample(0.2)["arm.screen_left.x"] == pytest.approx(-0.8)
    meta = json.loads(studio.take_files(new["id"])["motion"].read_text())["meta"]
    assert meta["layers"][0]["take"] == base
    assert "arm.screen_left.x" in meta["layers"][1]["recorded"]

    studio.undo()                                   # removes only the new take
    assert [t["id"] for t in studio.takes()] == [base]
