"""Take editing: trim, cut and hand-tuning, alone and through the studio."""

import shutil
import time
from pathlib import Path

import numpy as np
import pytest

from manim_puppet import MotionTrack, VisemeTrack
from manim_puppet.studio.editing import Take, apply, apply_all

SAM = Path(__file__).parents[1] / "examples" / "assets" / "sam.pupp"
SR = 16000


def _take(seconds=3.0, fps=30):
    t = np.arange(0, seconds + 1e-9, 1 / fps)
    m = MotionTrack(t, {"head_turn": np.sin(t), "head_scale": 1 + 0.1 * np.sin(t),
                        "arm.screen_left.on": (t > 1).astype(float),
                        "arm.screen_left.x": -0.5 + 0 * t}, {"name": "Test"})
    vis = VisemeTrack([(0.0, "Aa"), (1.0, "Oh"), (2.0, "Ee")], duration=seconds)
    audio = np.linspace(0, 1, int(seconds * SR), dtype=np.float32)
    return Take(m, vis, audio, SR)


def test_trim_keeps_everything_in_step():
    out = apply(_take(), {"op": "trim", "start": 0.5, "end": 2.5})
    assert out.motion.duration == pytest.approx(2.0)
    assert out.motion.sample(0.0)["head_turn"] == pytest.approx(np.sin(0.5), abs=1e-6)
    assert out.motion.sample(1.0)["head_turn"] == pytest.approx(np.sin(1.5), abs=1e-6)
    assert [v for _, v in out.visemes.keys] == ["Aa", "Oh", "Ee"]
    assert out.visemes.keys[1][0] == pytest.approx(0.5)
    assert len(out.audio) == 2 * SR
    assert out.audio[0] == pytest.approx(0.5 / 3, abs=1e-3)


def test_cut_closes_the_gap():
    out = apply(_take(), {"op": "cut", "start": 1.0, "end": 2.0})
    assert out.motion.duration == pytest.approx(2.0, abs=1e-3)
    assert out.motion.sample(1.5)["head_turn"] == pytest.approx(np.sin(2.5), abs=1e-3)
    assert out.visemes.at(1.5) == "Ee"
    assert abs(len(out.audio) - 2 * SR) < 0.01 * SR
    with pytest.raises(ValueError):
        apply(_take(), {"op": "cut", "start": 0, "end": 3})


def test_scale_fades_in_and_skips_switches():
    src = _take()
    out = apply(src, {"op": "scale", "channels": ["head_turn", "head_scale", "arm."],
                      "start": 1.0, "end": 2.0, "factor": 2.0})
    m = out.motion
    assert m.sample(1.5)["head_turn"] == pytest.approx(2 * np.sin(1.5), abs=1e-6)
    assert m.sample(1.5)["head_scale"] == pytest.approx(1 + 0.2 * np.sin(1.5), abs=1e-6)  # about rest (1)
    assert m.sample(0.5)["head_turn"] == pytest.approx(np.sin(0.5), abs=1e-6)            # untouched
    edge = m.sample(0.93)["head_turn"]                                                    # fading in
    assert np.sin(0.93) < edge < 2 * np.sin(0.93)
    on = m.channels["arm.screen_left.on"]                                                 # a switch:
    assert np.array_equal(on, (m.times > 1).astype(float))                                # not scaled


def test_rest_draw_smooth_offset_delete():
    src = _take()
    m = apply(src, {"op": "rest", "channels": ["head_turn"], "start": 1, "end": 2}).motion
    assert m.sample(1.5)["head_turn"] == pytest.approx(0.0)
    m = apply(src, {"op": "draw", "channels": ["head_turn"],
                    "points": [[1.0, 0.0], [1.5, 0.8], [2.0, 0.0]]}).motion
    assert m.sample(1.5)["head_turn"] == pytest.approx(0.8)
    assert m.sample(1.25)["head_turn"] == pytest.approx(0.4)
    noisy = Take(MotionTrack(np.arange(90) / 30, {"head_x": np.tile([0.1, -0.1], 45)}))
    m = apply(noisy, {"op": "smooth", "channels": ["head_x"], "seconds": 0.2}).motion
    assert np.abs(m.channels["head_x"][20:70]).max() < 0.05
    m = apply(src, {"op": "offset", "channels": ["arm.screen_left.x"], "amount": 0.2}).motion
    assert m.sample(1.5)["arm.screen_left.x"] == pytest.approx(-0.3)
    m = apply(src, {"op": "delete", "channels": ["arm."]}).motion
    assert set(m.channels) == {"head_turn", "head_scale"}
    with pytest.raises(ValueError):
        apply(src, {"op": "scale", "channels": ["gaze_x"], "factor": 2})
    with pytest.raises(ValueError):
        apply(src, {"op": "explode"})


def test_edits_chain():
    out = apply_all(_take(), [{"op": "trim", "start": 0.5, "end": 2.5},
                              {"op": "rest", "channels": ["head_turn"]}])
    assert np.allclose(out.motion.channels["head_turn"], 0)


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


def _record(studio, seconds=2.0):
    rows = [{"t": i / 30, "head_turn": float(np.sin(i / 30))} for i in range(int(seconds * 30))]
    studio._save_take(rows, [np.zeros(int(seconds * SR), np.float32)], [(0.0, "Aa"), (1.0, "Oh")])
    return studio.takes()[-1]["id"]


def test_studio_edit_in_place_and_undo(studio):
    take = _record(studio)
    files = {p: p.read_bytes() for p in studio.take_files(take).values()}
    studio.edit_take(take, [{"op": "trim", "start": 0.5, "end": 1.5}])
    assert studio.load_take(take).duration == pytest.approx(1.0, abs=0.05)
    studio.undo()
    assert {p: p.read_bytes() for p in studio.take_files(take).values()} == files
    studio.redo()
    assert studio.load_take(take).duration == pytest.approx(1.0, abs=0.05)


def test_studio_save_as_copy(studio):
    take = _record(studio)
    before = studio.take_files(take)["motion"].read_bytes()
    new = studio.edit_take(take, [{"op": "scale", "channels": ["head_turn"], "factor": 0.5}],
                           save_as="Calmer")
    assert new != take and studio.take_files(take)["motion"].read_bytes() == before
    assert studio.takes()[-1]["name"] == "Calmer"
    assert "audio" in studio.take_files(new)
    studio.undo()
    assert [t["id"] for t in studio.takes()] == [take]


def test_studio_take_data_and_scrub(studio):
    take = _record(studio)
    d = studio.take_data(take)
    assert d["duration"] == pytest.approx(2.0, abs=0.05) and "head_turn" in d["channels"]
    assert d["rest"]["head_turn"] == 0.0 and isinstance(d["visemes"], list)
    assert len(d["waveform"]) == pytest.approx(100, abs=2)
    studio.seek(take, 1.2)
    assert studio.state == "playing" and studio.status()["playing"]["position"] == pytest.approx(1.2)
    time.sleep(0.4)
    assert studio.status()["playing"]["position"] == pytest.approx(1.2)    # held
    studio.edit_take(take, [{"op": "rest", "channels": ["head_turn"]}])     # reloads, still paused
    assert studio.status()["playing"]["paused"]
    studio.stop()
    assert studio.state == "live"
