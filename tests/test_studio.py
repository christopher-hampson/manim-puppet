"""Studio engine and server, without a camera or microphone."""

import json
import time
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("PIL")

from manim_puppet.studio import Studio, start_background  # noqa: E402

SAM = Path(__file__).parent.parent / "examples" / "assets" / "sam.pupp"


@pytest.fixture(scope="module")
def studio(tmp_path_factory):
    s = Studio(SAM, camera=None, microphone=False, takes=tmp_path_factory.mktemp("takes"), size=320,
               history_cache=tmp_path_factory.mktemp("undo"))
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


def test_live_preview_and_handles(studio):
    assert _wait(lambda: studio.puppet_jpeg)
    assert studio.puppet_jpeg[:2] == b"\xff\xd8"
    st = studio.status()
    assert st["state"] == "live"
    assert set(st["handles"]) == {"left_arm", "right_arm"}
    assert "lefthand" in st["puppet"]["swap_sets"]


def test_record_drag_trigger_and_play(studio):
    studio.set_setting("countdown", 0)
    h = studio.handles["left_arm"]["end"]
    studio.record()
    assert _wait(lambda: studio.state == "recording")
    studio.drag("left_arm", h[0], h[1], "start")
    for i in range(10):
        studio.drag("left_arm", h[0] - 0.01 * i, h[1] - 0.02 * i, "move")
        time.sleep(0.05)
    studio.trigger("lefthand", 1)
    time.sleep(0.6)
    studio.drag("left_arm", None, None, "end")
    studio.stop()
    assert _wait(lambda: studio.takes())
    take = studio.takes()[-1]
    assert {"dragger", "triggers"} <= set(take["kinds"])
    assert take["duration"] > 0.8
    code = studio.take_code(take["id"])
    assert "MotionTrack.load" in code and "set_strength(" in code
    compile(code, "take.py", "exec")

    studio.trigger("lefthand", 1)  # toggles back to default
    assert "lefthand" not in studio.triggers

    studio.play(take["id"], loop=False)
    assert studio.state == "playing"
    assert _wait(lambda: studio.state == "live", timeout=take["duration"] + 5)

    studio.rename_take(take["id"], "Wave")
    assert studio.takes()[-1]["name"] == "Wave"
    studio.delete_take(take["id"])
    assert not studio.takes()


def test_settings_apply(studio):
    studio.set_setting("face.head_turn", 0.25)
    studio.set_setting("limits.head_tilt", 5)
    seen = {}
    studio.call(lambda p: seen.update(turn=p.strength["head_turn"], tilt=p.limits["head_tilt"]))
    assert _wait(lambda: seen)
    assert abs(seen["turn"] - 0.25) < 1e-9 and seen["tilt"] == 5.0
    with pytest.raises(KeyError):
        studio.set_setting("face.nope", 1)


def test_server(studio):
    httpd, url = start_background(studio)
    try:
        html = urllib.request.urlopen(url).read().decode()
        assert "app.js" in html
        st = json.loads(urllib.request.urlopen(url + "api/state").read())
        assert st["state"] in ("live", "playing")
        req = urllib.request.Request(url + "api/cmd", data=json.dumps(
            {"cmd": "setting", "path": "breathe.rate", "value": 9}).encode(),
            headers={"Content-Type": "application/json"})
        assert json.loads(urllib.request.urlopen(req).read())["ok"]
        assert studio.settings["breathe"]["rate"] == 9.0
        bad = urllib.request.Request(url + "api/cmd", data=b"{}", headers={"Origin": "http://evil.example"})
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(bad)
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(url + "takes/..%2F..%2Fetc%2Fpasswd")
        report = json.loads(urllib.request.urlopen(url + "api/check").read())
        assert report["ok"] and report["issues"] == [] and report["found"]["limbs"]
    finally:
        httpd.shutdown()


def test_preview_draws_only_what_shows():
    """The preview skips hidden shapes and handles; the picture is the same."""
    import numpy as np

    from manim_puppet import Puppet
    from manim_puppet.studio.engine import _Drawer

    p = Puppet(SAM, breathing=False)
    p.scale_to_fit_height(7.2).move_to([0, 0, 0])
    p.set_pose(head_turn=0.8, mouth_open=1.0)
    shown = p.shown_shapes()
    assert 0 < len(shown) < len(p.family_members_with_points())
    whole = _Drawer(200, 8.0, "#3a3d42").draw([p])
    part = _Drawer(200, 8.0, "#3a3d42").draw(shown)
    assert whole.shape == (200, 200, 4)
    assert np.abs(whole.astype(int) - part.astype(int)).max() == 0
