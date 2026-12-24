"""Importing a Character Animator .puppet from the studio, and switching puppets."""

import json
import shutil
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("PIL")

from manim_puppet.studio import Studio, start_background  # noqa: E402

from test_ch_import import _bot_stream, _fake_ai  # noqa: E402

SAM = Path(__file__).parent.parent / "examples" / "assets" / "sam.pupp"


def _bot_puppet(tmp_path) -> bytes:
    src = tmp_path / "upload" / "Bot Two.puppet"
    src.parent.mkdir()
    with zipfile.ZipFile(src, "w") as z:
        z.writestr("Ch Media/Gathered Media/Bot.ai", _fake_ai(_bot_stream()))
    return src.read_bytes()


@pytest.fixture
def studio(tmp_path):
    work = tmp_path / "puppets"
    work.mkdir()
    shutil.copytree(SAM, work / "sam.pupp")
    s = Studio(work / "sam.pupp", camera=None, microphone=False, size=240,
               history_cache=tmp_path / "undo")
    s.start()
    yield s
    s.close()


def test_import_opens_the_new_puppet(studio, tmp_path):
    data = _bot_puppet(tmp_path)
    studio.set_setting("breathe.rate", 7)
    result = studio.import_puppet(data, "Bot Two.puppet")
    out = Path(result["folder"])
    assert out == tmp_path / "puppets" / "Bot_Two.pupp" and (out / "artwork.svg").is_file()
    assert studio.puppet_path == out and studio.takes_dir == out / "takes"
    assert studio.history.labels()["undo"] is None
    assert studio.settings["breathe"]["rate"] != 7           # settings are the new puppet's
    assert {"Head", "Mouth", "Body"} <= set(result["check"]["found"]["parts"].split(", "))
    # the render thread picks it up
    t0 = time.time()
    while studio.puppet_info.get("name") != "Bot_Two" and time.time() - t0 < 20:
        time.sleep(0.05)
    assert studio.puppet_info["name"] == "Bot_Two"
    assert "right_arm" in studio.puppet_info["limbs"]
    # the same name again gets a number
    again = studio.import_puppet(data, "Bot Two.puppet")
    assert Path(again["folder"]).name == "Bot_Two_2.pupp"


def test_import_refuses_bad_files(studio):
    with pytest.raises(ValueError, match=".puppet"):
        studio.import_puppet(b"PK\x03\x04", "notes.txt")
    with pytest.raises(ValueError, match="zip"):
        studio.import_puppet(b"hello", "x.puppet")
    before = studio.puppet_path
    with pytest.raises(Exception):
        studio.import_puppet(_empty_zip(), "Empty.puppet")
    assert studio.puppet_path == before
    assert not (before.parent / "Empty.pupp").exists()       # nothing half-made is left


def _empty_zip() -> bytes:
    import io

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("readme.txt", "no artwork")
    return buf.getvalue()


def test_open_puppet_keeps_the_current_one_if_the_new_one_is_broken(studio, tmp_path):
    bad = tmp_path / "bad.pupp"
    bad.mkdir()
    (bad / "puppet.toml").write_text("format = 1\nartwork = 'missing.svg'\n")
    before = (studio.puppet_path, studio.takes_dir)
    with pytest.raises(Exception):
        studio.open_puppet(bad)
    assert (studio.puppet_path, studio.takes_dir) == before


def test_import_over_http(studio, tmp_path):
    httpd, url = start_background(studio)
    try:
        req = urllib.request.Request(url + "api/import", data=_bot_puppet(tmp_path),
                                     headers={"X-Filename": "Bot%20Two.puppet"})
        r = json.loads(urllib.request.urlopen(req).read())
        assert r["ok"] and r["puppet"] == "Bot_Two.pupp" and "issues" in r["check"]
        assert json.loads(urllib.request.urlopen(url + "api/check").read())["source"].endswith("Bot_Two.pupp")
        bad = urllib.request.Request(url + "api/import", data=b"nope", headers={"X-Filename": "a.puppet"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(bad)
        assert e.value.code == 400 and "zip" in json.loads(e.value.read())["error"]
        cross = urllib.request.Request(url + "api/import", data=b"PK", headers={"Origin": "http://evil.example"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(cross)
        assert e.value.code == 403
    finally:
        httpd.shutdown()
