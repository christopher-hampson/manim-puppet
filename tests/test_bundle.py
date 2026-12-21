"""``.pupp`` bundles: folder and zipped forms, pack/unpack, takes and audio."""

import shutil
import zipfile
from pathlib import Path

import pytest

from manim_puppet import Puppet
from manim_puppet.bundle import BundleError, is_bundle, pack, unpack
from manim_puppet.cli import main

SAM = Path(__file__).parents[1] / "examples" / "assets" / "sam.pupp"


@pytest.fixture(autouse=True)
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("MANIM_PUPPET_CACHE", str(tmp_path / "cache"))


def test_folder_bundle_loads_with_takes_and_audio():
    p = Puppet(SAM, breathing=False)
    assert p.bundle == SAM
    assert "hello" in p.takes
    assert p.take("hello").duration > 1
    assert p.audio("hello").name == "hello.mp3" == p.audio("hello.mp3").name
    with pytest.raises(KeyError):
        p.take("nope")


def test_pack_unpack_round_trip(tmp_path):
    packed = pack(SAM, tmp_path / "Sam.pupp")
    assert packed.is_file() and is_bundle(packed) and zipfile.is_zipfile(packed)
    with zipfile.ZipFile(packed) as z:
        names = set(z.namelist())
    assert {"puppet.toml", "artwork.svg", "takes/hello.motion.json", "audio/hello.mp3"} <= names
    assert not any("__pycache__" in n for n in names)

    # a zipped bundle opens directly (unpacked into the cache)
    p = Puppet(packed, breathing=False)
    assert p.bundle.is_dir() and p.bundle != SAM and p.take("hello").duration > 1

    out = unpack(packed, tmp_path / "unpacked" / "Sam.pupp")
    for f in SAM.rglob("*"):
        if f.is_file() and "__pycache__" not in f.parts:
            assert (out / f.relative_to(SAM)).read_bytes() == f.read_bytes()
    with pytest.raises(BundleError):
        unpack(packed, out)                      # exists
    unpack(packed, out, overwrite=True)


def test_pack_default_output_and_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    shutil.copytree(SAM, "Sam.pupp")
    main(["pack", "Sam.pupp"])
    assert Path("dist/Sam.pupp").is_file()
    shutil.rmtree("Sam.pupp")
    main(["unpack", "dist/Sam.pupp"])
    assert Path("Sam.pupp/puppet.toml").is_file()
    with pytest.raises(SystemExit):              # would overwrite the folder: refused
        main(["unpack", "dist/Sam.pupp"])
    assert "exists" in capsys.readouterr().err


def test_unsafe_or_incomplete_zips_are_refused(tmp_path):
    bad = tmp_path / "bad.pupp"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("puppet.toml", "format = 1\n")
        z.writestr("artwork.svg", "<svg/>")
        z.writestr("../escape.txt", "x")
    with pytest.raises(BundleError, match="unsafe"):
        unpack(bad, tmp_path / "out.pupp")
    assert not (tmp_path / "escape.txt").exists()

    empty = tmp_path / "empty.pupp"
    with zipfile.ZipFile(empty, "w") as z:
        z.writestr("readme.txt", "hi")
    with pytest.raises(BundleError, match="puppet.toml"):
        Puppet(empty)


def test_newer_format_is_refused(tmp_path):
    b = shutil.copytree(SAM, tmp_path / "Sam.pupp")
    toml = b / "puppet.toml"
    toml.write_text(toml.read_text().replace("format = 1", "format = 99"))
    with pytest.raises(BundleError, match="format 99"):
        Puppet(b)


def test_studio_saves_takes_into_the_bundle(tmp_path):
    pytest.importorskip("PIL")
    from manim_puppet.studio import Studio

    b = shutil.copytree(SAM, tmp_path / "Sam.pupp")
    s = Studio(b, camera=None, microphone=False, size=160, start_camera=False)
    assert s.takes_dir == b / "takes" and s.settings_path == b / "puppet.toml"
    code = s.take_code("hello")
    assert 'Puppet("Sam.pupp")' in code and 'sam.take("hello")' in code
    with pytest.raises(BundleError, match="unpack"):
        Studio(pack(b, tmp_path / "packed" / "Sam.pupp"), camera=None, microphone=False,
               start_camera=False)
