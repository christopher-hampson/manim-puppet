"""Character Animator import: a tiny synthetic .puppet and the .arf take reader."""

import struct
import zipfile
import zlib
from pathlib import Path

import numpy as np
import pytest
import zstandard

from manim_puppet import MotionTrack, Puppet
from manim_puppet.ch_import import AIParser, import_puppet, infer_arm_handles, read_ai_native
from manim_puppet.ch_take import read_take, take_to_motion

EXAMPLES = Path(__file__).parents[1] / "examples"


def _rect(x0, y0, x1, y1, rgb=(0.8, 0.6, 0.4)):
    r, g, b = rgb
    return (f"0 0 0 0 {r} {g} {b} Xa\n{x0} {y0} m\n{x1} {y0} L\n{x1} {y1} L\n{x0} {y1} L\n"
            f"{x0} {y0} L\nf\n")


def _name(n):
    return f"%_/ArtDictionary :\n%_/XMLUID : ({n}) ; (AI10_ArtUID) ,\n%_;\n%_\n"


def _group(name, body, hidden=False):
    return ("1 Xw\n" if hidden else "0 Xw\n") + "u\n" + body + "U\n" + _name(name)


def _bot_stream():
    """Native art of a small robot: head with a two-viseme mouth and a right arm."""
    mouth = _group("Mouth", _group("Neutral", _rect(90, 150, 110, 152))
                   + _group("Aa", _rect(92, 140, 108, 152), hidden=True))
    head = _group("Head", _rect(70, 130, 130, 190) + mouth)
    arm = _group("+Rhand", _rect(42, 40, 58, 120, (0.3, 0.3, 0.8)) + _name("upper arm")
                 + _rect(42, -40, 58, 50, (0.3, 0.3, 0.9)) + _name("forearm")
                 + _rect(38, -60, 62, -36, (1, 0.8, 0.6)) + _name("hand"))
    body = _group("Body", _rect(60, 0, 140, 125, (0.2, 0.5, 0.3)) + arm)
    return ("%AI5_BeginLayer\n1 1 1 1 0 0 1 0 79 128 255 0 50 0 Lb\n(Bot) Ln\n0 A\n"
            + _group("+Bot", body + head) + "LB\n%AI5_EndLayer--\n")


def _fake_ai(text: str) -> bytes:
    data = b"%AI24_ZStandard_Data" + zstandard.ZstdCompressor().compress(text.encode("latin1"))
    return (b"%PDF-1.6\n1 0 obj\n<< /AIPrivateData1 2 0 R >>\nendobj\n"
            + b"2 0 obj\n<< /Length %d >>\nstream\n" % len(data) + data
            + b"\nendstream\nendobj\n%%EOF\n")


def test_older_illustrator_files_and_several_layers():
    """Illustrator CS6 puts a plain header before zlib data; every top layer counts."""
    from manim_puppet.naming import canonical_viseme

    layers = ("%AI5_BeginLayer\n1 1 1 1 0 0 1 0 79 128 255 0 50 0 Lb\n(Layer 2) Ln\n0 A\nLB\n%AI5_EndLayer--\n"
              "%AI5_BeginLayer\n1 1 1 1 0 0 1 0 79 128 255 0 50 0 Lb\n(+Flame) Ln\n"
              "%AI5_BeginLayer\n0 1 1 1 0 0 1 9 255 102 0 0 50 0 Lb\n(Sketch) Ln\n" + _rect(0, 0, 5, 5)
              + "LB\n%AI5_EndLayer--\n" + _rect(0, 0, 10, 20) + "LB\n%AI5_EndLayer--\n")
    text = "%%BoundingBox: 0 0 10 20\n%AI7_Thumbnail: 1 1 8\n" + layers
    head, tail = text.split("%AI5_BeginLayer", 1)
    data = (head.encode() + b"%AI12_CompressedData"
            + zlib.compress(("%AI5_BeginLayer" + tail).encode("latin1")))
    ai = (b"%PDF-1.5\n1 0 obj\n<< /AIPrivateData1 2 0 R >>\nendobj\n"
          + b"2 0 obj\n<< /Length %d >>\nstream\n" % len(data) + data + b"\nendstream\nendobj\n%%EOF\n")
    tree = AIParser(read_ai_native(ai)).parse()
    tops = [a.name for a in tree.children]
    assert tops == ["Layer 2", "+Flame"]
    flame = tree.children[1]
    assert flame.children[0].name == "Sketch" and flame.children[0].hidden      # sublayer, hidden
    assert flame.children[1].kind == "path"
    # duplicated layers keep their mouth shape: "Ah 2", "Oh copy"
    assert [canonical_viseme(n) for n in ("Ah 2", "Oh copy", "W-Oo copy 3", "Layer 2")] == ["Aa", "Oh", "W-Oo", None]


def test_native_stream_round_trip():
    text = _bot_stream()
    assert read_ai_native(_fake_ai(text)).strip() == text.strip()


def test_parser_keeps_names_and_hidden_layers():
    tree = AIParser(_bot_stream()).parse()
    names = {}

    def walk(a):
        names[a.name] = a
        for c in a.children:
            walk(c)
    walk(tree)
    assert {"+Bot", "Body", "Head", "Mouth", "Neutral", "Aa", "+Rhand", "forearm"} <= set(names)
    assert names["Aa"].hidden and not names["Neutral"].hidden


def test_arm_handles_are_inferred():
    tree = AIParser(_bot_stream()).parse()
    joints = infer_arm_handles(tree)["Right"]
    # upper arm spans y 40..120, forearm -40..50 (x centred on 50)
    assert joints["Shoulder"][1] > joints["Elbow"][1] > joints["Wrist"][1]
    assert 100 < joints["Shoulder"][1] < 120
    assert 30 < joints["Elbow"][1] < 60
    assert -40 < joints["Wrist"][1] < -15
    for x, _ in joints.values():
        assert abs(x - 50) < 3


def test_import_puppet_archive(tmp_path):
    src = tmp_path / "Bot.puppet"
    with zipfile.ZipFile(src, "w") as z:
        z.writestr("Bot.ai", _fake_ai(_bot_stream()))
    out = tmp_path / "Bot.pupp"
    import_puppet(src, out, height=4)
    for name in ("artwork.svg", "puppet.toml", "source/Bot.ai"):
        assert (out / name).is_file()
    p = Puppet(out)
    assert p.height == pytest.approx(4, rel=0.05)
    assert set(p.visemes) == {"Neutral", "Aa"}
    assert "right_arm" in p.limbs and p.limbs["right_arm"].mesh is not None
    aa = p.layer("Aa")[0]
    assert max(aa.get_fill_opacities()) == 0          # hidden by default
    p.set_pose(viseme="Aa")
    assert max(aa.get_fill_opacities()) > 0
    # the arm bends: pinning the hand moves it
    end = p.limb_rest_end("right_arm")
    p.pin("right_arm", end + np.array([-0.8, 0.8, 0]))
    assert np.linalg.norm(p.limb_end("right_arm") - (end + np.array([-0.8, 0.8, 0]))) < 0.05


# -- .arf reader on a synthetic take -----------------------------------------
def _chunk(tag, body, container=False):
    pad = (-len(body)) % 8
    return ((b"<" if container else b"[") + b"\0" + tag + b"\0\0" + struct.pack(">Q", len(body))
            + body + b"\0" * pad + b"]\0" + tag + b"\0\0")


def _arf(channels, frames):
    def s(x):
        b = x.encode()
        return struct.pack(">Q", len(b)) + b
    chn = b"".join(_chunk(b"ChkA", s(n)) + _chunk(b"ChkV", struct.pack(">I", i))
                   for i, n in enumerate(channels))
    frs = b""
    for t0, t1, vals in frames:
        curves = b""
        for i, pair in enumerate(vals):
            if pair is None:                                    # a channel with no curve here
                curves += _chunk(b"FCIL", _chunk(b"FCIA", struct.pack(">I", i))
                                 + _chunk(b"CrvA", struct.pack(">Q", 0)), True)
                continue
            v0, v1 = pair
            seg = np.array([[t0, v0], [t0 + (t1 - t0) / 3, v0], [t0 + 2 * (t1 - t0) / 3, v1],
                            [t1, v1]], "<f8")
            crv = struct.pack(">Q", 1) + seg.tobytes()
            curves += _chunk(b"FCIL", _chunk(b"FCIA", struct.pack(">I", i))
                             + _chunk(b"FCTA", b"\1") + _chunk(b"CrvA", crv), True)
        frs += _chunk(b"FrmL", _chunk(b"FrmA", s(str(t0))) + _chunk(b"FrCL", curves, True), True)
    body = _chunk(b"FrmS", frs, True) + _chunk(b"ChnL", chn, True)
    return _chunk(b"EGRF", body, True)


def test_arf_take(tmp_path):
    base = "BehaviorOutput/Adobe.FaceTracker2.js/cameraInput/TIB1/Filtered/Head/Head/"
    names = [base + "Orient/Z", base + "LeftEyebrow", base + "LeftEyelid"]
    frames = [(100.0, 100.5, [(0, 0), (1, 1), (1.7, 1.7)]),
              (100.5, 101.0, [(0, 0.1), (1, 1.05), (1.7, 0.6)]),   # blink at the end
              (101.0, 101.5, [(0.1, 0.1), (1.05, 1.05), (0.6, 1.7)])]
    path = tmp_path / "t.arf"
    path.write_bytes(_arf(names, frames))
    chans = read_take(path)
    assert set(chans) == set(names)
    t, v = chans[base + "Orient/Z"]
    assert t[0] == 0 and t[-1] == pytest.approx(1.5)
    track = take_to_motion(path)
    assert track.duration == pytest.approx(1.5, abs=0.05)
    blink = track.channels["blink_left"]
    assert blink[np.argmin(np.abs(track.times - 1.0))] > 0.9
    assert blink[0] == 0
    assert track.channels["head_tilt"][-1] > track.channels["head_tilt"][0]


def test_arf_take_with_an_empty_curve(tmp_path):
    """A frame can hold a channel with no curve segments: it is skipped."""
    base = "BehaviorOutput/Adobe.FaceTracker2.js/cameraInput/TIB1/Filtered/Head/Head/"
    names = [base + "Orient/Z", base + "LeftEyebrow"]
    path = tmp_path / "e.arf"
    path.write_bytes(_arf(names, [(10.0, 10.5, [(0, 1), None]), (10.5, 11.0, [(1, 0), (1, 1)])]))
    chans = read_take(path)
    t, v = chans[base + "Orient/Z"]
    assert t[0] == 0 and t[-1] == pytest.approx(1.0)
    assert chans[base + "LeftEyebrow"][0][0] == pytest.approx(0.5)
