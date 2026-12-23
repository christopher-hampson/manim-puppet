"""manim-puppet check: rig validation."""
import json
import re
import shutil
from pathlib import Path

import pytest

from manim_puppet.check import check
from manim_puppet.cli import main

EXAMPLES = Path(__file__).parents[1] / "examples" / "assets"
SAM = EXAMPLES / "sam.pupp"


def sam_copy(tmp_path, art=None, toml=None):
    """A copy of Sam, its artwork and settings changed by ``art(svg)`` and ``toml(text)``."""
    dest = tmp_path / "sam.pupp"
    shutil.copytree(SAM, dest)
    if art:
        p = dest / "artwork.svg"
        p.write_text(art(p.read_text()))
    if toml:
        p = dest / "puppet.toml"
        p.write_text(toml(p.read_text()))
    return dest


def messages(report, level=None):
    return [str(i) for i in report.issues if level is None or i.level == level]


def has(report, level, *words):
    return any(all(w in m for w in words) for m in messages(report, level))


@pytest.mark.parametrize("name", ["sam.pupp", "ollie.pupp"])
def test_the_examples_are_complete(name):
    report = check(EXAMPLES / name)
    assert report.ok and not report.issues, str(report)
    assert report.found["limbs"]


def test_a_feature_on_one_side_only(tmp_path):
    report = check(sam_copy(tmp_path, art=lambda s: s.replace('"Right_Eyebrow"', '"Rigt_Eyebrow"')
                            .replace('"Right Eyebrow"', '"Rigt Eyebrow"')))
    assert has(report, "warning", "eyebrows", "found Left Eyebrow but no Right Eyebrow")


def test_a_limb_without_its_handles(tmp_path):
    drop = lambda s: re.sub(r'<circle id="Left_(Elbow|Wrist)"[^>]*/>', "", s)
    report = check(sam_copy(tmp_path, art=drop))
    assert has(report, "warning", "left_arm", "no Left Elbow, Left Wrist handle", "guessed")


def test_a_handle_away_from_its_layer(tmp_path):
    move = lambda s: s.replace('id="Left_Elbow" data-name="Left Elbow" cx="434.0" cy="606.0"',
                               'id="Left_Elbow" data-name="Left Elbow" cx="40.0" cy="40.0"')
    report = check(sam_copy(tmp_path, art=move))
    assert has(report, "warning", "limb left_arm", "outside that layer")


def test_missing_mouth_shapes_say_what_lip_sync_shows(tmp_path):
    report = check(sam_copy(tmp_path, art=lambda s: s.replace('id="Aa"', 'id="Ahh_shape"')
                            .replace('data-name="Aa"', 'data-name="Ahh shape"')))
    assert has(report, "warning", "missing mouth shapes Aa", "Oh for Aa")
    assert has(report, "note", "Ahh shape")


def test_settings_nothing_reads_get_a_suggestion(tmp_path):
    report = check(sam_copy(tmp_path, toml=lambda t: t + '\n[limit]\nhead_x = 0.1\n\n[deform]\nresolutoin = 3\n'))
    assert has(report, "warning", "unknown setting 'limit'", "did you mean 'limits'")
    assert has(report, "warning", "[deform]", "did you mean 'resolution'")
    assert report.ok                       # the puppet still loads: warnings, not errors
    strict = check(sam_copy(tmp_path / "b", toml=lambda t: t + '\n[idle]\nsped = 2\n'))
    assert has(strict, "error", "[idle]", "'sped'", "did you mean 'speed'")


def test_wrong_pose_channels_and_types_are_errors(tmp_path):
    def edit(t):
        t = re.sub(r"\[limits\]\n", "[limits]\nhead_z = 0.1\n", t)
        return re.sub(r"\nlag = [0-9.]+", '\nlag = "slow"', t)
    report = check(sam_copy(tmp_path, toml=edit))
    assert has(report, "error", "[limits]", "'head_z'", "did you mean 'head_")
    assert has(report, "error", "[body]", "lag should be a number")
    assert not report.ok


def test_names_in_the_settings_that_the_artwork_lacks(tmp_path):
    report = check(sam_copy(tmp_path, toml=lambda t: 'handles = ["Tail Tip"]\n' + t
                            + '\n[visemes]\nAa = "Big Open"\nOw = "Round"\n'))
    assert has(report, "warning", "handle 'Tail Tip' is not in the artwork")
    assert has(report, "warning", "Aa = 'Big Open'", "no layer")
    assert has(report, "warning", "'Ow' is not a mouth shape")


def test_a_puppet_that_does_not_load(tmp_path):
    bad = sam_copy(tmp_path, toml=lambda t: t + '\n[breathe]\nlayer = "Nothing Here"\n'
                   if "[breathe]" not in t else t.replace("[breathe]", '[breathe]\nlayer = "Nothing Here"'))
    report = check(bad)
    assert has(report, "error", "does not load", "Nothing Here")


def test_broken_toml_and_takes(tmp_path):
    report = check(sam_copy(tmp_path, toml=lambda t: t + "\n[limits\n"))
    assert has(report, "error", "not valid TOML")
    good = sam_copy(tmp_path / "b")
    (good / "takes" / "broken.motion.json").write_text("{not json")
    assert has(check(good), "error", "takes/broken.motion.json", "cannot read")
    assert has(check(tmp_path / "nowhere.pupp"), "error", "no such file")


def test_the_cli(tmp_path, capsys):
    main(["check", str(SAM)])
    assert "the rig looks complete" in capsys.readouterr().out
    bad = sam_copy(tmp_path, toml=lambda t: t + "\n[limitz]\nhead_x = 1\n")
    main(["check", str(bad)])                                   # warnings: fine
    with pytest.raises(SystemExit) as exc:
        main(["check", "--strict", str(bad)])                   # unless --strict
    assert exc.value.code == 1
    capsys.readouterr()
    main(["check", "--json", str(bad)])
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] and data["issues"][0]["level"] == "warning"
