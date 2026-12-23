"""Check a puppet's rig: what is missing, misnamed or misplaced.

    manim-puppet check Character.pupp

or from Python::

    from manim_puppet.check import check
    report = check("Character.pupp")
    print(report)            # or report.errors, report.warnings, report.ok

A puppet loads even when parts of its rig are missing: a face without
eyebrows simply has no eyebrow motion. That is often what you want, but a
misspelt layer name or a handle in the wrong place fails just as quietly.
The check lists, with a hint for each:

* **errors**: the puppet does not load, a setting has the wrong type, a take
  cannot be read;
* **warnings**: likely mistakes: a setting name nothing reads (with the name
  it probably meant), a feature found on one side only, a limb with layers
  but no handles, a handle far from its layer, a mouth missing shapes,
  layer names used twice;
* **notes**: things that are fine if intended: a puppet with no eyebrows at
  all, a mouth without the extra shapes, unnamed layers.
"""
from __future__ import annotations

import difflib
import json
import re
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import bundle as _bundle
from .naming import LIMB_TEMPLATES, ROLE_NAMES, VISEME_FALLBACKS, VISEMES, canonical_viseme, norm

ERROR, WARNING, NOTE = "error", "warning", "note"
_ORDER = {ERROR: 0, WARNING: 1, NOTE: 2}


@dataclass
class Issue:
    level: str          #: ``"error"``, ``"warning"`` or ``"note"``
    message: str
    hint: str = ""
    where: str = ""     #: ``puppet.toml [limits]``, a layer name, a take file...

    def __str__(self) -> str:
        head = f"{self.where}: {self.message}" if self.where else self.message
        return head + (f"\n      hint: {self.hint}" if self.hint else "")


@dataclass
class Report:
    source: str
    issues: list[Issue] = field(default_factory=list)
    #: what was recognised, for the summary line (roles, visemes, limbs...)
    found: dict = field(default_factory=dict)

    def add(self, level, message, hint="", where=""):
        for i in self.issues:                  # the same thing in several places: say it once
            if (i.level, i.message, i.hint) == (level, message, hint):
                if where and where not in i.where.split(", "):
                    i.where = f"{i.where}, {where}" if i.where else where
                return
        self.issues.append(Issue(level, message, hint, where))

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.level == ERROR]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.level == WARNING]

    @property
    def notes(self) -> list[Issue]:
        return [i for i in self.issues if i.level == NOTE]

    @property
    def ok(self) -> bool:
        """No errors (warnings and notes allowed)."""
        return not self.errors

    def to_dict(self) -> dict:
        return {"source": self.source, "ok": self.ok, "found": self.found,
                "issues": [asdict(i) for i in sorted(self.issues, key=lambda i: _ORDER[i.level])]}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def __str__(self) -> str:
        lines = [f"Checking {self.source}"]
        if self.found:
            lines.append("  found: " + "; ".join(f"{k} {v}" for k, v in self.found.items()))
        mark = {ERROR: "ERROR  ", WARNING: "warning", NOTE: "note   "}
        for i in sorted(self.issues, key=lambda i: _ORDER[i.level]):
            lines.append(f"  {mark[i.level]} {i}")
        n = lambda k, w: f"{k} {w}{'' if k == 1 else 's'}"
        lines.append(f"{n(len(self.errors), 'error')}, {n(len(self.warnings), 'warning')}, "
                     f"{n(len(self.notes), 'note')}"
                     + ("" if self.issues else ": the rig looks complete"))
        return "\n".join(lines)


# ----------------------------------------------------------------- the settings
def _schema() -> dict:
    """Setting -> keys it accepts (``None``: any key; a dict: a table of tables)."""
    from .dangle import DangleSettings
    from .idle import IdleSettings
    from .puppet import EXTRA_STRENGTH, Puppet
    from .tracks import Pose

    pose = set(Pose.numeric_fields())
    limb = {"segments", "joints", "effector", "attach", "bend"}
    return {
        "format": "value", "svg": "value", "height": "value",
        "strength": pose | set(EXTRA_STRENGTH),
        "limits": pose,
        "ranges": {"brow", "brow_down", "brow_angle", "brow_link", "parallax", "nod", "gaze",
                   "view_threshold", "breathe"},
        "breathe": {"enabled", "rate", "layer", "layers"},
        "body": set(Puppet.BODY_DEFAULTS),
        "idle": set(IdleSettings.keys()) | {"enabled"},
        "deform": {"layers", "auto", "sticks", "resolution", "iterations"},
        "layers": set(ROLE_NAMES),
        "visemes": None,
        "handles": "value",
        "rig": {"handles"},
        "limbs": {"*": limb},
        "dangle": {"*": limb | set(DangleSettings.keys()) | {"limb"}},
    }


#: settings whose values must be numbers
_NUMERIC = ("strength", "limits", "ranges", "body")
#: settings where the puppet refuses a key it does not know (it will not load)
_STRICT = ("strength", "limits", "idle", "body", "dangle")


def _did_you_mean(word, choices) -> str:
    close = difflib.get_close_matches(word, sorted(choices), n=1, cutoff=0.6)
    return f" (did you mean {close[0]!r}?)" if close else ""


def _check_settings(cfg: dict, r: Report) -> None:
    schema = _schema()
    for key, value in cfg.items():
        where = "puppet.toml"
        if key not in schema:
            r.add(WARNING, f"unknown setting {key!r}{_did_you_mean(key, schema)}; nothing reads it",
                  where=where)
            continue
        allowed = schema[key]
        if allowed == "value" or allowed is None:
            continue
        if not isinstance(value, dict):
            r.add(ERROR, f"[{key}] should be a table, not {type(value).__name__}", where=where)
            continue
        if "*" in allowed:                           # [limbs.<name>], [dangle.<name>]
            for name, spec in value.items():
                if not isinstance(spec, dict):
                    r.add(ERROR, f"[{key}.{name}] should be a table", where=where)
                    continue
                for k in spec:
                    if k not in allowed["*"]:
                        r.add(ERROR if key in _STRICT else WARNING, f"unknown setting {k!r}{_did_you_mean(k, allowed['*'])}",
                              where=f"{where} [{key}.{name}]")
            continue
        for k, v in value.items():
            if k not in allowed:
                hint = ("pose channels: " + ", ".join(sorted(allowed))) if key in ("limits", "strength") else ""
                r.add(ERROR if key in _STRICT else WARNING,
                      f"unknown setting {k!r}{_did_you_mean(k, allowed)}", hint, where=f"{where} [{key}]")
            elif key in _NUMERIC and (isinstance(v, bool) or not isinstance(v, (int, float))):
                r.add(ERROR, f"{k} should be a number, not {v!r}", where=f"{where} [{key}]")
    for v in cfg.get("visemes", {}) if isinstance(cfg.get("visemes"), dict) else []:
        if canonical_viseme(v) is None:
            r.add(WARNING, f"{v!r} is not a mouth shape{_did_you_mean(v, VISEMES)}",
                  "mouth shapes: " + ", ".join(VISEMES), where="puppet.toml [visemes]")


# ------------------------------------------------------------------ the artwork
_FEATURES = {      # feature: (left role, right role, what it drives)
    "eyebrows": ("left_eyebrow", "right_eyebrow", "eyebrow motion"),
    "eyes": ("left_eye", "right_eye", "eye motion"),
    "pupils": ("left_pupil", "right_pupil", "gaze"),
    "eyeballs": ("left_eyeball", "right_eyeball", "gaze"),
    "blinks": ("left_blink", "right_blink", "blinking"),
}
_AUTO_NAME = re.compile(r"^(g|path|layer|group|rect|ellipse|circle|polygon|svg|use|shape)[ _-]?\d+$", re.I)


def _label(role: str) -> str:
    """``left_eyebrow`` -> ``Left Eyebrow`` (the layer name it looks for)."""
    return " ".join(w.capitalize() for w in role.split("_"))


def _check_artwork(p, cfg: dict, r: Report) -> None:
    head = p.head_size
    views = len(p.views)

    # head, body, mouth
    if "head" not in p.roles:
        r.add(WARNING, "no Head layer: the head will not move, tilt or turn",
              'name the group with the face "Head", or map it: [layers] head = "..."')
    if "mouth" not in p.roles:
        r.add(WARNING, "no Mouth layer: lip sync will do nothing",
              'put the mouth shapes in a group named "Mouth", or map it: [layers] mouth = "..."')
    if "body" not in p.roles:
        r.add(NOTE, "no Body layer: the body is the rest of the artwork",
              'name the group with the torso and limbs "Body" for body follow and breathing')

    # paired face features
    for feature, (left, right, drives) in _FEATURES.items():
        has = [role in p.roles for role in (left, right)]
        if all(has):
            continue
        if feature in ("pupils", "eyeballs"):    # gaze moves pupils, or else eyeballs
            other = "eyeballs" if feature == "pupils" else "pupils"
            if not any(has) and any(role in p.roles for role in _FEATURES[other][:2]):
                continue
            if not any(has) and feature == "eyeballs":
                continue                          # reported once, under pupils
        if any(has):
            missing = _label(right if has[0] else left)
            found = _label(left if has[0] else right)
            r.add(WARNING, f"{feature}: found {found} but no {missing}",
                  f'name the layer "{missing}", or map it: [layers] {right if has[0] else left} = "..."')
        else:
            names = f"{_label(left)}, {_label(right)}"
            if feature == "pupils":
                names += ", or Left Eyeball, Right Eyeball"
            r.add(NOTE, f"no {feature} ({names}): no {drives}")

    # Head and Body are one layer each: other visible layers with the name are ignored
    # (face features animate every copy, one per head view or alternative head)
    for role in ("head", "body"):
        if role in (cfg.get("layers") or {}):
            continue
        keys = dict.fromkeys(k for n in ROLE_NAMES[role] for k in p._by_norm.get(norm(n), [])
                             if k not in p._rest_hidden and k not in p._handle_keys)
        if len(keys) > 1:
            r.add(WARNING, f"{len(keys)} visible layers are named {_label(role)!r}; only the first moves as the {role}",
                  f'rename the others, or map the right one: [layers] {role} = "..."')

    # mouth shapes
    for mouth, visemes in p.mouths.items() or ():
        where = p.nodes[mouth].name or "Mouth"
        core = [v for v in VISEMES if v not in ("Smile", "Surprised")]
        missing = [v for v in core if v not in visemes]
        if missing:
            using = {v: next((f for f in VISEME_FALLBACKS.get(v, []) if f in visemes), None)
                     for v in missing}
            r.add(WARNING, f"missing mouth shapes {', '.join(missing)}",
                  "lip sync shows " + ", ".join(f"{u or 'nothing'} for {v}" for v, u in using.items())
                  + "; add layers with these names to the mouth", where=where)
        extra = [v for v in ("Smile", "Surprised") if v not in visemes]
        if extra and not missing:
            r.add(NOTE, f"no {' or '.join(extra)} mouth shape (used for expressions only)", where=where)
        known = set(visemes.values()) | p._handle_keys
        odd = [p.nodes[c].name for c in p.nodes[mouth].children
               if c not in known and p.nodes[c].name]
        if odd:
            r.add(NOTE, f"layers not used as mouth shapes: {', '.join(odd)}",
                  "if they are mouth shapes, rename them (Aa, D, Ee, F, L, M, Oh, R, S, Uh, W-Oo, "
                  "Neutral) or map them: [visemes] Aa = \"...\"", where=where)
    for mouth in p.role_keys.get("mouth", []):
        if mouth not in p.mouths:
            r.add(WARNING, "a mouth with no mouth shapes in it",
                  "name its layers Aa, D, Ee, F, L, M, Oh, R, S, Uh, W-Oo, Neutral",
                  where=p.nodes[mouth].name or "Mouth")
    if len({frozenset(v) for v in p.mouths.values()}) > 1:
        r.add(NOTE, "the mouths of the head views have different shapes: "
              + "; ".join(f"{p.nodes[m].name}: {len(v)}" for m, v in p.mouths.items()))

    # names in the settings that the artwork does not have
    for v, layer in (cfg.get("visemes") or {}).items():
        if not any(p.find(layer, within=m) for m in p.role_keys.get("mouth", [])):
            r.add(WARNING, f"{v} = {layer!r}: no layer {layer!r} in the mouth", where="puppet.toml [visemes]")
    for name in cfg.get("handles") or []:
        if norm(name) not in p.handles:
            r.add(WARNING, f"handle {name!r} is not in the artwork", where="puppet.toml handles")

    # head views
    if views:
        have = set(p.views)
        if not have & {"frontal", "front"}:
            r.add(WARNING, "head views without a Frontal view: the head shows a side view at rest",
                  'name the front-facing view "Frontal"')
        for a, b in (("leftprofile", "rightprofile"), ("leftquarter", "rightquarter")):
            if (a in have) != (b in have):
                r.add(NOTE, f"only one of {_label(a.replace('left', 'left_'))!r} and "
                      f"{_label(b.replace('right', 'right_'))!r}: turning the other way shows the nearest view")

    # limbs: layers without handles, handles far from their layers
    for tname, t in LIMB_TEMPLATES.items():
        for side in ("left", "right"):
            name = tname.format(side=side)
            f = lambda names: [n.format(side=side) for n in names]
            segs = [p._first(f(s), groups_only=True) for s in t["segments"]]
            if not any(segs):
                continue
            need = [f(j) for j in t["joints"]] + [f(t["effector"])]
            missing = [_label(names[0].replace(side, side + "_")) for names in need
                       if not any(norm(n) in p.handles for n in names)]
            found = ", ".join(p.nodes[k].name for k in segs if k)
            add = ("add small shapes named "
                   + ", ".join(repr(m) for m in missing)
                   + " at the joints, or place them in the studio's rigging editor")
            if name not in p.limbs:
                r.add(WARNING, f"{name}: found {found} but not every segment layer, so it will not bend",
                      "name the segments " + " and ".join(repr(_label(s_[0].format(side=side + "_")))
                                                          for s_ in t["segments"]))
            elif missing:
                r.add(WARNING, f"{name}: no {', '.join(missing)} handle: the joints are guessed "
                      "from the layers' shapes", add)

    for name, limb in p.limbs.items():
        if limb.mesh is not None or not limb.segments:
            continue
        J = np.asarray(limb.rest_joints)[:, :2]
        lengths = np.linalg.norm(np.diff(J, axis=0), axis=1)
        if np.any(lengths < 0.02 * head):
            r.add(ERROR, f"limb {name}: two of its handles are in the same place",
                  "move the joint handles apart (shoulder, elbow, wrist...)")
        for i, seg in enumerate(limb.segments):
            b = p._rest_bounds(seg)
            if b is None:
                continue
            lo, hi = np.asarray(b[0])[:2], np.asarray(b[1])[:2]
            pad = 0.15 * head
            for j, label in ((i, "start"), (i + 1, "end")):
                q = J[j]
                if np.any(q < lo - pad) or np.any(q > hi + pad):
                    r.add(WARNING, f"limb {name}: the handle at the {label} of {p.nodes[seg].name!r} "
                          "is outside that layer",
                          "move the handle onto the joint (the studio's rigging editor shows them)")

    # swap sets
    for key in p.swap_sets.values():
        opts = [c for c in p.nodes[key].children if c not in p._handle_keys]
        if len(opts) < 2:
            r.add(WARNING, "a swap set with one option", where=p.nodes[key].name)

    # unnamed layers
    auto = [n.name for n in p.nodes.values() if n.tag == "g" and n.name and _AUTO_NAME.match(n.name)]
    blank = sum(1 for k, n in p.nodes.items() if n.tag == "g" and not n.name and n.parent is not None)
    if auto or blank:
        r.add(NOTE, f"{len(auto) + blank} groups have no real name"
              + (f" (e.g. {', '.join(auto[:3])})" if auto else ""),
              "name the groups you want to rig; unnamed ones just move with their parent")

    r.found = {
        "parts": ", ".join(_label(k) for k in p.roles) or "none",
        "mouth shapes": len(p.visemes),
        "head views": views,
        "limbs": ", ".join(p.limbs) or "none",
        "swap sets": len(p.swap_sets),
    }


# -------------------------------------------------------------------- the files
def _check_takes(folder: Path, r: Report) -> None:
    from .tracks import MotionTrack, VisemeTrack

    for sub in (_bundle.TAKES, _bundle.AUDIO):
        for path in sorted((folder / sub).glob("*.json")) if (folder / sub).is_dir() else []:
            kind = VisemeTrack if path.name.endswith(".visemes.json") else MotionTrack
            try:
                kind.load(path)
            except Exception as exc:          # noqa: BLE001 - report anything
                r.add(ERROR, f"cannot read: {exc}", "re-record it, or delete the file",
                      where=f"{sub}/{path.name}")


def check(source) -> Report:
    """Check a puppet (``.pupp`` bundle, ``.toml`` or ``.svg``)."""
    from .puppet import Puppet

    source = Path(source)
    r = Report(str(source))
    cfg: dict = {}
    folder = None
    if not source.exists():
        r.add(ERROR, "no such file or folder")
        return r
    try:
        if source.is_dir() or source.suffix.lower() == _bundle.SUFFIX:
            folder = _bundle.open_bundle(source)
            cfg = tomllib.loads((folder / _bundle.MANIFEST).read_text())
        elif source.suffix.lower() == ".toml":
            cfg = tomllib.loads(source.read_text())
    except tomllib.TOMLDecodeError as exc:
        r.add(ERROR, f"puppet.toml is not valid TOML: {exc}")
        return r
    except Exception as exc:                  # noqa: BLE001
        r.add(ERROR, str(exc))
        return r

    _check_settings(cfg, r)
    if folder is not None:
        _check_takes(folder, r)
    try:
        puppet = Puppet(source)
    except Exception as exc:                  # noqa: BLE001
        first = " (fix the errors above first)" if r.errors else ""
        r.add(ERROR, f"the puppet does not load{first}: {exc}")
        return r
    _check_artwork(puppet, cfg, r)
    return r
