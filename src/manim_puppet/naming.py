"""Layer-name conventions.

The defaults follow Adobe Character Animator's layer names ("Head", "Mouth",
"Left Eyebrow", "Left Pupil", "Left Blink", the viseme names, ...), so artwork
rigged for Character Animator mostly works unchanged. Names are compared after
:func:`norm`, so ``"Left Eyebrow"``, ``"left_eyebrow"``, ``"LeftEyebrow"`` and
Illustrator's ``"Left_x20_Eyebrow"`` are all the same name.
"""

from __future__ import annotations

import re

_ILLUSTRATOR_ESCAPE = re.compile(r"_x([0-9A-Fa-f]{2})_")
_ILLUSTRATOR_DUP = re.compile(r"_\d+_$")


def decode_name(raw: str) -> str:
    """Undo Illustrator's id escaping (``Left_x20_Eye_1_`` -> ``Left Eye``)."""
    name = _ILLUSTRATOR_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), raw)
    name = _ILLUSTRATOR_DUP.sub("", name)
    return name.strip()


def norm(name: str | None) -> str:
    """Canonical comparison key: lower case, letters and digits only.

    A leading ``+`` (Character Animator's "independent" marker) is ignored.
    """
    if not name:
        return ""
    return re.sub(r"[^a-z0-9]", "", decode_name(name).lower())


# --------------------------------------------------------------------------
# Visemes
# --------------------------------------------------------------------------

#: Character Animator's mouth shapes, in canonical spelling.
VISEMES = (
    "Neutral", "Aa", "D", "Ee", "F", "L", "M", "Oh", "R", "S", "Uh", "W-Oo",
    "Smile", "Surprised",
)

_VISEME_ALIASES = {
    "neutral": "Neutral", "rest": "Neutral", "closed": "Neutral", "x": "Neutral",
    "aa": "Aa", "ah": "Aa", "a": "Aa",
    "d": "D", "dt": "D", "t": "D",
    "ee": "Ee", "e": "Ee",
    "f": "F", "fv": "F", "v": "F",
    "l": "L", "th": "L",
    "m": "M", "mbp": "M", "b": "M", "p": "M",
    "oh": "Oh", "o": "Oh",
    "r": "R",
    "s": "S", "sz": "S", "z": "S",
    "uh": "Uh", "u": "Uh",
    "woo": "W-Oo", "wo": "W-Oo", "w": "W-Oo", "oo": "W-Oo", "wq": "W-Oo",
    "smile": "Smile",
    "surprised": "Surprised", "surprise": "Surprised",
}

#: When a puppet lacks a mouth shape, try these in order.
VISEME_FALLBACKS = {
    "Aa": ["Oh", "Uh", "D"],
    "D": ["S", "Ee", "Uh"],
    "Ee": ["D", "S", "Aa"],
    "F": ["S", "M"],
    "L": ["D", "Uh", "Aa"],
    "M": ["Neutral"],
    "Oh": ["W-Oo", "Uh", "Aa"],
    "R": ["Uh", "Oh", "W-Oo"],
    "S": ["D", "Ee"],
    "Uh": ["Oh", "Aa", "D"],
    "W-Oo": ["Oh", "Uh"],
    "Smile": ["Neutral"],
    "Surprised": ["Oh", "Aa"],
    "Neutral": ["M"],
}


_DUPLICATE = re.compile(r"(\s+copy)?(\s+\d+)?$", re.I)


def canonical_viseme(name: str | None) -> str | None:
    """Map a layer or track name to a canonical viseme, or ``None``.

    Illustrator's names for duplicated layers count too: ``"Ah 2"``,
    ``"Oh copy"`` and ``"Oh copy 3"`` are ``Aa`` and ``Oh``."""
    v = _VISEME_ALIASES.get(norm(name))
    if v is None and name:
        v = _VISEME_ALIASES.get(norm(_DUPLICATE.sub("", decode_name(name))))
    return v


# --------------------------------------------------------------------------
# Face / body roles
# --------------------------------------------------------------------------

#: role -> accepted (normalized) layer names, first match wins.
ROLE_NAMES: dict[str, tuple[str, ...]] = {
    "head": ("head",),
    "body": ("body",),
    "mouth": ("mouth",),
    "nose": ("nose",),
    "left_eyebrow": ("lefteyebrow", "leftbrow"),
    "right_eyebrow": ("righteyebrow", "rightbrow"),
    "left_eye": ("lefteye",),
    "right_eye": ("righteye",),
    "left_pupil": ("leftpupil", "leftiris"),
    "right_pupil": ("rightpupil", "rightiris"),
    "left_eyeball": ("lefteyeball", "lefteyewhite", "lefteyewhites"),
    "right_eyeball": ("righteyeball", "righteyewhite", "righteyewhites"),
    "left_blink": ("leftblink", "lefteyelid", "lefteyeclosed"),
    "right_blink": ("rightblink", "righteyelid", "righteyeclosed"),
}

#: Face features that slide sideways when the head turns (parallax amount).
PARALLAX = {
    "nose": 1.0, "mouth": 0.8, "left_eye": 0.6, "right_eye": 0.6,
    "left_eyebrow": 0.6, "right_eyebrow": 0.6,
}

#: Default limb rigs. Each segment lists accepted layer names; joints are the
#: handle (marker) names at the segment's root; ``effector`` is the handle at
#: the tip of the chain.
LIMB_TEMPLATES = {
    "{side}_arm": {
        "segments": [("{side}upperarm", "{side}arm1", "{side}bicep"),
                     ("{side}forearm", "{side}lowerarm", "{side}arm2")],
        "joints": [("{side}shoulder",), ("{side}elbow",)],
        "effector": ("{side}wrist", "{side}hand"),
        "attach": [("{side}hand",)],
        "bend": -1,
    },
    "{side}_leg": {
        "segments": [("{side}thigh", "{side}upperleg", "{side}leg1"),
                     ("{side}shin", "{side}lowerleg", "{side}calf", "{side}leg2")],
        "joints": [("{side}hip",), ("{side}knee",)],
        "effector": ("{side}ankle", "{side}foot"),
        "attach": [("{side}foot",)],
        "bend": 1,
    },
}


def is_handle_name(n: str) -> bool:
    """Is this (normalized) name a handle/marker rather than artwork?

    Handles are the small shapes that mark joints and pivots; they are hidden
    when rendering. Recognised: anything ending in ``origin`` or ``pivot``,
    anything starting with ``handle``, and the joint names used by limbs.
    """
    if not n:
        return False
    if n.endswith("origin") or n.endswith("pivot") or n.startswith("handle"):
        return True
    for side in ("left", "right"):
        if n in {side + j for j in ("shoulder", "elbow", "wrist", "hip", "knee", "ankle")}:
            return True
    return False

#: Head Turner views and the ``head_turn`` value at which each one shows.
VIEW_NAMES = {
    "frontal": 0.0, "front": 0.0,
    "leftquarter": -0.5, "rightquarter": 0.5,
    "leftprofile": -1.0, "rightprofile": 1.0,
}

#: Layers that breathe (first match wins); a ``[breathe] layer`` overrides.
BREATHE_NAMES = ("breathe", "breathing", "chest", "jacket", "shirt", "torso", "upperbody", "body")

#: Default limits: largest distance from rest per pose channel. Head position
#: is in head heights; small values keep the head on the neck.
DEFAULT_LIMITS = {"head_x": 0.12, "head_y": 0.06, "head_tilt": 25.0, "body_tilt": 15.0}
