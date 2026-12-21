"""Generates sam.pupp/artwork.svg: Sam, an emoji-style example avatar.

Sam uses the standard layer names (see "Artwork conventions" in the README):

* a head with Frontal, Left Profile and Right Profile views, each with its own
  eyes (eyeball, pupil, blink), eyebrows, nose and a mouth with 14 visemes;
* arms built from Upper Arm, Forearm and Hand with Shoulder/Elbow/Wrist
  handles. Each hand is a swap set: Open, Fist and Point;
* a Jacket (breathes, follows the head) with lapels and a tee drawn on it;
* trousers and shoes in Legs.

Run ``python examples/assets/make_sam.py`` to rebuild the artwork.
"""
from pathlib import Path

import numpy as np

W = 600
SKIN, SKIN_SHADE = "#f5c9a0", "#e5ad80"
HAIR, HAIR_SHADE = "#3b4a63", "#2c384c"
JACKET, JACKET_SHADE, LAPEL = "#2a9d8f", "#22867a", "#5cbdb1"
SLEEVE = "#25907f"
TEE, TROUSERS, SHOE, SOLE = "#f4f1ea", "#3d4a57", "#e9603f", "#f6f6f6"
INK, WHITE, MOUTH, TONGUE = "#2b2b2b", "#ffffff", "#7a2e2e", "#e57373"
EYE_C = "#3b2a20"


def f(*v):
    return " ".join(f"{x:.1f}" for x in v)


def capsule(a, b, r, fill, **attrs):
    """A rounded bar from a to b."""
    a, b = np.array(a, float), np.array(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    n = np.array([-d[1], d[0]]) * r
    p1, p2, p3, p4 = a + n, b + n, b - n, a - n
    extra = "".join(f' {k.replace("_", "-")}="{v}"' for k, v in attrs.items())
    return (f'<path d="M{f(*p1)} L{f(*p2)} A{f(r, r)} 0 0 0 {f(*p3)} L{f(*p4)} '
            f'A{f(r, r)} 0 0 0 {f(*p1)} Z" fill="{fill}"{extra}/>')


def ell(cx, cy, rx, ry, fill, **attrs):
    extra = "".join(f' {k.replace("_", "-")}="{v}"' for k, v in attrs.items())
    return f'<ellipse cx="{cx:.1f}" cy="{cy:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" fill="{fill}"{extra}/>'


def path(d, fill="none", **attrs):
    extra = "".join(f' {k.replace("_", "-")}="{v}"' for k, v in attrs.items())
    return f'<path d="{d}" fill="{fill}"{extra}/>'


def handle(name, x, y):
    return f'<circle id="{name.replace(" ", "_")}" data-name="{name}" cx="{x:.1f}" cy="{y:.1f}" r="5" fill="#ff00ff"/>'


def group(name, *children, hidden=False):
    h = ' data-hidden="1"' if hidden else ""
    body = "\n".join(c for c in children if c)
    return f'<g id="{name.replace(" ", "_").replace("-", "_")}" data-name="{name}"{h}>\n{body}\n</g>'


def mirror_x(x):
    return W - x


# ------------------------------------------------------------------ mouths
def mouths(cx, cy, s=1.0, side=0):
    """The viseme set, centred at (cx, cy). side=-1/1 squeezes it for profiles."""
    k = 0.75 if side else 1.0

    def m(name, *parts, hidden=True):
        return group(name, *parts, hidden=hidden)

    def open_mouth(rx, ry, teeth=False, tongue=True, dy=0):
        parts = [ell(cx, cy + dy, rx * k * s, ry * s, MOUTH)]
        if tongue:
            parts.append(ell(cx, cy + dy + ry * 0.55 * s, rx * 0.55 * k * s, ry * 0.4 * s, TONGUE))
        if teeth:
            parts.append(path(f"M{f(cx - rx * 0.7 * k * s, cy + dy - ry * 0.62 * s)} "
                              f"L{f(cx + rx * 0.7 * k * s, cy + dy - ry * 0.62 * s)} "
                              f"L{f(cx + rx * 0.6 * k * s, cy + dy - ry * 0.25 * s)} "
                              f"L{f(cx - rx * 0.6 * k * s, cy + dy - ry * 0.25 * s)} Z", WHITE))
        return parts

    smile = path(f"M{f(cx - 30 * k * s, cy - 6 * s)} Q{f(cx, cy + 18 * s)} {f(cx + 30 * k * s, cy - 6 * s)}",
                 stroke=INK, stroke_width=f"{6 * s:.1f}", stroke_linecap="round")
    big = path(f"M{f(cx - 36 * k * s, cy - 8 * s)} Q{f(cx, cy + 40 * s)} {f(cx + 36 * k * s, cy - 8 * s)} "
               f"Q{f(cx, cy + 6 * s)} {f(cx - 36 * k * s, cy - 8 * s)} Z", MOUTH)
    line = path(f"M{f(cx - 24 * k * s, cy + 2 * s)} L{f(cx + 24 * k * s, cy + 2 * s)}",
                stroke=INK, stroke_width=f"{6 * s:.1f}", stroke_linecap="round")
    return [
        m("Neutral", smile, hidden=False),
        m("Aa", *open_mouth(26, 24, teeth=True)),
        m("D", *open_mouth(24, 14, teeth=True)),
        m("Ee", *open_mouth(32, 11, teeth=True, tongue=False)),
        m("F", *open_mouth(22, 9, teeth=True, tongue=False),
          path(f"M{f(cx - 22 * k * s, cy + 6 * s)} Q{f(cx, cy + 16 * s)} {f(cx + 22 * k * s, cy + 6 * s)}",
               stroke="#c9605a", stroke_width=f"{6 * s:.1f}", stroke_linecap="round")),
        m("L", *open_mouth(22, 18, teeth=True)),
        m("M", line),
        m("Oh", *open_mouth(17, 21)),
        m("R", *open_mouth(18, 14, teeth=True)),
        m("S", *open_mouth(26, 8, teeth=True, tongue=False)),
        m("Uh", *open_mouth(20, 15)),
        m("W-Oo", *open_mouth(11, 13, tongue=False)),
        m("Smile", big, path(f"M{f(cx - 26 * k * s, cy - 4 * s)} L{f(cx + 26 * k * s, cy - 4 * s)} "
                             f"L{f(cx + 20 * k * s, cy + 6 * s)} L{f(cx - 20 * k * s, cy + 6 * s)} Z", WHITE)),
        m("Surprised", *open_mouth(18, 26)),
    ]


# ------------------------------------------------------------------ eyes
def eye(name, cx, cy, side_squash=1.0):
    rx, ry = 19 * side_squash, 24
    return group(
        f"{name} Eye",
        group(f"{name} Eyeball", ell(cx, cy, rx, ry, WHITE)),
        group(f"{name} Pupil", ell(cx, cy + 2, 11 * side_squash, 13, EYE_C),
              ell(cx + 4 * side_squash, cy - 4, 3.5, 3.5, WHITE)),
        group(f"{name} Blink",
              ell(cx, cy, rx + 3, ry + 3, SKIN),
              path(f"M{f(cx - rx, cy + 2)} Q{f(cx, cy + 14)} {f(cx + rx, cy + 2)}",
                   stroke=INK, stroke_width="5", stroke_linecap="round"), hidden=True),
    )


def brow(name, cx, cy, tilt=0.0, length=58):
    a = np.radians(tilt)
    d = np.array([np.cos(a), np.sin(a)]) * length / 2
    return group(f"{name} Eyebrow", capsule((cx - d[0], cy - d[1]), (cx + d[0], cy + d[1]), 7, HAIR))


# ------------------------------------------------------------------ head
CX, CY = 300, 250   # face centre


def cheeks(xs):
    return "".join(ell(x, CY + 50, 26, 16, "url(#cheek)") for x in xs)


def frontal():
    hair_back = path(f"M{f(CX - 146, CY + 30)} C{f(CX - 165, CY - 120)} {f(CX - 70, CY - 175)} {f(CX, CY - 172)} "
                     f"C{f(CX + 80, CY - 175)} {f(CX + 165, CY - 120)} {f(CX + 146, CY + 30)} "
                     f"C{f(CX + 140, CY + 52)} {f(CX + 118, CY + 52)} {f(CX + 112, CY + 30)} "
                     f"L{f(CX - 112, CY + 30)} C{f(CX - 118, CY + 52)} {f(CX - 140, CY + 52)} {f(CX - 146, CY + 30)} Z", HAIR_SHADE)
    ears = ell(CX - 132, CY + 15, 20, 28, SKIN_SHADE) + ell(CX + 132, CY + 15, 20, 28, SKIN_SHADE)
    face = ell(CX, CY + 10, 132, 140, SKIN)
    fringe = path(f"M{f(CX - 138, CY - 10)} C{f(CX - 150, CY - 130)} {f(CX - 40, CY - 170)} {f(CX + 40, CY - 160)} "
                  f"C{f(CX + 120, CY - 150)} {f(CX + 150, CY - 90)} {f(CX + 140, CY - 10)} "
                  f"C{f(CX + 118, CY - 60)} {f(CX + 70, CY - 92)} {f(CX + 10, CY - 98)} "
                  f"C{f(CX - 30, CY - 70)} {f(CX - 90, CY - 60)} {f(CX - 138, CY - 10)} Z", HAIR)
    nose = path(f"M{f(CX - 4, CY + 20)} Q{f(CX - 16, CY + 48)} {f(CX + 2, CY + 52)}",
                stroke=SKIN_SHADE, stroke_width="7", stroke_linecap="round")
    return group(
        "Frontal",
        group("Hair Back", hair_back), ears, group("Face", face), cheeks([CX - 78, CX + 78]),
        eye("Right", CX - 52, CY + 2), eye("Left", CX + 52, CY + 2),
        group("Nose", nose),
        group("Mouth", *mouths(CX, CY + 85)),
        group("Hair", fringe),
        brow("Right", CX - 54, CY - 48, -6), brow("Left", CX + 54, CY - 48, 6),
    )


def profile(name, side):
    """side=-1: looks screen left (Left Profile); +1: screen right."""
    X = (lambda x: x) if side < 0 else mirror_x
    hair_back = path(f"M{f(X(CX - 30), CY - 140)} C{f(X(CX + 60), CY - 180)} {f(X(CX + 175), CY - 110)} "
                     f"{f(X(CX + 150), CY + 60)} L{f(X(CX + 110), CY + 75)} L{f(X(CX - 20), CY - 60)} Z", HAIR_SHADE)
    face = path(f"M{f(X(CX - 100), CY - 120)} C{f(X(CX - 135), CY - 60)} {f(X(CX - 128), CY - 10)} {f(X(CX - 140), CY + 25)} "
                f"L{f(X(CX - 156), CY + 45)} C{f(X(CX - 158), CY + 55)} {f(X(CX - 148), CY + 60)} {f(X(CX - 138), CY + 62)} "
                f"C{f(X(CX - 135), CY + 110)} {f(X(CX - 110), CY + 150)} {f(X(CX - 40), CY + 150)} "
                f"C{f(X(CX + 60), CY + 150)} {f(X(CX + 125), CY + 90)} {f(X(CX + 128), CY)} "
                f"C{f(X(CX + 130), CY - 110)} {f(X(CX + 40), CY - 140)} {f(X(CX - 100), CY - 120)} Z", SKIN)
    ear = ell(X(CX + 50), CY + 18, 22, 30, SKIN_SHADE)
    fringe = path(f"M{f(X(CX - 125), CY - 20)} C{f(X(CX - 140), CY - 140)} {f(X(CX - 10), CY - 185)} {f(X(CX + 90), CY - 150)} "
                  f"C{f(X(CX + 150), CY - 120)} {f(X(CX + 150), CY - 40)} {f(X(CX + 135), CY + 20)} "
                  f"C{f(X(CX + 110), CY - 50)} {f(X(CX + 60), CY - 92)} {f(X(CX - 10), CY - 98)} "
                  f"C{f(X(CX - 60), CY - 80)} {f(X(CX - 100), CY - 60)} {f(X(CX - 125), CY - 20)} Z", HAIR)
    eye_name = "Right" if side < 0 else "Left"
    return group(
        name,
        group("Hair Back", hair_back), group("Face", face), ear, cheeks([X(CX - 70)]),
        eye(eye_name, X(CX - 82), CY + 2, side_squash=0.8),
        group("Mouth", *mouths(X(CX - 98), CY + 85, side=side)),
        group("Hair", fringe),
        brow(eye_name, X(CX - 84), CY - 48, 0, length=48),
        hidden=True,
    )


def head():
    neck = path(f"M{f(CX - 34, CY + 110)} L{f(CX + 34, CY + 110)} L{f(CX + 34, CY + 205)} "
                f"Q{f(CX, CY + 222)} {f(CX - 34, CY + 205)} Z", SKIN_SHADE)
    return group("Head", handle("Neck Origin", CX, CY + 195), group("Neck", neck),
                 frontal(), profile("Left Profile", -1), profile("Right Profile", 1))


# ------------------------------------------------------------------ body
SHOULDER, ELBOW, WRIST = (186, 482), (166, 606), (130, 728)   # elbow a little inward: raised arms fold naturally


def hand_options(side):
    """Open, Fist and Point drawn for the puppet's right hand (screen left)."""
    X = (lambda x: x) if side == "Right" else mirror_x
    w = np.array([X(WRIST[0]), WRIST[1]])
    down = np.array(WRIST, float) - np.array(ELBOW, float)
    down /= np.linalg.norm(down)
    down = np.array([down[0] if side == "Right" else -down[0], down[1]])
    inward = np.array([1.0, 0.0]) if side == "Right" else np.array([-1.0, 0.0])
    across = inward - down * (inward @ down)
    across /= np.linalg.norm(across)                                         # towards the body
    c = w + down * 26

    def fist(extra=()):
        knuckles = "".join(path(f"M{f(*(c + across * t * 20 + down * 8))} L{f(*(c + across * t * 20 + down * 22))}",
                                stroke=SKIN_SHADE, stroke_width="4", stroke_linecap="round")
                           for t in (-0.45, 0.05, 0.55))
        thumb = capsule(c + across * 14 - down * 8, c + across * 4 + down * 10, 9, SKIN_SHADE)
        return [ell(*c, 26, 27, SKIN), *extra, knuckles, thumb]

    fingers = "".join(capsule(c + across * t * 19 + down * 8, c + across * t * 21 + down * (34 + 6 * (1 - abs(t))), 8, SKIN)
                      for t in (-0.75, -0.25, 0.25, 0.75))
    open_hand = [fingers, ell(*c, 27, 25, SKIN),
                 capsule(c + across * 14 - down * 6, c + across * 30 + down * 16, 9, SKIN)]
    point = fist([capsule(c - across * 6 + down * 8, c - across * 4 + down * 72, 9, SKIN)])
    return [group("Open", *open_hand), group("Fist", *fist(), hidden=True), group("Point", *point, hidden=True)]


def arm(side):
    X = (lambda x: x) if side == "Right" else mirror_x
    s, e, w = [(X(p[0]), p[1]) for p in (SHOULDER, ELBOW, WRIST)]
    cuff_dir = np.array(w, float) - np.array(e, float)
    cuff_dir /= np.linalg.norm(cuff_dir)
    cuff = capsule(np.array(w) - cuff_dir * 22, np.array(w) - cuff_dir * 10, 27, JACKET_SHADE)
    return group(
        f"{side} Arm",
        group(f"{side} Upper Arm", capsule(s, e, 33, SLEEVE)),
        group(f"{side} Forearm", capsule(e, w, 29, SLEEVE), cuff),
        group(f"{side} Hand", *hand_options(side)),
        handle(f"{side} Shoulder", *s), handle(f"{side} Elbow", *e), handle(f"{side} Wrist", *w),
    )


def jacket():
    body = path("M300 438 C360 438 404 448 420 472 C440 500 432 560 422 620 C416 680 420 730 428 778 "
                "L172 778 C180 730 184 680 178 620 C168 560 160 500 180 472 C196 448 240 438 300 438 Z", JACKET)
    tee = path("M262 440 L338 440 L326 560 L300 640 L274 560 Z", TEE)
    collar = path("M268 440 Q300 476 332 440", stroke="#d8d2c4", stroke_width="7", stroke_linecap="round")
    lapels = group("Lapel",
                   path("M262 442 L300 640 L246 560 L262 528 L238 500 Z", LAPEL),
                   path("M338 442 L300 640 L354 560 L338 528 L362 500 Z", LAPEL))
    pockets = (capsule((196, 690), (252, 690), 6, JACKET_SHADE) + capsule((348, 690), (404, 690), 6, JACKET_SHADE))
    return group("Jacket", body, tee, collar, pockets), lapels


def legs():
    left = path("M306 770 L422 770 L414 1010 L326 1010 Z", TROUSERS)
    right = path("M178 770 L294 770 L274 1010 L186 1010 Z", TROUSERS)
    shoes = (path("M176 1004 L282 1004 C290 1004 296 1012 296 1022 L296 1032 L150 1032 C150 1014 160 1004 176 1004 Z", SHOE)
             + path("M150 1032 L296 1032 L296 1044 L150 1044 Z", SOLE)
             + path("M318 1004 L424 1004 C440 1004 450 1014 450 1032 L304 1032 L304 1022 C304 1012 310 1004 318 1004 Z", SHOE)
             + path("M304 1032 L450 1032 L450 1044 L304 1044 Z", SOLE))
    return group("Legs", right, left, shoes)


def build():
    jk, lapels = jacket()
    body = group("Body", legs(), jk, lapels, arm("Right"), arm("Left"))
    defs = ('<defs><radialGradient id="cheek"><stop offset="0" stop-color="#f28b82" stop-opacity="0.55"/>'
            '<stop offset="1" stop-color="#f28b82" stop-opacity="0"/></radialGradient></defs>')
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} 1060" width="{W}" height="1060">\n'
            f'{defs}\n{group("Sam", body, head())}\n</svg>\n')


if __name__ == "__main__":
    out = Path(__file__).with_name("sam.pupp") / "artwork.svg"
    out.write_text(build())
    print("wrote", out)
