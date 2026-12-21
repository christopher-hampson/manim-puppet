"""Generates ollie.pupp/artwork.svg: Ollie, an octopus. A second example with a body that is nothing like a person's.

* There is no neck, arms or legs. The Mantle (the dome) breathes, and the face
  is drawn onto it as the Head group, so head turns slide the features across the dome.
* Eight tentacles, each drawn as one continuous tapered shape. They bend as
  meshes along IK chains set up in ollie.pupp/puppet.toml:

  - the four front tentacles are each their own layer;
  - the four back tentacles are drawn together in one layer, so they share one mesh.

* The mouth has the same 14 visemes as Sam.

Run ``python examples/assets/make_ollie.py`` to rebuild the artwork.
"""
from pathlib import Path

import numpy as np

from make_sam import ell, group, handle, mouths, path, f, INK, WHITE, EYE_C

W, H = 600, 820
MANTLE, MANTLE_SHADE, BACK = "#9d74d6", "#8660c2", "#7650b0"
SUCKER, SUCKER_BACK, SHINE, SPOT = "#eadcfb", "#b79be0", "#ffffff", "#8a63c6"


def mirror(pts):
    return [(W - x, y) for x, y in pts]


# Joints of each tentacle, root first, tip last (screen left to right).
FRONT = {
    1: [(222, 448), (196, 560), (176, 660), (160, 735), (118, 752)],
    2: [(274, 462), (266, 580), (256, 690), (252, 758), (224, 788)],
}
FRONT[3], FRONT[4] = mirror(FRONT[2]), mirror(FRONT[1])
BACK_T = {
    1: [(200, 425), (146, 492), (100, 560), (66, 625), (38, 596)],
    2: [(246, 445), (232, 575), (222, 672), (220, 720), (198, 742)],
}
BACK_T[3], BACK_T[4] = mirror(BACK_T[2]), mirror(BACK_T[1])


def catmull_rom(points, n=14):
    """A smooth curve through the points (n samples per span)."""
    P = np.array(points, float)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1:i + 3]
        for t in np.linspace(0, 1, n, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * (2 * p1 + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                              + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(P[-2])
    return np.array(out)


def tentacle(points, root_w, tip_w, fill, sucker, side):
    """Tapered outline along a curve through ``points``, with a row of suckers.

    ``side`` (+1/-1) puts the suckers on one edge (the inside of the curl).
    """
    c = catmull_rom(points)
    seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)]) / seg.sum()
    d = np.gradient(c, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    nrm = np.stack([-d[:, 1], d[:, 0]], axis=1)
    half = (root_w + (tip_w - root_w) * s ** 0.8) / 2
    left, right = c + nrm * half[:, None], c - nrm * half[:, None]
    tip = c[-1] + d[-1] * half[-1]
    outline = (f"M{f(*left[0])} " + " ".join(f"L{f(*p)}" for p in left[1:])
               + f" Q{f(*tip)} {f(*right[-1])} " + " ".join(f"L{f(*p)}" for p in right[::-1][1:]) + " Z")
    parts = [path(outline, fill)]
    for t in np.arange(0.3, 0.93, 0.085):
        i = int(np.searchsorted(s, t))
        r = half[i] * 0.5
        parts.append(ell(*(c[i] + side * nrm[i] * half[i] * 0.45), r, r, sucker))
    return parts


def tentacle_handles(code, points):
    return [handle(f"Handle {code} {i}", *p) for i, p in enumerate(points)]


def eye(name, cx, cy):
    rx, ry = 31, 39
    return group(
        f"{name} Eye",
        group(f"{name} Eyeball", ell(cx, cy, rx, ry, WHITE)),
        group(f"{name} Pupil", ell(cx, cy + 4, 17, 21, EYE_C),
              ell(cx + 6, cy - 4, 6, 6, WHITE), ell(cx - 6, cy + 12, 3, 3, WHITE)),
        group(f"{name} Blink",
              ell(cx, cy, rx + 3, ry + 3, MANTLE),
              path(f"M{f(cx - rx, cy + 4)} Q{f(cx, cy + 20)} {f(cx + rx, cy + 4)}",
                   stroke=INK, stroke_width="6", stroke_linecap="round"), hidden=True),
    )


def brow(name, cx, cy, tilt):
    a = np.radians(tilt)
    d = np.array([np.cos(a), np.sin(a)]) * 26
    return group(f"{name} Eyebrow",
                 path(f"M{f(cx - d[0], cy - d[1])} Q{f(cx, cy - 12)} {f(cx + d[0], cy + d[1])}",
                      stroke=INK, stroke_width="9", stroke_linecap="round"))


def mantle():
    dome = path("M148 452 C112 300 146 96 300 92 C454 96 488 300 452 452 "
                "C410 494 340 502 300 500 C260 502 190 494 148 452 Z", MANTLE)
    shade = path("M452 452 C476 360 470 240 424 164 C458 280 448 400 410 476 Z", MANTLE_SHADE)
    shine = path("M180 200 C186 150 226 116 272 106 C236 130 212 160 200 210 Z", SHINE, fill_opacity="0.45")
    spots = "".join(ell(x, y, r, r, SPOT) for x, y, r in
                    [(352, 140, 9), (382, 168, 6), (330, 176, 5), (400, 214, 7)])
    return group("Mantle", dome, shade, shine, spots)


def face():
    cheeks = ell(208, 382, 28, 17, "url(#cheek)") + ell(392, 382, 28, 17, "url(#cheek)")
    return group(
        "Head", handle("Neck Origin", 300, 470), cheeks,
        eye("Right", 246, 318), eye("Left", 354, 318),
        group("Mouth", *mouths(300, 410, s=0.9)),
        brow("Right", 244, 254, -8), brow("Left", 356, 254, 8),
    )


def build():
    back = group("Back Tentacles",
                 *[p for k, pts in BACK_T.items()
                   for p in tentacle(pts, 42, 10, BACK, SUCKER_BACK, 1 if k <= 2 else -1)],
                 *[h for k, pts in BACK_T.items() for h in tentacle_handles(f"B{k}", pts)])
    fronts = [group(f"Front Tentacle {k}",
                    *tentacle(pts, 52, 11, MANTLE, SUCKER, 1 if k <= 2 else -1),
                    *tentacle_handles(f"F{k}", pts))
              for k, pts in FRONT.items()]
    body = group("Body", back, *fronts, mantle())
    defs = ('<defs><radialGradient id="cheek"><stop offset="0" stop-color="#f28bb8" stop-opacity="0.6"/>'
            '<stop offset="1" stop-color="#f28bb8" stop-opacity="0"/></radialGradient></defs>')
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">\n'
            f'{defs}\n{group("Ollie", body, face())}\n</svg>\n')


if __name__ == "__main__":
    out = Path(__file__).with_name("ollie.pupp") / "artwork.svg"
    out.write_text(build())
    print("wrote", out)
