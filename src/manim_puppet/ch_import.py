"""Import Adobe Character Animator puppets (``.puppet``) and Illustrator ``.ai`` artwork.

A ``.puppet`` file is a zip archive holding the artwork (``.ai`` or ``.psd``),
Character Animator's rig database and any recorded takes. This module
converts the Illustrator artwork into a layered SVG that keeps every named
layer and group, and writes a ``.pupp`` bundle folder (``artwork.svg``,
``puppet.toml``, ``takes/``), ready for :class:`manim_puppet.Puppet`.

Illustrator files carry two copies of the artwork: a flattened PDF copy
(no layer names) and Illustrator's native data (``AIPrivateData``, a
PostScript-like stream, often ZStandard-compressed). The importer reads the
native data, so group names, nesting and hidden flags are preserved.

    manim-puppet import Character.puppet          # -> Character.pupp/
"""

from __future__ import annotations

import re
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape

_NUM = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$")
_TOKEN = re.compile(r"\((?:\\.|[^\\)])*\)|\[[^\]]*\]|<[^>]*>|[^\s()\[\]<>]+")


# --------------------------------------------------------------------------
# reading the native Illustrator stream
# --------------------------------------------------------------------------
def read_ai_native(ai_bytes: bytes) -> str:
    """Return Illustrator's native (PostScript-like) art stream as text."""
    objs = {}
    for m in re.finditer(rb"(\d+) 0 obj\s*<<((?:(?!endobj).)*?)>>\s*stream\r?\n", ai_bytes, re.S):
        length = re.search(rb"/Length (\d+)", m.group(2))
        if length:
            objs[int(m.group(1))] = (m.group(2), ai_bytes[m.end():m.end() + int(length.group(1))])
    refs = sorted((int(k), int(v)) for k, v in re.findall(rb"/AIPrivateData(\d+) (\d+) 0 R", ai_bytes))
    if not refs:
        # older/EPS-style files keep the art stream in plain sight
        if b"%AI5_BeginLayer" in ai_bytes:
            return ai_bytes.decode("latin1")
        raise ValueError("no Illustrator native data found (was the file saved with "
                         "'Create PDF Compatible File' only?)")
    data = b""
    for _, num in refs:
        hdr, raw = objs[num]
        if b"FlateDecode" in hdr:
            raw = zlib.decompress(raw)
        data += raw
    # The compressed part may follow a plain-text header (Illustrator CS6 writes
    # the bounding box and thumbnail first), so look for the marker anywhere.
    zstd_at, zlib_at = data.find(b"%AI24_ZStandard_Data"), data.find(b"%AI12_CompressedData")
    if zstd_at >= 0:
        try:
            import zstandard
        except ImportError as exc:  # pragma: no cover
            raise ImportError("this .ai file is ZStandard-compressed: pip install zstandard") from exc
        body = data[zstd_at + len(b"%AI24_ZStandard_Data"):]
        data = data[:zstd_at] + zstandard.ZstdDecompressor().decompressobj().decompress(body)
    elif zlib_at >= 0:
        body = data[zlib_at + len(b"%AI12_CompressedData"):]
        data = data[:zlib_at] + zlib.decompressobj().decompress(body)
    text = data.decode("latin1")
    return text.replace("\r\n", "\n").replace("\r", "\n")


# --------------------------------------------------------------------------
# object model
# --------------------------------------------------------------------------
@dataclass
class Paint:
    fill: str | None = None
    stroke: str | None = None
    width: float = 1.0
    cap: int = 0
    join: int = 0
    miter: float = 10.0
    evenodd: bool = False
    gradient: str | None = None
    #: gradient space -> art space (a b c d tx ty, PostScript order)
    gmatrix: tuple | None = None
    #: "xm" or "bm": gmatrix maps the unit gradient; Bg origin/angle/length are kept for reference
    gkind: str | None = None
    gorigin: tuple = (0.0, 0.0)
    gangle: float = 0.0
    glength: float = 1.0


@dataclass
class Art:
    kind: str                      # "group" | "compound" | "path"
    name: str | None = None
    hidden: bool = False
    children: list["Art"] = field(default_factory=list)
    d: str = ""                    # path data (paths and compounds)
    paint: Paint | None = None
    opacity: float = 1.0           # object opacity (Transparency panel)


def clean_name(uid: str) -> str:
    """Illustrator XML id -> readable layer name (``_x2B_Rhand_0000…_`` -> ``+Rhand``)."""
    name = re.sub(r"_x([0-9A-Fa-f]{2})_", lambda m: chr(int(m.group(1), 16)), uid)
    name = re.sub(r"_\d{10,}_$", "", name)   # Illustrator uniqueness suffix
    name = re.sub(r"_\d{1,3}_$", "", name)    # duplicate counter, e.g. Mouth_1_
    return name.replace("_", " ").strip()


def _rgb(r, g, b) -> str:
    to = lambda v: max(0, min(255, round(float(v) * 255)))
    return f"#{to(r):02x}{to(g):02x}{to(b):02x}"


def _cmyk(c, m, y, k) -> str:
    c, m, y, k = map(float, (c, m, y, k))
    return _rgb((1 - c) * (1 - k), (1 - m) * (1 - k), (1 - y) * (1 - k))


def parse_gradients(text: str) -> dict:
    """name -> {"type": 0 linear | 1 radial, "stops": [(offset, "#rrggbb", opacity), ...]}"""
    grads = {}
    for m in re.finditer(r"%AI5_BeginGradient: \((.*?)\)\n(.*?)%AI5_EndGradient", text, re.S):
        name, body = m.group(1), m.group(2)
        bd = re.search(r"\) (\d+) (\d+) Bd", body)
        stops = []
        for line in body.split("\n"):
            if line.startswith("%_") and line.rstrip().endswith(" Bs"):
                v = line[2:].split()[:-1]
                # c m y k r g b <type> ... <midpoint> <location>
                # c m y k r g b <colour type> <opacity> <?> <midpoint> <location>
                if len(v) >= 12:
                    color = _rgb(v[4], v[5], v[6]) if v[7] == "2" else _cmyk(*v[:4])
                    opacity = float(v[8])
                else:
                    color, opacity = _cmyk(*v[:4]), 1.0
                stops.append((float(v[-1]) / 100.0, color, opacity))
        stops.sort()
        grads[name] = {"type": int(bd.group(1)) if bd else 0, "stops": stops}
    return grads


class AIParser:
    """Interpret the layer section of the native stream into an :class:`Art` tree."""

    def __init__(self, text: str):
        self.text = text
        self.gradients = parse_gradients(text)

    def parse(self) -> Art:
        start = self.text.find("%AI5_BeginLayer")
        if start < 0:
            raise ValueError("no layers found in Illustrator data")
        root = Art("group", name=None)
        stack = [root]
        st = Paint()
        path: list[str] = []
        cur = (0.0, 0.0)
        pending_hidden = False
        pending_opacity = 1.0
        last: Art | None = None
        in_dict = False
        operands: list[str] = []
        compound_paint: Paint | None = None

        def num(i):
            return float(operands[i])

        def emit(close: bool, fill: bool, stroke: bool):
            nonlocal path, last, pending_hidden, pending_opacity
            if close and path:
                path.append("Z")
            d = " ".join(path)
            path = []
            if not d:
                return
            p = Paint(**vars(st))
            if not fill:
                p.fill, p.gradient = None, None
            if not stroke:
                p.stroke = None
            top = stack[-1]
            if top.kind == "compound":
                top.d += " " + d
                if fill or stroke:
                    top.paint = p
                return
            art = Art("path", d=d, paint=p, hidden=pending_hidden, opacity=pending_opacity)
            pending_hidden, pending_opacity = False, 1.0
            top.children.append(art)
            last = art

        for raw_line in self.text[start:].split("\n"):
            line = raw_line.strip()
            if line.startswith(("%%PageTrailer", "%%Trailer", "%%EOF")):
                break
            if line.startswith("%_"):
                if line.startswith("%_/ArtDictionary"):
                    in_dict = True
                m = re.match(r"%_/XMLUID : \((.*?)\) ; \(AI10_ArtUID\)", line)
                if m and in_dict and last is not None and last.name is None:
                    last.name = clean_name(m.group(1))
                if line == "%_;":
                    in_dict = False
                continue
            if not line or line.startswith("%"):
                continue
            for tok in _TOKEN.findall(line):
                if _NUM.match(tok) or tok[0] in "([<":
                    operands.append(tok)
                    continue
                op = tok
                try:
                    if op == "m":
                        cur = (num(-2), num(-1))
                        path.append(f"M{cur[0]:.3f} {-cur[1]:.3f}")
                    elif op in ("l", "L"):
                        cur = (num(-2), num(-1))
                        path.append(f"L{cur[0]:.3f} {-cur[1]:.3f}")
                    elif op in ("c", "C"):
                        x1, y1, x2, y2, x3, y3 = (num(i) for i in range(-6, 0))
                        path.append(f"C{x1:.3f} {-y1:.3f} {x2:.3f} {-y2:.3f} {x3:.3f} {-y3:.3f}")
                        cur = (x3, y3)
                    elif op in ("v", "V"):
                        x2, y2, x3, y3 = (num(i) for i in range(-4, 0))
                        path.append(f"C{cur[0]:.3f} {-cur[1]:.3f} {x2:.3f} {-y2:.3f} {x3:.3f} {-y3:.3f}")
                        cur = (x3, y3)
                    elif op in ("y", "Y"):
                        x1, y1, x3, y3 = (num(i) for i in range(-4, 0))
                        path.append(f"C{x1:.3f} {-y1:.3f} {x3:.3f} {-y3:.3f} {x3:.3f} {-y3:.3f}")
                        cur = (x3, y3)
                    elif op in ("f", "F"):
                        emit(op == "f", True, False)
                    elif op in ("s", "S"):
                        emit(op == "s", False, True)
                    elif op in ("b", "B"):
                        emit(op == "b", True, True)
                    elif op in ("n", "N", "h", "H"):
                        emit(op in ("n", "h"), False, False)
                    elif op == "Xa":
                        st.fill, st.gradient, st.gmatrix, st.gkind = _rgb(*operands[-3:]), None, None, None
                    elif op == "XA":
                        st.stroke = _rgb(*operands[-3:])
                    elif op == "k":
                        st.fill, st.gradient = _cmyk(*operands[-4:]), None
                    elif op == "K":
                        st.stroke = _cmyk(*operands[-4:])
                    elif op == "g":
                        st.fill, st.gradient = _rgb(*[operands[-1]] * 3), None
                    elif op == "G":
                        st.stroke = _rgb(*[operands[-1]] * 3)
                    elif op in ("x", "X", "Xx", "XX"):
                        nums = [o for o in operands if _NUM.match(o)]
                        col = _rgb(*nums[-3:]) if op in ("Xx", "XX") and operands[-1] == "1" and len(nums) >= 5 \
                            else _cmyk(*nums[:4])
                        if op in ("x", "Xx"):
                            st.fill, st.gradient = col, None
                        else:
                            st.stroke = col
                    elif op == "w":
                        st.width = num(-1)
                    elif op == "J":
                        st.cap = int(num(-1))
                    elif op == "j":
                        st.join = int(num(-1))
                    elif op == "M":
                        st.miter = num(-1)
                    elif op == "XR":
                        st.evenodd = num(-1) == 1
                    elif op == "Bg":
                        # flag (name) xOrigin yOrigin angle length a b c d tx ty [h] Bg
                        names = [i for i, o in enumerate(operands) if o.startswith("(")]
                        if names and operands[0] == "1":
                            i = names[0]
                            v = [float(o) for o in operands[i + 1:i + 5]]
                            st.gradient = operands[i][1:-1]
                            st.gorigin, st.gangle, st.glength = (v[0], v[1]), v[2], v[3] or 1.0
                            st.gmatrix, st.gkind = None, None
                    elif op == "Bm":
                        if st.gkind is None and st.gradient:
                            st.gmatrix, st.gkind = tuple(num(i) for i in range(-6, 0)), "bm"
                    elif op == "Xm":
                        st.gmatrix, st.gkind = tuple(num(i) for i in range(-6, 0)), "xm"
                    elif op == "Xw":
                        pending_hidden = num(-1) == 1
                    elif op == "Xy":  # blend mode, opacity, isolate, knockout, ... Xy
                        pending_opacity = num(-4)
                    elif op == "u":
                        g = Art("group", hidden=pending_hidden, opacity=pending_opacity)
                        pending_hidden, pending_opacity = False, 1.0
                        stack[-1].children.append(g)
                        stack.append(g)
                    elif op == "*u":
                        c = Art("compound", hidden=pending_hidden, opacity=pending_opacity)
                        pending_hidden, pending_opacity = False, 1.0
                        stack[-1].children.append(c)
                        stack.append(c)
                    elif op in ("U", "*U"):
                        if len(stack) > 1:
                            last = stack.pop()
                    elif op == "Lb":
                        # a layer (or sublayer): visible preview enabled printing ... Lb
                        g = Art("group", hidden=operands[0] == "0" if operands else False)
                        stack[-1].children.append(g)
                        stack.append(g)
                        last = g
                    elif op == "Ln" and operands and operands[-1].startswith("("):
                        if stack[-1].name is None:
                            stack[-1].name = clean_name(operands[-1][1:-1])
                    elif op == "LB":
                        if len(stack) > 1:
                            last = stack.pop()
                except (ValueError, IndexError):
                    pass
                operands = []
        return root


# --------------------------------------------------------------------------
# SVG output
# --------------------------------------------------------------------------
_CAPS = ("butt", "round", "square")
_JOINS = ("miter", "round", "bevel")


def _bbox_of(d: str, acc):
    nums = [float(v) for v in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", d)]
    for x, y in zip(nums[0::2], nums[1::2]):
        acc[0] = min(acc[0], x); acc[1] = min(acc[1], y)
        acc[2] = max(acc[2], x); acc[3] = max(acc[3], y)


def _hex_rgb(c):
    return [int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)]


def _eval_stops(stops, t):
    """RGBA of a gradient at parameter(s) t (linear interpolation between stops)."""
    import numpy as np

    locs = np.array([s[0] for s in stops])
    rgba = np.array([_hex_rgb(s[1]) + [s[2]] for s in stops])
    t = np.clip(np.asarray(t, float), 0, 1)
    return np.column_stack([np.interp(t, locs, rgba[:, k]) for k in range(4)])


def gradient_samples(grad, paint, ctrl_pts, n=8):
    """Sample an Illustrator gradient the way Manim will draw it.

    Manim spreads ``n`` evenly spaced colours across the shape's bounding box
    along ``sheen_direction``. Returns ``(direction_xy, rgba (n, 4))`` in art
    coordinates (y up), or ``None`` for a flat average.
    """
    import numpy as np

    gmatrix = paint.gmatrix
    if not grad or not grad["stops"] or gmatrix is None:
        return None
    a, b, c, d, tx, ty = gmatrix
    M = np.array([[a, c], [b, d]])
    if abs(np.linalg.det(M)) < 1e-12:
        return None
    Minv = np.linalg.inv(M)
    pts = np.asarray(ctrl_pts, float)
    lo, hi = pts.min(0), pts.max(0)
    centre, half = (lo + hi) / 2, (hi - lo) / 2
    T = np.array([tx, ty])
    # Bm/Xm matrices map the unit gradient (origin 0,0, unit length along x;
    # unit circle for radials). Bg's own origin/length live in another frame.
    g_origin, g_dir, g_len = np.zeros(2), np.array([1.0, 0.0]), 1.0
    radial = grad["type"] == 1
    if radial:  # shade along the line away from the centre
        direction = centre - (M @ g_origin + T)
        if np.linalg.norm(direction) < 1e-6 * max(half.max(), 1):
            direction = np.array([0.0, 1.0])
    else:
        direction = M @ g_dir
    direction = direction / np.linalg.norm(direction)
    offset = half * direction
    line = centre - offset + np.linspace(0, 1, n)[:, None] * (2 * offset)
    uv = (line - T) @ Minv.T - g_origin
    t = np.linalg.norm(uv, axis=1) / g_len if radial else (uv @ g_dir) / g_len
    return direction, _eval_stops(grad["stops"], t)


def _flat_rgba(grad, paint, ctrl_pts):
    """Average colour and opacity of a gradient over a shape's extent."""
    import numpy as np

    res = gradient_samples(grad, paint, ctrl_pts, n=16)
    if res is None:
        if not grad or not grad["stops"]:
            return None
        rgba = _eval_stops(grad["stops"], np.linspace(0, 1, 16))
    else:
        rgba = res[1]
    a = rgba[:, 3]
    rgb = (rgba[:, :3] * a[:, None]).sum(0) / max(a.sum(), 1e-9)
    return "#" + "".join(f"{round(v * 255):02x}" for v in rgb), float(a.mean())


def _ctrl_points(d: str):
    import numpy as np

    nums = [float(v) for v in re.findall(r"-?\d+\.?\d*(?:[eE][-+]?\d+)?", d)]
    pts = np.array(nums[: len(nums) // 2 * 2]).reshape(-1, 2)
    pts[:, 1] *= -1  # SVG y-down -> art y-up
    return pts


# --------------------------------------------------------------------------
# Joint handles
# --------------------------------------------------------------------------
# Character Animator keeps handles (shoulder, elbow, wrist...) in its project
# database, not in the artwork, so they are inferred from the arm layers.

_ARM_GROUP = re.compile(r"^(l|r|left|right)(hand|arm)s?$")
_UPPER = ("upperarm", "shoulder", "bicep", "arm1", "sleeve", "upper")
_FORE = ("forearm", "lowerarm", "elbow", "arm2", "lower")


def _norm(name):
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def _art_points(a: Art):
    import numpy as np

    if a.hidden:
        return np.zeros((0, 2))
    if a.kind in ("path", "compound"):
        return _ctrl_points(a.d) if a.d else np.zeros((0, 2))
    parts = [_art_points(c) for c in a.children]
    parts = [p for p in parts if len(p)]
    return np.vstack(parts) if parts else np.zeros((0, 2))


def _axis(P):
    """Centre, unit axis, end positions along it and half-width of a blob of points."""
    import numpy as np

    c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    u = vt[0]
    t = (P - c) @ u
    perp = np.abs((P - c) @ np.array([-u[1], u[0]]))
    return c, u, np.percentile(t, 2), np.percentile(t, 98), np.percentile(perp, 90)


def _circle(x, y, r):
    """SVG path data (y down) for a small circle at art point (x, y)."""
    y = -y
    return (f"M{x - r:.3f} {y:.3f}a{r:.3f} {r:.3f} 0 1 0 {2 * r:.3f} 0"
            f"a{r:.3f} {r:.3f} 0 1 0 {-2 * r:.3f} 0Z")


def infer_arm_handles(root: Art) -> dict[str, dict]:
    """Add *Shoulder*, *Elbow* and *Wrist* handles to arm groups.

    An arm group is a layer named like ``Rhand``, ``Left Arm``... holding an
    upper-arm layer, a forearm layer and the hand. Joints are found from the
    principal axis of each piece: the elbow where the two axes cross, the
    shoulder and wrist at the far ends. Returns ``{side: {joint: (x, y)}}`` in
    art coordinates (y up).
    """
    import numpy as np

    found = {}

    def visit(a: Art):
        for c in a.children:
            visit(c)
        if a.kind != "group":
            return
        m = _ARM_GROUP.match(_norm(a.name))
        if not m:
            return
        side = "Left" if m.group(1).startswith("l") else "Right"
        if side in found or any(_norm(c.name).startswith(side.lower()) for c in a.children):
            return
        kids = [c for c in a.children if not c.hidden and len(_art_points(c))]
        upper = next((c for c in kids if _norm(c.name) in _UPPER), None)
        fore = next((c for c in kids if _norm(c.name) in _FORE and c is not upper), None)
        if upper is None or fore is None:
            if len(kids) < 2:
                return
            by_top = sorted(kids, key=lambda c: -_art_points(c)[:, 1].max())
            upper, fore = by_top[0], by_top[1]
        U, F = _art_points(upper), _art_points(fore)
        cu, uu, ulo, uhi, uw = _axis(U)
        cf, uf, flo, fhi, fw = _axis(F)
        ends_u = [cu + ulo * uu, cu + uhi * uu]
        ends_f = [cf + flo * uf, cf + fhi * uf]
        # the pair of ends (one per piece) that meet is the elbow; each piece is
        # roughly a capsule, so its joint sits half a width in from its end
        # (pieces often overlap a lot, so: shoulder = upper end away from the
        # forearm, wrist = forearm end away from the shoulder)
        iu = int(np.argmin([np.linalg.norm(e - cf) for e in ends_u]))
        jf = int(np.argmin([np.linalg.norm(e - ends_u[1 - iu]) for e in ends_f]))

        def inset(p, q, w):  # move end p towards the other end q by w
            d = q - p
            L = np.linalg.norm(d)
            return p + d / L * min(w, 0.3 * L) if L > 1e-9 else p

        elbow = (inset(ends_u[iu], ends_u[1 - iu], uw) + inset(ends_f[jf], ends_f[1 - jf], fw)) / 2
        shoulder = inset(ends_u[1 - iu], ends_u[iu], uw)
        wrist = inset(ends_f[1 - jf], ends_f[jf], fw)
        r = max(1.0, 0.15 * min(uw, fw))
        joints = {"Shoulder": shoulder, "Elbow": elbow, "Wrist": wrist}
        for j, p in joints.items():
            a.children.append(Art("path", name=f"{side} {j}", d=_circle(p[0], p[1], r),
                                  paint=Paint(fill="#ff00ff")))
        found[side] = {j: (float(p[0]), float(p[1])) for j, p in joints.items()}

    visit(root)
    return found


def to_svg(root: Art, gradients: dict, include_hidden: bool = True) -> str:
    import numpy as np

    acc = [float("inf"), float("inf"), float("-inf"), float("-inf")]
    used_ids: set[str] = set()
    out: list[str] = []

    def ident(name):
        base = re.sub(r"[^A-Za-z0-9_.-]", "_", name) or "layer"
        if base[0].isdigit() or base[0] in "-.":
            base = "L" + base
        i, cand = 1, base
        while cand in used_ids:
            i += 1
            cand = f"{base}_{i}"
        used_ids.add(cand)
        return cand

    defs: list[str] = []
    stop_ids: dict[str, str] = {}

    def gradient_ref(p: Paint) -> str | None:
        """An SVG gradient for an Illustrator gradient instance (``url(#id)``)."""
        grad = gradients.get(p.gradient)
        if not grad or not grad["stops"] or p.gmatrix is None:
            return None
        if p.gradient not in stop_ids:
            sid = ident("grad " + p.gradient)
            stop_ids[p.gradient] = sid
            stops = "".join(f'<stop offset="{loc:.4f}" stop-color="{col}"'
                            + (f' stop-opacity="{op:.3f}"' if op < 0.999 else "") + "/>"
                            for loc, col, op in grad["stops"])
            defs.append(f'  <linearGradient id="{sid}">{stops}</linearGradient>')
        a, b, c, d, tx, ty = p.gmatrix
        # gradient space -> art (y up) -> svg (y down)
        tf = f'matrix({a:.6g} {-b:.6g} {c:.6g} {-d:.6g} {tx:.6g} {-ty:.6g})'
        # the matrix maps the unit gradient (see _gradient_samples)
        ox, oy, ux, uy, L = 0.0, 0.0, 1.0, 0.0, 1.0
        gid = ident("g")
        href = f'xlink:href="#{stop_ids[p.gradient]}" gradientUnits="userSpaceOnUse" gradientTransform="{tf}"'
        if grad["type"] == 1:
            defs.append(f'  <radialGradient id="{gid}" {href} cx="{ox:.6g}" cy="{oy:.6g}" r="{L:.6g}"/>')
        else:
            defs.append(f'  <linearGradient id="{gid}" {href} x1="{ox:.6g}" y1="{oy:.6g}" '
                        f'x2="{ox + L * ux:.6g}" y2="{oy + L * uy:.6g}"/>')
        return gid

    def style(p: Paint, d: str, opacity: float = 1.0) -> str:
        fill, extra = p.fill, []
        fill_op = opacity
        if p.gradient:
            ref = gradient_ref(p)
            if ref:
                fill = f"url(#{ref})"
            else:
                flat = _flat_rgba(gradients.get(p.gradient), p, _ctrl_points(d))
                if flat:
                    fill = flat[0]
                    fill_op *= flat[1]
        if fill and fill_op < 0.999:
            extra.append(f'fill-opacity="{fill_op:.3f}"')
        parts = [f'fill="{fill or "none"}"', *extra]
        if p.evenodd:
            parts.append('fill-rule="evenodd"')
        if p.stroke:
            parts += [f'stroke="{p.stroke}"', f'stroke-width="{p.width:g}"',
                      f'stroke-linecap="{_CAPS[p.cap % 3]}"', f'stroke-linejoin="{_JOINS[p.join % 3]}"']
            if opacity < 0.999:
                parts.append(f'stroke-opacity="{opacity:.3f}"')
        return " ".join(parts)

    def walk(a: Art, depth: int, opacity: float = 1.0):
        opacity *= a.opacity
        if a.hidden and not include_hidden:
            return
        pad = "  " * depth
        attrs = ""
        if a.name:
            attrs += f' id="{ident(a.name)}" data-name="{escape(a.name, {chr(34): "&quot;"})}"'
        if a.hidden:
            attrs += ' data-hidden="1"'
        if a.kind == "group":
            out.append(f"{pad}<g{attrs}>")
            for c in a.children:
                walk(c, depth + 1, opacity)
            out.append(f"{pad}</g>")
        else:
            if not a.d.strip() or a.paint is None:
                return
            _bbox_of(a.d, acc)
            out.append(f'{pad}<path{attrs} d="{a.d.strip()}" {style(a.paint, a.d, opacity)}/>')

    for c in root.children:
        walk(c, 1)
    x0, y0, x1, y1 = acc
    pad = 10
    head = (f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
            f'viewBox="{x0 - pad:.1f} {y0 - pad:.1f} {x1 - x0 + 2 * pad:.1f} {y1 - y0 + 2 * pad:.1f}">')
    defs_block = ["<defs>", *defs, "</defs>"] if defs else []
    return "\n".join([head, *defs_block, *out, "</svg>\n"])


def outline(a: Art, depth=0, max_depth=6, lines=None):
    """Indented text tree of named layers (for reports)."""
    lines = [] if lines is None else lines
    if a.name or depth == 0:
        flag = " (hidden)" if a.hidden else ""
        n_paths = sum(1 for c in a.children if c.kind != "group")
        lines.append("  " * depth + f"{a.name or '<root>'}{flag}" + (f"  [{n_paths} shapes]" if n_paths else ""))
    if depth < max_depth:
        for c in a.children:
            if c.kind == "group":
                outline(c, depth + (1 if a.name or depth == 0 else 0), max_depth, lines)
    return lines


# --------------------------------------------------------------------------
# .puppet archives
# --------------------------------------------------------------------------
def ai_to_svg(ai_path, svg_path=None, include_hidden=True):
    """Convert an Illustrator file to a layered SVG. Returns (svg_text, art_tree)."""
    text = read_ai_native(Path(ai_path).read_bytes())
    parser = AIParser(text)
    tree = parser.parse()
    svg = to_svg(tree, parser.gradients, include_hidden)
    if svg_path:
        Path(svg_path).write_text(svg)
    return svg, tree


def _slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-.") or "take"


def import_puppet(puppet_path, out_dir, *, height: float = 7.0, takes: bool = True) -> dict:
    """Unpack a Character Animator ``.puppet`` into a ``.pupp`` bundle folder.

    Writes into ``out_dir`` (normally ``<Name>.pupp``):

    * ``artwork.svg``: the artwork as a layered SVG (layer names, hidden
      layers, gradients), with inferred arm handles added;
    * ``puppet.toml``: the rig settings;
    * ``takes/<take>.motion.json``: each recorded take, converted;
    * ``audio/``: any sound files in the archive;
    * ``source/``: the original ``.ai`` artwork and ``.arf`` takes, for reference.

    Returns a summary dict.
    """
    from .bundle import ARTWORK, AUDIO, FORMAT, MANIFEST, SOURCE, TAKES

    puppet_path, out_dir = Path(puppet_path), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"artwork": ARTWORK, "puppet": MANIFEST, "extras": [], "takes": [], "handles": {}}
    arfs = []
    with zipfile.ZipFile(puppet_path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        art = [n for n in names if n.lower().endswith(".ai")]
        psd = [n for n in names if n.lower().endswith(".psd")]
        if not art:
            if psd:
                raise NotImplementedError("Photoshop (.psd) puppets are not supported yet; "
                                          "export the artwork from Illustrator as .ai")
            raise ValueError("no artwork found in the .puppet archive")
        src = art[0]
        ai_bytes = z.read(src)
        (out_dir / SOURCE).mkdir(exist_ok=True)
        (out_dir / SOURCE / Path(src).name).write_bytes(ai_bytes)
        for n in names:
            low = n.lower()
            if low.endswith(".arf"):
                dest = out_dir / SOURCE / Path(n).name
                arfs.append(dest)
            elif low.endswith((".wav", ".mp3", ".aif", ".aiff")):
                (out_dir / AUDIO).mkdir(exist_ok=True)
                dest = out_dir / AUDIO / Path(n).name
            else:
                continue
            dest.write_bytes(z.read(n))
            summary["extras"].append(dest.relative_to(out_dir).as_posix())
    text = read_ai_native(ai_bytes)
    parser = AIParser(text)
    tree = parser.parse()
    summary["handles"] = infer_arm_handles(tree)
    (out_dir / ARTWORK).write_text(to_svg(tree, parser.gradients))
    (out_dir / MANIFEST).write_text(
        f"# Converted from {puppet_path.name} by `manim-puppet import`.\n"
        "# Arm handles (Left/Right Shoulder, Elbow, Wrist) were inferred from the\n"
        "# artwork and added to artwork.svg as hidden circles: move them there if needed.\n"
        f"format = {FORMAT}\n"
        f"height = {height}\n\n"
        "[deform]\n"
        "resolution = 56\n\n"
        "# Character Animator's Breathe behaviour (breaths per minute).\n"
        "[breathe]\n"
        "rate = 13\n\n"
        "# How strongly recorded takes move the puppet (1 = as recorded).\n"
        "[strength]\n"
        "head_turn = 0.6\n"
        "head_x = 0.6\n"
        "head_y = 0.6\n\n"
        "# Largest distance from rest for any pose (head position in head heights,\n"
        "# angles in degrees). Small head_x/head_y keep the head on the neck.\n"
        "[limits]\n"
        "head_x = 0.06\n"
        "head_y = 0.03\n"
        "head_tilt = 15\n\n"
        "[ranges]\n"
        "parallax = 0.04  # how far features slide as the head turns\n"
        "view_threshold = 0.6  # |head_turn| that switches to a profile view\n")
    if takes:
        from .ch_take import take_to_motion

        for arf in arfs:
            try:
                track = take_to_motion(arf)
            except Exception as exc:             # noqa: BLE001 - one bad take must not stop the import
                summary.setdefault("skipped", []).append(f"{arf.name}: {exc}")
                continue
            (out_dir / TAKES).mkdir(exist_ok=True)
            dest = out_dir / TAKES / (_slug(arf.stem) + ".motion.json")
            track.save(dest)
            summary["takes"].append(dest.relative_to(out_dir).as_posix())
    summary["outline"] = outline(tree)
    summary["tree"] = tree
    return summary
