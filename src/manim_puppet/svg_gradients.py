"""SVG gradient fills for Manim.

Manim 0.22 ignores ``fill="url(#gradient)"``: svgelements reports such fills as
black. This module reads an SVG's ``<linearGradient>`` / ``<radialGradient>``
definitions (``xlink:href`` inheritance, ``gradientUnits``,
``gradientTransform``, stop colours and opacities) and gives each shape that
uses one a fill the Cairo renderer can draw:

* linear gradients become a multi-colour fill along the gradient's direction
  (``sheen_direction``), sampled across the shape so the stops land where the
  SVG puts them;
* radial gradients are shaded along the line from the gradient's centre
  through the shape, rather than averaged to one colour.

Those fills are a fallback. Each shape also remembers its exact gradient and
paints it as Illustrator and browsers do: every stop, the focal point and
``gradientTransform``. The gradient follows the shape: at draw time the affine
map from the shape's points at load time to its current points is fitted and
applied, so moves, scales, rotations, flips and puppet rigging all carry the
gradient along. How it is painted depends on the Manim version:

* Manim 0.22 draws with a Cairo ``Camera``, which is patched
  (:func:`install_camera_gradients`) to paint a real Cairo linear or radial
  gradient;
* later Manim colours paths with *paints*. The shape gets a
  :class:`SVGGradientPaint`, which resolves, from the shape's current points,
  to an exact linear gradient or, for a radial one, to a colour field (a small
  image of the gradient) laid over the shape. Every renderer draws those.

:class:`~manim_puppet.svg_tree.LayeredSVG` always uses this.
:func:`enable_svg_gradients` also patches Manim's own :class:`SVGMobject`
(harmless if another gradient patch is also active).
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from contextvars import ContextVar

import cairo
import numpy as np
import svgelements as se
from manim import Camera, ManimColor, SVGMobject, VMobject

try:   # Manim after 0.22: colours are paints
    from manim.appearance.paint import ColorField, LinearGradient, Paint, SolidColor
    from manim.renderer.snapshot import RColorField, RLinearGradient
except ImportError:   # Manim 0.22
    Paint = None

#: Whether this Manim colours paths with paints (``mob.fill``) rather than rgbas.
PAINTS = Paint is not None

__all__ = ["SVGGradientPaint", "PAINTS", "enable_svg_gradients", "disable_svg_gradients", "install_camera_gradients",
           "read_svg_gradients",
           "gradients_from_tree", "apply_svg_gradient", "gradient_id", "finish_gradients"]

_SAMPLES = 9  # colours per gradient fill
_RESAMPLE = 65   # evenly spaced stops of an exact linear gradient (paints)
_FIELD = 64      # texels along the longer side of a radial gradient's field (paints)
_current: ContextVar[dict | None] = ContextVar("_pp_current_gradients", default=None)
_original: dict = {}


# --------------------------------------------------------------------------- parsing
def _local(tag):
    return tag.rsplit("}", 1)[-1]


def _style(el):
    out = {}
    for part in (el.get("style") or "").split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            out[k.strip()] = v.strip()
    return out


def _num(v, default=0.0):
    if v is None:
        return default
    v = v.strip()
    if v.endswith("%"):
        return float(v[:-1]) / 100
    return float(re.sub(r"[a-z]+$", "", v))


def _matrix(text):
    """An SVG transform list as a 3x3 matrix (svg coordinates)."""
    if not text:
        return np.eye(3)
    m = se.Matrix(text)
    return np.array([[m.a, m.c, m.e], [m.b, m.d, m.f], [0, 0, 1]], dtype=float)


def gradients_from_tree(root: ET.Element) -> dict:
    """``{id: {"kind", "stops": [(offset, rgb, opacity)], "attrib", "transform"}}``."""
    raw = {}
    for el in root.iter():
        kind = _local(el.tag)
        if kind not in ("linearGradient", "radialGradient") or not el.get("id"):
            continue
        stops = []
        for st in el:
            if _local(st.tag) != "stop":
                continue
            style = _style(st)
            color = style.get("stop-color", st.get("stop-color", "#000000"))
            opacity = _num(style.get("stop-opacity", st.get("stop-opacity")), 1.0)
            try:
                rgb = np.array(ManimColor(se.Color(color).hexrgb).to_rgb())
            except Exception:
                rgb = np.zeros(3)
            stops.append((_num(st.get("offset")), rgb, opacity))
        href = el.get("{http://www.w3.org/1999/xlink}href") or el.get("href")
        raw[el.get("id")] = dict(kind=kind, stops=stops, attrib=dict(el.attrib),
                                 href=href[1:] if href and href.startswith("#") else None)
    out = {}
    for gid, g in raw.items():
        stops, attrib, seen = g["stops"], dict(g["attrib"]), {gid}
        ref = g["href"]
        while ref and ref in raw and ref not in seen:  # inherit stops and attributes
            seen.add(ref)
            if not stops:
                stops = raw[ref]["stops"]
            for k, v in raw[ref]["attrib"].items():
                attrib.setdefault(k, v)
            ref = raw[ref]["href"]
        if not stops:
            continue
        out[gid] = dict(kind=g["kind"], stops=sorted(stops, key=lambda s: s[0]), attrib=attrib,
                        transform=_matrix(attrib.get("gradientTransform")))
    return out


def read_svg_gradients(path) -> dict:
    try:
        return gradients_from_tree(ET.parse(path).getroot())
    except (ET.ParseError, OSError):
        return {}


# --------------------------------------------------------------------------- colours
def _at(stops, t):
    """Colour and opacity at parameter t (padded at the ends, like SVG's default spread)."""
    t = float(np.clip(t, 0, 1))
    if t <= stops[0][0]:
        return stops[0][1], stops[0][2]
    for (o0, c0, a0), (o1, c1, a1) in zip(stops, stops[1:]):
        if t <= o1:
            u = 0 if o1 == o0 else (t - o0) / (o1 - o0)
            return c0 + (c1 - c0) * u, a0 + (a1 - a0) * u
    return stops[-1][1], stops[-1][2]


def _average(stops):
    cols = [_at(stops, t) for t in np.linspace(0, 1, 33)]
    a = np.array([c[1] for c in cols])
    rgb = np.array([c[0] for c in cols])
    w = np.maximum(a, 1e-3)
    return (rgb * w[:, None]).sum(0) / w.sum(), float(a.mean())


def _flat(mob, stops, base_opacity):
    rgb, op = _average(stops)
    mob.set_fill(ManimColor(rgb), opacity=base_opacity * op)
    _note_alpha(mob)


def _set_samples(mob, stops, d, ts, base_opacity):
    cols = [_at(stops, t) for t in ts]
    mob.set_fill([ManimColor(c) for c, _ in cols], opacity=[base_opacity * o for _, o in cols])
    mob._svg_gradient_direction = np.array([d[0], d[1], 0.0])  # svg coordinates (y down)
    _note_alpha(mob)


def _note_alpha(mob):
    paint = getattr(mob, "_svg_paint", None)
    if paint is not None:
        paint["alpha_ref"] = float(np.max(mob.get_fill_opacities(), initial=0.0))


def apply_svg_gradient(mob: VMobject, grad: dict, base_opacity: float = 1.0) -> None:
    """Give ``mob`` (still in SVG coordinates) the fill of gradient ``grad``."""
    stops = grad["stops"]
    if not mob.has_points():
        return _flat(mob, stops, base_opacity)
    a = grad["attrib"]
    user = a.get("gradientUnits", "objectBoundingBox") == "userSpaceOnUse"
    pts = mob.points[:, :2]
    lo, hi = pts.min(0), pts.max(0)
    _record_paint(mob, grad, user, lo, hi, base_opacity)

    def to_space(x, y):  # gradient coordinates -> svg coordinates
        if user:
            return (grad["transform"] @ np.array([x, y, 1.0]))[:2]
        return lo + np.array([x, y]) * (hi - lo)

    if grad["kind"] == "linearGradient":
        p1 = to_space(_num(a.get("x1"), 0), _num(a.get("y1"), 0))
        p2 = to_space(_num(a.get("x2"), 1), _num(a.get("y2"), 0))
        d = p2 - p1
        length = np.linalg.norm(d)
        if length < 1e-9:
            return _flat(mob, stops, base_opacity)
        d = d / length
        proj = pts @ d
        ts = (np.linspace(proj.min(), proj.max(), _SAMPLES) - p1 @ d) / length
        return _set_samples(mob, stops, d, ts, base_opacity)

    # radial: shade along the line from the centre through the shape's middle
    c = to_space(_num(a.get("cx"), 0.5), _num(a.get("cy"), 0.5))
    rx = np.linalg.norm(to_space(_num(a.get("cx"), 0.5) + _num(a.get("r"), 0.5),
                                 _num(a.get("cy"), 0.5)) - c)
    ry = np.linalg.norm(to_space(_num(a.get("cx"), 0.5),
                                 _num(a.get("cy"), 0.5) + _num(a.get("r"), 0.5)) - c)
    r = np.sqrt(max(rx * ry, 1e-18))
    mid = (lo + hi) / 2
    d = mid - c
    if r < 1e-9 or np.linalg.norm(d) < 1e-6 * max(np.linalg.norm(hi - lo), 1e-9):
        return _flat(mob, stops, base_opacity)
    d = d / np.linalg.norm(d)
    proj = pts @ d
    ts = np.abs(np.linspace(proj.min(), proj.max(), _SAMPLES) - c @ d) / r
    _set_samples(mob, stops, d, ts, base_opacity)


def _record_paint(mob, grad, user, lo, hi, base_opacity):
    """Remember the exact gradient, for :func:`install_camera_gradients`."""
    a = grad["attrib"]
    G = grad["transform"]
    if not user:   # objectBoundingBox: unit square -> the shape's box, then the transform
        size = np.maximum(hi - lo, 1e-9)
        G = np.array([[size[0], 0, lo[0]], [0, size[1], lo[1]], [0, 0, 1.0]]) @ G
    if grad["kind"] == "linearGradient":
        geom = tuple(_num(a.get(k), d) for k, d in (("x1", 0), ("y1", 0), ("x2", 1), ("y2", 0)))
    else:
        cx, cy, r = _num(a.get("cx"), 0.5), _num(a.get("cy"), 0.5), _num(a.get("r"), 0.5)
        geom = (_num(a.get("fx"), cx), _num(a.get("fy"), cy), cx, cy, r)
    mob._svg_paint = {"kind": grad["kind"], "stops": grad["stops"], "G": G, "geom": geom,
                      "ref": mob.points[:, :2].copy(), "base": base_opacity, "alpha_ref": None}


def gradient_id(shape) -> str | None:
    fill = shape.values.get("fill") if hasattr(shape, "values") else None
    if fill and "url(" in str(fill):
        m = re.search(r"url\(\s*#([^)\s]+)\s*\)", str(fill))
        if m:
            return m.group(1)
    return None


def base_fill_opacity(shape) -> float:
    fill = getattr(shape, "fill", None)
    try:
        return float(fill.opacity) if fill is not None and fill.opacity is not None else 1.0
    except (TypeError, ValueError):
        return 1.0


def finish_gradients(mobject) -> None:
    """Flip stored directions from SVG (y down) into Manim coordinates (y up),
    and, with paints, give each shape its exact gradient."""
    for mob in mobject.get_family():
        d = getattr(mob, "_svg_gradient_direction", None)
        if d is not None:
            d = np.array([d[0], -d[1], 0.0])
            if not PAINTS:
                mob.set_sheen_direction(d, family=False)
            elif isinstance(mob.fill, LinearGradient):
                mob.fill = mob.fill.with_direction(d)
            del mob._svg_gradient_direction
        record = getattr(mob, "_svg_paint", None)
        if PAINTS and record is not None and not isinstance(mob.fill, SVGGradientPaint):
            mob.fill = SVGGradientPaint(record, mob.fill)


def resplit_gradient(mob, split) -> None:
    """Keep ``mob``'s gradient exact after its curves were split into more
    pieces: ``split`` splits the gradient's load-time points the same way."""
    record = getattr(mob, "_svg_paint", None)
    if record is None:
        return
    record["ref"] = np.asarray(split(record["ref"]), dtype=float)
    paint = mob.__dict__.get("fill") if PAINTS else None
    if PAINTS and isinstance(paint, SVGGradientPaint):
        mob.fill = paint._replace(_ref=record["ref"])


# --------------------------------------------------------------------------- paints (Manim > 0.22)
def _stop_table(offsets, rgb, alphas, t):
    """RGBA at parameters ``t`` (padded at the ends, like SVG's default spread)."""
    t = np.clip(np.asarray(t, dtype=float), 0.0, 1.0)
    cols = [np.interp(t, offsets, rgb[:, k]) for k in range(3)]
    return np.stack([*cols, np.interp(t, offsets, alphas)], axis=-1)


def _radial_t(u, f, c, r):
    """Gradient parameter of points ``u`` (n, 2) for a radial gradient with focal
    point ``f``, centre ``c`` and radius ``r`` (the circles centred on f + t(c - f)
    with radius t r, as SVG and Cairo define it)."""
    d = u - f
    e = np.asarray(c, float) - f
    de = d @ e
    dd = (d * d).sum(1)
    a = e @ e - r * r
    if abs(a) < 1e-12:
        return np.where(de > 1e-12, dd / (2 * np.maximum(de, 1e-12)), np.inf)
    disc = np.sqrt(np.maximum(de * de - a * dd, 0.0))
    return np.maximum((de + disc) / a, (de - disc) / a)


if PAINTS:
    class SVGGradientPaint(Paint):
        """An SVG linear or radial gradient as a Manim paint.

        ``resolve`` fits the affine map from the shape's points at load time to
        the points it is drawn with, then gives the renderer an exact linear
        gradient, or a colour field holding the radial gradient, carried by that
        map. A shape whose points no longer match (reshaped by a Transform) is
        painted with ``fallback``, the sampled approximation.

        The colour stops (``rgbas``) are the SVG stops, so a shape's opacities can
        be read, set per stop and restored exactly.
        """

        __slots__ = ("_kind", "_offsets", "_rgb", "_base", "_alphas", "_G", "_geom",
                     "_ref", "_fallback", "_field", "_corners")
        _not_value = Paint._not_value | {"_field", "_corners"}

        def __init__(self, record: dict, fallback: Paint):
            stops = record["stops"]
            base = np.array([record["base"] * op for _, _, op in stops], dtype=float)
            values = dict(
                _kind=record["kind"],
                _offsets=np.array([o for o, _, _ in stops], dtype=float),
                _rgb=np.array([c for _, c, _ in stops], dtype=float).reshape(-1, 3),
                _base=base, _alphas=base.copy(),
                _G=np.asarray(record["G"], dtype=float),
                _geom=np.asarray(record["geom"], dtype=float),
                _ref=np.asarray(record["ref"], dtype=float),
            )
            for k, v in values.items():
                if isinstance(v, np.ndarray):
                    v.flags.writeable = False
                object.__setattr__(self, k, v)
            object.__setattr__(self, "_fallback", fallback)
            field = corners = None
            if self._kind == "radialGradient" and len(self._ref) >= 3:
                field, corners = self._make_field()
            object.__setattr__(self, "_field", field)
            object.__setattr__(self, "_corners", corners)

        def _replace(self, **changes) -> "SVGGradientPaint":
            new = object.__new__(type(self))
            for name in self.__slots__:
                value = changes.get(name, getattr(self, name))
                if isinstance(value, np.ndarray) and name in changes:
                    value = value.copy()
                    value.flags.writeable = False
                object.__setattr__(new, name, value)
            return new

        # -- colours ----------------------------------------------------------
        @property
        def rgbas(self):
            out = np.column_stack([self._rgb, self._alphas])
            out.flags.writeable = False
            return out

        def with_opacity(self, opacity) -> "SVGGradientPaint":
            n = len(self._alphas)
            if np.ndim(opacity) == 0:
                a = np.full(n, float(opacity))
            else:
                a = np.array([0.0 if o is None else float(o) for o in opacity])
                if len(a) != n:   # another number of stops: spread them over ours
                    a = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, max(len(a), 1)),
                                  a if len(a) else [0.0])
            return self._replace(_alphas=a)

        def with_colors(self, colors) -> Paint:
            """New colours replace the gradient with Manim's own paint."""
            cols = ["#000000" if c is None else c for c in colors]
            if len(cols) == 1:
                return SolidColor(cols[0], opacity=float(self._alphas.max(initial=0.0)))
            direction = getattr(self._fallback, "direction", None)
            return LinearGradient(cols, opacities=float(self._alphas.max(initial=0.0)),
                                  **({} if direction is None else {"direction": direction}))

        def _scale(self) -> float:
            """Current opacity relative to the opacity at load time."""
            top = float(self._base.max(initial=0.0))
            return float(self._alphas.max(initial=0.0)) / top if top > 0 else 0.0

        def interpolate(self, end, alpha):
            if (isinstance(end, SVGGradientPaint) and end._kind == self._kind
                    and np.array_equal(end._offsets, self._offsets)
                    and np.array_equal(end._G, self._G) and np.array_equal(end._ref, self._ref)):
                return self._replace(_alphas=self._alphas + (end._alphas - self._alphas) * alpha,
                                     _rgb=self._rgb + (end._rgb - self._rgb) * alpha)
            return Paint.interpolate(self, end, alpha)

        # -- drawing ----------------------------------------------------------
        def _make_field(self):
            """The radial gradient sampled over the shape's box (svg coordinates)."""
            lo, hi = self._ref.min(0), self._ref.max(0)
            pad = 0.02 * (hi - lo) + 1e-9
            lo, hi = lo - pad, hi + pad
            w, h = hi - lo
            cols = max(2, int(round(_FIELD * w / max(w, h))))
            rows = max(2, int(round(_FIELD * h / max(w, h))))
            jj, ii = np.meshgrid((np.arange(cols) + 0.5) / cols, (np.arange(rows) + 0.5) / rows)
            q = np.stack([lo[0] + jj.ravel() * w, lo[1] + ii.ravel() * h, np.ones(jj.size)])
            u = (np.linalg.inv(self._G) @ q)[:2].T          # svg -> gradient space
            fx, fy, cx, cy, r = self._geom
            t = _radial_t(u, np.array([fx, fy]), np.array([cx, cy]), r)
            grid = _stop_table(self._offsets, self._rgb, self._base, t).reshape(rows, cols, 4)
            corners = np.array([[lo[0], lo[1]], [hi[0], lo[1]], [lo[0], hi[1]]])
            return ColorField(np.clip(grid, 0, 1), np.c_[corners, np.zeros(3)]), corners

        def _fallback_resolve(self, points):
            fb = self._fallback
            k = self._scale()
            return fb.with_opacity((np.asarray(fb.opacities) * k).tolist()).resolve(points)

        def resolve(self, points):
            pts = np.asarray(points, dtype=float)
            if len(pts) != len(self._ref) or len(pts) < 3:
                return self._fallback_resolve(points)
            X = np.hstack([self._ref, np.ones((len(pts), 1))])
            A, *_ = np.linalg.lstsq(X, pts[:, :2], rcond=None)
            S = np.vstack([A.T, [0.0, 0.0, 1.0]])          # svg at load time -> scene
            M = S @ self._G                                # gradient space -> scene
            if abs(np.linalg.det(M[:2, :2])) < 1e-18:
                return self._fallback_resolve(points)
            z = float(pts[:, 2].mean())
            if self._kind == "linearGradient":
                x1, y1, x2, y2 = self._geom
                p1, d = np.array([x1, y1]), np.array([x2 - x1, y2 - y1])
                if d @ d < 1e-18:
                    return self._fallback_resolve(points)
                w = d / (d @ d)                            # t(u) = w . (u - p1)
                g = np.linalg.inv(M)[:2, :2].T @ w         # t changes along g in the scene
                start = (M @ np.r_[p1, 1.0])[:2]
                end = start + g / (g @ g)
                rgbas = _stop_table(self._offsets, self._rgb, self._alphas,
                                    np.linspace(0, 1, _RESAMPLE))
                return RLinearGradient(np.r_[start, z], np.r_[end, z], np.clip(rgbas, 0, 1))
            if self._field is None:
                return self._fallback_resolve(points)
            c = (S @ np.c_[self._corners, np.ones(3)].T)[:2].T
            return RColorField(self._field.grid, np.c_[c, np.full(3, z)],
                               min(self._scale(), 1.0), self._field.grid_id)
else:
    SVGGradientPaint = None


# --------------------------------------------------------------------------- exact painting
def _pattern(camera, vmobject):
    """A Cairo gradient for ``vmobject``'s fill, or ``None`` to use Manim's fill."""
    paint = getattr(vmobject, "_svg_paint", None)
    if paint is None or not paint["alpha_ref"]:
        return None
    pts = camera.transform_points_pre_display(vmobject, vmobject.points)
    ref = paint["ref"]
    if len(pts) != len(ref) or len(pts) < 3:
        return None   # reshaped since loading (e.g. a Transform): keep the approximation
    # affine map: svg coordinates at load time -> current drawing coordinates
    X = np.hstack([ref, np.ones((len(ref), 1))])
    A, *_ = np.linalg.lstsq(X, pts[:, :2], rcond=None)
    M = np.vstack([A.T, [0.0, 0.0, 1.0]]) @ paint["G"]   # gradient space -> drawing
    if abs(np.linalg.det(M[:2, :2])) < 1e-18:
        return None
    k = float(np.max(vmobject.get_fill_opacities(), initial=0.0)) / paint["alpha_ref"]
    if paint["kind"] == "linearGradient":
        pat = cairo.LinearGradient(*paint["geom"])
    else:
        fx, fy, cx, cy, r = paint["geom"]
        pat = cairo.RadialGradient(fx, fy, 0.0, cx, cy, r)
    for offset, rgb, op in paint["stops"]:
        # the Cairo surface stores BGR, as in Manim's own set_cairo_context_color
        pat.add_color_stop_rgba(float(np.clip(offset, 0, 1)), rgb[2], rgb[1], rgb[0],
                                float(np.clip(paint["base"] * op * k, 0, 1)))
    pat.set_extend(cairo.EXTEND_PAD)
    Mi = np.linalg.inv(M)   # Cairo wants drawing -> pattern space
    pat.set_matrix(cairo.Matrix(Mi[0, 0], Mi[1, 0], Mi[0, 1], Mi[1, 1], Mi[0, 2], Mi[1, 2]))
    return pat


def _apply_fill(self, ctx, vmobject):
    pat = _pattern(self, vmobject) if getattr(vmobject, "_svg_paint", None) is not None else None
    if pat is None:
        return _camera_original["apply_fill"](self, ctx, vmobject)
    ctx.set_source(pat)
    ctx.fill_preserve()
    return self


_camera_original: dict = {}


def install_camera_gradients():
    """Make Manim's Cairo camera paint SVG gradients exactly (idempotent).

    Only shapes given a gradient by this module are affected.
    """
    if PAINTS:
        return   # paints draw the gradients (SVGGradientPaint); no camera to patch
    if not _camera_original:
        _camera_original["apply_fill"] = Camera.apply_fill
        Camera.apply_fill = _apply_fill


# --------------------------------------------------------------------------- global patch
def _apply_style_to_mobject(mob, shape):
    _original["apply_style_to_mobject"](mob, shape)
    grads = _current.get()
    gid = gradient_id(shape)
    if grads and gid in grads:
        apply_svg_gradient(mob, grads[gid], base_fill_opacity(shape))
    return mob


def _generate_mobject(self):
    token = _current.set(read_svg_gradients(self.get_file_path()))
    try:
        result = _original["generate_mobject"](self)
    finally:
        _current.reset(token)
    finish_gradients(self)
    return result


def enable_svg_gradients():
    """Patch Manim's :class:`SVGMobject` to draw gradient fills everywhere."""
    install_camera_gradients()
    if _original:
        return
    _original["apply_style_to_mobject"] = SVGMobject.__dict__["apply_style_to_mobject"].__func__
    _original["generate_mobject"] = SVGMobject.generate_mobject
    SVGMobject.apply_style_to_mobject = staticmethod(_apply_style_to_mobject)
    SVGMobject.generate_mobject = _generate_mobject


def disable_svg_gradients():
    if not _original:
        return
    SVGMobject.apply_style_to_mobject = staticmethod(_original.pop("apply_style_to_mobject"))
    SVGMobject.generate_mobject = _original.pop("generate_mobject")
