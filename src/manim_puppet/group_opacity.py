"""Group opacity for Manim: fade a group as one picture.

Importing this module patches Manim (Cairo renderer, Manim 0.22 and the Manim
after it) so that

* ``FadeIn`` and ``FadeOut`` fade what they are given as one picture, and
* ``set_opacity`` on a mobject with submobjects (a ``VGroup``, ``Text``,
  ``MathTex``, a puppet, ...) sets the opacity of the whole group,

instead of making every shape transparent on its own. Shapes that overlap in
the group no longer show through each other, and shapes that are hidden
(opacity 0) stay hidden, as in any drawing program's layer opacity.

The group and everything in it are drawn at full strength into a layer of
their own, which is then blended onto the frame. Opacities of nested groups
multiply, so ``group.set_opacity(0.2)`` then ``group[0].set_opacity(1)`` leaves
``group[0]`` at 0.2, as with layers inside layers.

What stays as it was:

* ``set_opacity`` on a single shape or image, and with ``family=False``:
  it sets the shape's own fill and stroke opacity (a ``Circle`` with no fill
  still gets one at ``set_opacity(0.5)``).
* ``set_opacity`` called from inside Manim itself, which was written for that
  (``set_opacity_by_tex``, ``Write``'s cursor, the banner, ...).
* ``FadeIn``/``FadeOut`` with a ``lag_ratio``, which fade one part after another.
* Everything with the OpenGL renderer.

``mob.set_member_opacity(x)`` is the old ``set_opacity``, for when every shape
should be set on its own, and ``FadeIn(mob, group=False)`` is the old fade.
``mob.set_group_opacity(x)`` sets a group opacity on any mobject, a single
shape too. All of them animate with ``.animate``.

``uninstall()`` puts Manim back as it was. Setting the environment variable
``MANIM_GROUP_OPACITY=0`` before the import leaves Manim unpatched.
"""
from __future__ import annotations

import itertools as it
import os
import sys

import cairo
import numpy as np
from manim import Mobject, config

__all__ = ["install", "uninstall", "is_installed", "native"]

#: What the patch stores on a mobject, shared by every copy of this module
#: (more than one package may ship one): whichever is imported first patches
#: Manim, and the others use it.
_ATTR = "_group_opacity"
_MARK = "_group_opacity_patch"
PROTOCOL = 1


# ------------------------------------------------------------------- the setting
def get_group_opacity(self: Mobject) -> float:
    """The opacity this mobject's family is drawn with, as one layer (1: none)."""
    return getattr(self, _ATTR, 1.0)


def set_group_opacity(self: Mobject, opacity: float) -> Mobject:
    """Draw this mobject and its family as one layer at ``opacity``."""
    setattr(self, _ATTR, float(np.clip(opacity, 0.0, 1.0)))
    return self


def _opengl() -> bool:
    return str(getattr(config, "renderer", "cairo")).lower().endswith("opengl")


def _from_manim(depth: int = 2) -> bool:
    """Whether the caller is Manim's own code (not ``.animate``, which calls a
    method on the user's behalf)."""
    f = sys._getframe(depth)
    return (f.f_globals.get("__name__", "").startswith("manim.")
            and f.f_code.co_name != "update_target")


# Originals, to call and to put back.
_saved: dict = {}


def _original(cls, name):
    return _saved.get((cls, name))


def _make_set_opacity(cls):
    native = cls.__dict__.get("set_opacity")

    def set_opacity(self, opacity, *args, **kwargs):
        family = kwargs.get("family", args[0] if args else True)
        if (family and self.submobjects and not _opengl() and not _from_manim()):
            return set_group_opacity(self, opacity)
        return _member_opacity(self, native, opacity, *args, **kwargs)

    set_opacity.__doc__ = (
        "Set the opacity. On a mobject with submobjects this is the opacity of "
        "the group drawn as one picture (see ``set_group_opacity``); on a "
        "single shape, or with ``family=False``, the shape's own fill and "
        "stroke opacity, as ``set_member_opacity``.")
    set_opacity._group_opacity_native = native
    return set_opacity


def _member_opacity(self, native, opacity, *args, **kwargs):
    if native is not None:
        return native(self, opacity, *args, **kwargs)
    # A plain Mobject or Group (no set_opacity of its own in Manim 0.22):
    # pass it on to the members that have one.
    for m in self.submobjects:
        set_member_opacity(m, opacity, *args, **kwargs)
    return self


def set_member_opacity(self: Mobject, opacity: float, *args, **kwargs) -> Mobject:
    """Manim's own ``set_opacity``: the fill and stroke opacity of every shape
    in the family, set on its own."""
    for klass in type(self).__mro__:
        f = klass.__dict__.get("set_opacity")
        if f is None:
            continue
        if hasattr(f, "_group_opacity_native"):                 # one of ours
            return _member_opacity(self, f._group_opacity_native, opacity, *args, **kwargs)
        return f(self, opacity, *args, **kwargs)                 # a subclass's own
    return _member_opacity(self, None, opacity, *args, **kwargs)


# ------------------------------------------------------- interpolating, animating
def _patch_interpolate():
    original = Mobject.interpolate

    def interpolate(self, mobject1, mobject2, alpha, *args, **kwargs):
        out = original(self, mobject1, mobject2, alpha, *args, **kwargs)
        a, b = get_group_opacity(mobject1), get_group_opacity(mobject2)
        if a != 1.0 or b != 1.0 or hasattr(self, _ATTR):
            setattr(self, _ATTR, a + (b - a) * alpha)
        return out

    _replace(Mobject, "interpolate", interpolate)


def _patch_transform():
    """Make ``Transform`` (and so ``.animate``) blend group opacities too: it
    interpolates only family members with points, and a group has none."""
    from manim import Transform

    begin, interpolate_mobject = Transform.begin, Transform.interpolate_mobject

    def begin_(self):
        begin(self)
        fams = [m.get_family() for m in (self.mobject, self.starting_mobject, self.target_copy)]
        self._group_opacity_members = (
            [ms for ms in zip(*fams) if any(hasattr(m, _ATTR) for m in ms)]
            if len(fams[0]) == len(fams[1]) == len(fams[2]) else [])

    def interpolate_mobject_(self, alpha):
        interpolate_mobject(self, alpha)
        members = getattr(self, "_group_opacity_members", None)
        if members:
            a = self.rate_func(alpha)
            for m, s0, s1 in members:
                o0, o1 = get_group_opacity(s0), get_group_opacity(s1)
                setattr(m, _ATTR, o0 + (o1 - o0) * a)

    _replace(Transform, "begin", begin_)
    _replace(Transform, "interpolate_mobject", interpolate_mobject_)


def _patch_fades():
    """``FadeIn``/``FadeOut`` fade the group as one picture. With no shift and
    no scale nothing is copied and no point moves: one number changes per
    frame. With a shift or scale the points still move as before."""
    from manim.animation.fading import FadeIn, FadeOut, _Fade
    from manim import Transform

    init = _Fade.__init__
    faded_copy = _Fade._create_faded_mobject

    def __init__(self, *mobjects, group: bool = True, **kwargs):
        init(self, *mobjects, **kwargs)
        self._fade_parts = mobjects
        self._group_fade = bool(group) and not _opengl() and not self.lag_ratio
        self._fade_only = self._group_fade and not np.any(self.shift_vector) and self.scale_factor == 1

    def _create_faded_mobject(self, fadeIn):
        if not getattr(self, "_group_fade", False):
            return faded_copy(self, fadeIn)
        faded = self.mobject.copy()
        direction = -1 if fadeIn and not self.point_target else 1
        faded.shift(self.shift_vector * direction)
        faded.scale(self.scale_factor)
        # FadeOut(a, b) fades a Group(a, b) that is not in the scene: fade its parts.
        for part in (faded.submobjects if len(self._fade_parts) > 1 else [faded]):
            set_group_opacity(part, 0.0)
        return faded

    def begin(self):
        if not getattr(self, "_fade_only", False):
            return Transform.begin(self)
        parts = self.mobject.submobjects if len(self._fade_parts) > 1 else [self.mobject]
        self._fade_layers = [(p, get_group_opacity(p)) for p in parts]
        self.target_mobject = self.target_copy = self.starting_mobject = self.mobject
        if self.suspend_mobject_updating:
            self.mobject.suspend_updating()
        self.interpolate(0)

    def interpolate_mobject(self, alpha):
        if not getattr(self, "_fade_only", False):
            return Transform.interpolate_mobject(self, alpha)
        a = self.rate_func(alpha)
        shown = a if self.is_introducer() else 1 - a
        for part, opacity in self._fade_layers:
            setattr(part, _ATTR, opacity * shown)

    for name, f in (("__init__", __init__), ("_create_faded_mobject", _create_faded_mobject),
                    ("begin", begin), ("interpolate_mobject", interpolate_mobject)):
        _replace(_Fade, name, f)
    for cls in (FadeIn, FadeOut):
        doc = cls.__doc__ or ""
        if "group=False" not in doc:
            _replace(cls, "__doc__", doc + (
                "\n\n    With group opacity installed, the mobjects fade as one picture "
                "each; pass ``group=False`` (or a ``lag_ratio``) to fade every "
                "shape on its own.\n"))


# --------------------------------------------------------- which group is where
def _stacks(mobjects, key):
    """For each mobject inside a group drawn as a layer, the groups around it,
    outermost first; and the keys of the mobjects in a group at opacity 0."""
    stacks: dict = {}
    hidden: set = set()

    def walk(m, stack, off):
        o = getattr(m, _ATTR, 1.0)
        if o < 1.0:
            stack = stack + (m,)
            off = off or o <= 0.0
        if off:
            hidden.add(key(m))
        elif stack:
            stacks[key(m)] = stack
        for s in m.submobjects:
            walk(s, stack, off)

    for m in mobjects:
        walk(m, (), False)
    return stacks, hidden


def _composite(under: np.ndarray, layer: np.ndarray, alpha: float) -> None:
    """Blend ``layer`` onto ``under`` (both RGBA frames) at ``alpha``, in place."""
    h, w = under.shape[:2]
    fmt = cairo.FORMAT_ARGB32
    dst = cairo.ImageSurface.create_for_data(memoryview(under).cast("B"), fmt, w, h)
    src = cairo.ImageSurface.create_for_data(
        memoryview(np.ascontiguousarray(layer)).cast("B"), fmt, w, h)
    ctx = cairo.Context(dst)
    ctx.set_source_surface(src)
    ctx.paint_with_alpha(alpha)
    dst.flush()


def _draw_in_layers(items, stack_of, draw, open_layer, close_layer):
    """Draw ``items`` in runs, opening and closing a layer as they enter and
    leave a group."""
    open_groups: list = []
    for stack, run in it.groupby(items, stack_of):
        keep = 0
        while keep < min(len(open_groups), len(stack)) and open_groups[keep] is stack[keep]:
            keep += 1
        while len(open_groups) > keep:
            close_layer(open_groups.pop())
        for g in stack[keep:]:
            open_layer(g)
            open_groups.append(g)
        draw(list(run))
    while open_groups:
        close_layer(open_groups.pop())


# -------------------------------------------------------------- Manim 0.22 Camera
def _patch_camera() -> bool:
    try:
        from manim.camera.camera import Camera
    except ImportError:
        return False
    if not hasattr(Camera, "capture_mobjects") or not hasattr(Camera, "type_or_raise"):
        return False
    original = Camera.capture_mobjects

    def capture_mobjects(self, mobjects, **kwargs):
        mobjects = list(mobjects)
        stacks, hidden = _stacks(mobjects, id)
        if not stacks and not hidden:
            return original(self, mobjects, **kwargs)
        saved: list = []

        def draw(run):
            for t, group in it.groupby(run, self.type_or_raise):
                self.display_funcs[t](list(group), self.pixel_array)

        def open_layer(g):
            saved.append(self.pixel_array)
            self.pixel_array = np.zeros_like(self.pixel_array)

        def close_layer(g):
            layer, self.pixel_array = self.pixel_array, saved.pop()
            _composite(self.pixel_array, layer, get_group_opacity(g))

        flat = [m for m in self.get_mobjects_to_display(mobjects, **kwargs) if id(m) not in hidden]
        _draw_in_layers(flat, lambda m: stacks.get(id(m), ()), draw, open_layer, close_layer)

    _replace(Camera, "capture_mobjects", capture_mobjects)
    return True


# ------------------------------------------ the Manim after 0.22 (Cairo renderer)
_frame: dict = {"stacks": {}}


def _patch_renderer() -> bool:
    try:
        from manim.renderer.cairo.rendering import _CairoDrawingContext
        from manim.renderer.frame import FrameBuilder
    except ImportError:
        return False
    nodes, draw_nodes = FrameBuilder.nodes, _CairoDrawingContext.draw_nodes

    def nodes_(self, camera, mobjects, *args, **kwargs):
        mobjects = list(mobjects)
        stacks, hidden = _stacks(mobjects, lambda m: m.uid)
        _frame["stacks"] = stacks
        built = nodes(self, camera, mobjects, *args, **kwargs)
        if not stacks and not hidden:
            return built
        # A renderer keeps the drawing of leading nodes whose keys did not
        # change. Group opacity is not in a node's key, and a group is drawn
        # whole into its layer: nodes in a group get no key, so what is kept
        # ends before the group, which is drawn anew while it is faded.
        return [n._replace(key=None) if n.uid in stacks else n
                for n in built if n.uid not in hidden]

    def draw_nodes_(self, frame_nodes):
        stacks = _frame["stacks"]
        if not stacks:
            return draw_nodes(self, frame_nodes)
        target, saved = self.target, []

        def surface():
            return target.get_context(self.camera).get_target()

        def open_layer(g):
            surface().flush()
            saved.append(target.pixels.copy())
            target.clear()
            surface().mark_dirty()

        def close_layer(g):
            surface().flush()
            layer = target.pixels.copy()
            np.copyto(target.pixels, saved.pop())
            _composite(target.pixels, layer, get_group_opacity(g))
            surface().mark_dirty()

        _draw_in_layers(frame_nodes, lambda n: stacks.get(n.uid, ()),
                        lambda run: draw_nodes(self, run), open_layer, close_layer)

    _replace(FrameBuilder, "nodes", nodes_)
    _replace(_CairoDrawingContext, "draw_nodes", draw_nodes_)
    return True


# --------------------------------------------------------------------- install
def _replace(owner, name, value):
    if (owner, name) not in _saved:
        _saved[(owner, name)] = owner.__dict__.get(name, _MISSING)
    setattr(owner, name, value)


_MISSING = object()


def is_installed() -> bool:
    """Whether Manim is patched (by this copy of the module or another)."""
    return getattr(Mobject, _MARK, None) is not None


def install() -> str | None:
    """Patch Manim. Returns what was patched, or ``None`` if Manim was already
    patched (by this module or another copy of it) or the patch was turned off
    with ``MANIM_GROUP_OPACITY=0``."""
    if is_installed() or os.environ.get("MANIM_GROUP_OPACITY", "1") == "0":
        return None
    if _patch_renderer():
        drawing = "Cairo renderer"
    elif _patch_camera():
        drawing = "Camera (Manim 0.22)"
    else:                                   # pragma: no cover
        uninstall()
        raise RuntimeError("group opacity: found no Cairo drawing to patch")

    from manim import Group, ImageMobject, VMobject
    for cls in dict.fromkeys((Mobject, Group, VMobject, ImageMobject)):
        if cls is Mobject or "set_opacity" in cls.__dict__:
            _replace(cls, "set_opacity", _make_set_opacity(cls))
    _replace(Mobject, "set_group_opacity", set_group_opacity)
    _replace(Mobject, "get_group_opacity", get_group_opacity)
    _replace(Mobject, "set_member_opacity", set_member_opacity)
    _patch_interpolate()
    _patch_transform()
    _patch_fades()
    _replace(Mobject, _MARK, (PROTOCOL, __name__))
    return drawing


def _owner():
    """The copy of this module that patched Manim (this one, or another)."""
    mark = getattr(Mobject, _MARK, None)
    return sys.modules.get(mark[1]) if mark else None


def uninstall() -> None:
    """Put Manim back as it was (whichever copy of this module patched it)."""
    owner = _owner()
    if owner is not None and owner is not sys.modules[__name__]:
        return owner.uninstall()
    for (owner_cls, name), value in reversed(list(_saved.items())):
        if value is _MISSING:
            if name in owner_cls.__dict__:
                delattr(owner_cls, name)
        else:
            setattr(owner_cls, name, value)
    _saved.clear()


class native:
    """``with native():`` runs Manim unpatched for a while (tests, comparisons)."""

    def __enter__(self):
        self._owner = _owner()
        if self._owner is not None:
            self._owner.uninstall()
        return self

    def __exit__(self, *exc):
        if self._owner is not None:
            self._owner.install()
        return False


INSTALLED = install()
