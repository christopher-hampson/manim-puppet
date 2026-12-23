"""The :class:`Puppet` mobject."""

from __future__ import annotations

import random
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from manim import VGroup, VMobject

from . import ik
from .naming import (BREATHE_NAMES, DEFAULT_LIMITS, LIMB_TEMPLATES, PARALLAX, ROLE_NAMES,
                     VIEW_NAMES, VISEME_FALLBACKS,
                     canonical_viseme, is_handle_name, norm)
from . import bundle as _bundle
from .dangle import DangleChain, DangleSettings
from .idle import IdleMotion, IdleSettings
from .deform import LayerMesh
from .svg_tree import LayeredSVG, Node
from .tracks import MotionTrack, Pose, VisemeTrack

I3 = np.eye(3)
#: strengths that are not pose channels: "arms" scales tracked arms (arm.* channels)
EXTRA_STRENGTH = ("arms",)
_ARM_SIDES = ("screen_left", "screen_right")
_ANCHOR = 0.1  # size of the placement anchor's unit vectors
_ANCHOR_FRAC = 0.25  # anchors: points farther than this x (2 x longest bone) from all bones


def _T(v):
    M = np.eye(3)
    M[:2, 2] = v[:2]
    return M


def _S(sx, sy, about):
    return _T(about) @ np.diag([sx, sy, 1.0]) @ _T(-np.asarray(about[:2]))


def _apply(M, p):
    return M[:2, :2] @ np.asarray(p)[:2] + M[:2, 2]


@dataclass
class Limb:
    """A chain of layers solved with IK."""

    name: str
    segments: list[str]           #: node keys, root first
    rest_joints: np.ndarray       #: (n+1, 2): one per segment + effector
    attach: list[str] = field(default_factory=list)  #: follow the last segment
    bend: float = 1.0
    parent: str | None = None
    last_solution: np.ndarray | None = None
    #: layer deformed as a mesh by this limb (None: rigid segments)
    mesh: str | None = None


@dataclass
class _Performance:
    lipsync: VisemeTrack | None
    motion: MotionTrack | None
    start: float
    duration: float
    loop: bool


class Puppet(VGroup):
    """A rigged character built from layered SVG artwork.

    Parameters
    ----------
    source
        A ``.pupp`` bundle (folder or zipped file), or for older puppets an
        ``.svg`` file or a ``.toml`` puppet file whose ``svg`` key points at
        the artwork. See "Puppet bundles" in the README.
    height
        Height of the puppet in scene units.
    show_handles
        Draw the joint/pivot markers instead of hiding them (for debugging).
    auto_blink
        Blink every few seconds on its own, like Character Animator's
        auto-blink behaviour.
    idle
        Add the small, restless movement of motion capture (slow head drift,
        eye saccades, brow twitches), so a keyframed puppet
        doesn't look frozen. ``True`` for the defaults, or a dict of
        settings such as ``{"amount": 0.7, "speed": 1.2}``. See :meth:`idle`.
        Defaults to the bundle's ``[idle]`` table, else off.
    """

    def __init__(self, source, *, height: float = 6.0, show_handles: bool = False,
                 auto_blink: bool = False, breathing: bool | None = None, idle: bool | dict | None = None,
                 strength: dict | None = None, limits: dict | None = None, **kwargs):
        super().__init__(**kwargs)
        source = Path(source)
        self.config = {}
        #: the bundle folder, for a ``.pupp`` puppet (a zipped one is unpacked into a cache)
        self.bundle: Path | None = None
        if source.is_dir() or source.suffix.lower() == _bundle.SUFFIX:
            self.bundle = _bundle.open_bundle(source)
            self.config = tomllib.loads((self.bundle / _bundle.MANIFEST).read_text())
            fmt = self.config.get("format", _bundle.FORMAT)
            if not isinstance(fmt, int) or fmt > _bundle.FORMAT:
                raise _bundle.BundleError(f"{source.name} uses bundle format {fmt}; this version of "
                                          f"manim-puppet reads format {_bundle.FORMAT}: upgrade it")
            svg_path = self.bundle / _bundle.ARTWORK
            height = self.config.get("height", height)
        elif source.suffix.lower() == ".toml":
            self.config = tomllib.loads(source.read_text())
            svg_path = (source.parent / self.config["svg"]).resolve()
            height = self.config.get("height", height)
        else:
            svg_path = source
        self.source = source
        self.tree = LayeredSVG(svg_path, height=height)
        self.nodes = self.tree.nodes

        # placement anchor: tracks shift/scale/rotate applied by the user
        self._anchor_rest = self.tree.get_center()
        anchor = VMobject(stroke_width=0, fill_opacity=0)
        o = self._anchor_rest
        anchor.points = np.array([o, o + _ANCHOR * np.array([1, 0, 0]),
                                  o + _ANCHOR * np.array([0, 1, 0]), o])
        self._anchor = anchor
        self.add(anchor, *self.tree.submobjects)

        # every shape: owner node, rest points, rest colours
        self._leaves = []
        for key, node in self.nodes.items():
            for mob in node.mobjects:
                self._leaves.append(mob)
                mob._pp_owner = key
                mob._pp_rest = mob.points.copy()
                # rest opacities, one per colour stop (gradients have several)
                mob._pp_fill = np.array(mob.get_fill_opacities(), dtype=float)
                mob._pp_stroke = np.array(mob.get_stroke_opacities(), dtype=float)
                mob._pp_visible = True
        self._bounds_cache: dict = {}
        self._default_hidden = {k for k, n in self.nodes.items() if n.hidden}
        self._rest_hidden = set()
        for k in self._default_hidden:
            self._rest_hidden.update(self.tree.descendants(k))

        lo, hi = self.tree.get_corner([-1, -1, 0]), self.tree.get_corner([1, 1, 0])
        #: the artwork's rest bounding box: [rig.handles] positions are fractions of it
        self.art_box = (np.array(lo, float), np.array(hi, float))
        self._add_rig_handles()
        self._index_names()
        self._find_roles()
        self._find_handles(show_handles)
        self._find_mouth()
        self._find_views()
        self._find_swaps()
        self._find_limbs()
        self._find_dangles()
        self._build_meshes()
        self._measure()
        self._find_breathing()
        self.strength: dict[str, float] = {**self.config.get("strength", {}), **(strength or {})}
        self.limits: dict[str, float] = {**DEFAULT_LIMITS, **self.config.get("limits", {}),
                                         **(limits or {})}
        for k in list(self.strength):
            if k not in Pose.numeric_fields() and k not in EXTRA_STRENGTH:
                raise ValueError(f"unknown pose channel {k!r} in strength")
        for k in list(self.limits):
            if k not in Pose.numeric_fields():
                raise ValueError(f"unknown pose channel {k!r} in limits")
        bcfg = self.config.get("breathe", {})
        self._breathing = bcfg.get("enabled", True) if breathing is None and bcfg else bool(breathing)
        self.breath_rate = float(bcfg.get("rate", 13.0))      # breaths per minute
        self._setup_body(self.config.get("body", {}))
        self._setup_neck()

        self.pose = Pose()
        self.limb_targets: dict[str, np.ndarray] = {}
        # set by a playing take: dragged limbs (rest coordinates) and triggers
        self._perf_limbs: dict[str, np.ndarray] = {}
        self._perf_swaps: dict[str, str | None] = {}
        #: tracked arms set live (``track_arms``) and by a playing take:
        #: {limb: (wrist, elbow)} relative to the shoulder, in arm lengths, y up
        self.arm_tracking: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._perf_arms: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._tracked_now: dict[str, tuple[np.ndarray, float]] = {}
        self._arm_bend: dict[str, float] = {}
        self.time = 0.0
        self._performance: _Performance | None = None
        #: a performance played by the Perform animation (on top of ``_performance``)
        self._clip: _Performance | None = None
        self._blink_auto = auto_blink
        icfg = dict(self.config.get("idle", {}))
        if idle is None:
            idle = icfg.pop("enabled", True) and icfg if "idle" in self.config else False
            if idle == {}:
                idle = True
        elif isinstance(idle, dict):
            idle = {**{k: v for k, v in icfg.items() if k != "enabled"}, **idle}
        elif idle is True:
            idle = {k: v for k, v in icfg.items() if k != "enabled"} or True
        self._idle = IdleMotion(IdleSettings().update(**(idle if isinstance(idle, dict) else {})))
        self._idle_fade = (0.0, 1.0, 1.0) if idle else (0.0, 0.0, 0.0)   # (start time, from, to)
        self._next_blink = 2.0
        self._blink_start = None
        self._rng = random.Random(0)
        self._last_effective = self.pose
        self.add_updater(Puppet._tick)
        self.render()

    # ------------------------------------------------------------------ setup
    def art_fraction_to_rest(self, xy) -> np.ndarray:
        """``[x, y]`` as fractions of the artwork (from its top-left) -> rest point."""
        lo, hi = self.art_box
        return np.array([lo[0] + float(xy[0]) * (hi[0] - lo[0]), hi[1] - float(xy[1]) * (hi[1] - lo[1]), 0.0])

    def rest_to_art_fraction(self, p) -> list[float]:
        lo, hi = self.art_box
        return [float((p[0] - lo[0]) / (hi[0] - lo[0])), float((hi[1] - p[1]) / (hi[1] - lo[1]))]

    def _add_rig_handles(self):
        """``[rig.handles]``: move handles, or add handles the artwork doesn't have.

        ``"Left Elbow" = [x, y]`` moves a handle; ``"Tail 2" = {at = [x, y],
        layer = "Tail"}`` adds one to a layer. Positions are fractions of the
        artwork's width and height from its top-left corner (the rigging editor
        writes these)."""
        self._handle_at: dict[str, np.ndarray] = {}
        self._rig_moves: dict[str, np.ndarray] = {}
        added = []
        for name, spec in self.config.get("rig", {}).get("handles", {}).items():
            if isinstance(spec, dict):
                if "layer" not in spec:
                    if "at" not in spec:
                        raise ValueError(f"[rig.handles] {name!r}: give at = [x, y]")
                    self._rig_moves[norm(name)] = self.art_fraction_to_rest(spec["at"])
                    continue
                parent = next((k for k in self.tree.descendants(self.tree.root_key)
                               if self.nodes[k].norm == norm(spec["layer"])), None)
                if parent is None:
                    raise ValueError(f"[rig.handles] {name!r}: no layer {spec['layer']!r}")
                key = f"__rig:{norm(name)}"
                self.nodes[key] = Node(key, name, "rig", parent)
                self.nodes[parent].children.append(key)
                self._handle_at[key] = self.art_fraction_to_rest(spec["at"])
                added.append(norm(name))
            else:
                self._rig_moves[norm(name)] = self.art_fraction_to_rest(spec)
        self._rig_added = set(added)

    def _index_names(self):
        self._by_norm: dict[str, list[str]] = {}
        for key in self.tree.descendants(self.tree.root_key):  # document order
            n = self.nodes[key].norm
            if n:
                self._by_norm.setdefault(n, []).append(key)

    def find(self, name: str, within: str | None = None) -> str | None:
        """Key of the first layer called ``name`` (optionally under ``within``)."""
        keys = self._by_norm.get(norm(name), [])
        if within is not None:
            inside = set(self.tree.descendants(within))
            keys = [k for k in keys if k in inside]
        return keys[0] if keys else None

    def layer(self, name: str) -> VGroup:
        """The shapes of a layer, as a :class:`VGroup` (shares the mobjects)."""
        key = self.find(name) or name
        return VGroup(*self.tree.mobjects_of(key))

    def _find_roles(self):
        """Name -> layer for every role.

        Face features can appear once per head view (Frontal, Left Profile...):
        :attr:`role_keys` lists them all so each view animates, and
        :attr:`roles` holds the one visible at rest.
        """
        overrides = {k: v for k, v in self.config.get("layers", {}).items()}
        self.roles: dict[str, str] = {}
        self.role_keys: dict[str, list[str]] = {}
        for role, names in ROLE_NAMES.items():
            if role in overrides:
                ov = overrides[role]
                keys = [self.find(n) for n in ([ov] if isinstance(ov, str) else ov)]
                if None in keys:
                    raise ValueError(f"[layers] {role}: layer {ov!r} not found")
            else:
                keys = [k for n in names for k in self._by_norm.get(norm(n), [])]
                keys = [k for k in dict.fromkeys(keys)]
                if role in ("head", "body"):
                    keys = keys[:1] if not keys else \
                        [next((k for k in keys if k not in self._rest_hidden), keys[0])]
            if keys:
                self.role_keys[role] = keys
                self.roles[role] = next((k for k in keys if k not in self._rest_hidden), keys[0])

    def _keys(self, role) -> list[str]:
        return self.role_keys.get(role, [])

    def _closest(self, key, candidates):
        """The candidate sharing the deepest common ancestor with ``key``."""
        chain = [key, *self.tree.ancestors(key)]
        depth = {k: i for i, k in enumerate(chain)}
        best, best_d = None, None
        for c in candidates:
            d = next((depth[a] for a in [c, *self.tree.ancestors(c)] if a in depth), None)
            if d is not None and (best_d is None or d < best_d):
                best, best_d = c, d
        return best

    def _find_handles(self, show):
        extra = {norm(n) for n in self.config.get("handles", [])} | self._rig_added
        self.handles: dict[str, str] = {}
        self._handle_keys = set()
        for key, node in self.nodes.items():
            n = node.norm
            if (n in extra or is_handle_name(n) or (node.name or "").startswith("*")) and node.tag != "g":
                self._handle_keys.add(key)
                self.handles.setdefault(n, key)
                if n in self._rig_moves:      # moved in the rigging editor
                    self._handle_at[key] = self._rig_moves[n]
                if not show:
                    for mob in node.mobjects:
                        mob._pp_fill[:] = 0
                        mob._pp_stroke[:] = 0
                        mob.set_fill(opacity=0, family=False).set_stroke(opacity=0, family=False)
        missing = sorted(set(self._rig_moves) - set(self.handles))
        if missing:
            raise ValueError(f"[rig.handles]: no handle called {', '.join(missing)}")

    def handle_position(self, name_or_key) -> np.ndarray | None:
        """Rest position (in rest coordinates) of a handle."""
        key = name_or_key if name_or_key in self.nodes else self.handles.get(norm(name_or_key))
        if key is None:
            return None
        if key in self._handle_at:
            return self._handle_at[key].copy()
        mobs = self.tree.mobjects_of(key)
        if not mobs:
            return None
        pts = np.vstack([m._pp_rest for m in mobs])
        return (pts.min(0) + pts.max(0)) / 2

    def _rest_bounds(self, key):
        """Bounding box of a layer's art at rest (ignoring handles and, if
        possible, layers that start hidden)."""
        if key in self._bounds_cache:
            return self._bounds_cache[key]
        mobs = [m for m in self.tree.mobjects_of(key)
                if m._pp_owner not in self._handle_keys and len(m._pp_rest)]
        shown = [m for m in mobs if m._pp_owner not in self._rest_hidden]
        mobs = shown or mobs
        out = None
        if mobs:
            pts = np.vstack([m._pp_rest for m in mobs])
            out = pts.min(0), pts.max(0)
        self._bounds_cache[key] = out
        return out

    def pivot(self, key) -> np.ndarray:
        """Where a layer rotates: its ``Origin`` handle, else a sensible default."""
        for c in self.nodes[key].children:
            if c in self._handle_keys and (self.nodes[c].norm.endswith("origin")
                                           or self.nodes[c].norm.endswith("pivot")):
                return self.handle_position(c)
        b = self._rest_bounds(key)
        if b is None:
            return np.zeros(3)
        lo, hi = b
        if key in (self.roles.get("head"), self.roles.get("body")):
            return np.array([(lo[0] + hi[0]) / 2, lo[1], 0.0])  # bottom centre
        return (lo + hi) / 2

    def _find_mouth(self):
        """Visemes of every mouth (one mouth per head view)."""
        self.mouths: dict[str, dict[str, str]] = {}
        for mouth in self._keys("mouth"):
            visemes: dict[str, str] = {}
            for c in self.nodes[mouth].children:
                v = canonical_viseme(self.nodes[c].name)
                if v and v not in visemes:
                    visemes[v] = c
            for v, layer in self.config.get("visemes", {}).items():
                key = self.find(layer, within=mouth)
                if key:
                    visemes[canonical_viseme(v) or v] = key
            if visemes:
                self.mouths[mouth] = visemes
        main = self.roles.get("mouth")
        self.visemes: dict[str, str] = self.mouths.get(main) or next(iter(self.mouths.values()), {})

    def _find_views(self):
        """Head Turner views: groups named Frontal, Left Profile, Right Quarter..."""
        self.views: dict[str, tuple[float, str]] = {}
        head = self.roles.get("head")
        scope = self.tree.descendants(head) if head else self.nodes
        for k in scope:
            n = self.nodes[k].norm
            if n in VIEW_NAMES and self.nodes[k].tag == "g" and n not in self.views:
                self.views[n] = (VIEW_NAMES[n], k)
        if len(self.views) < 2:
            self.views = {}

    def _find_swaps(self):
        """Swap sets: groups showing one of several alternative layers.

        Found automatically as groups with one visible child and hidden
        alternatives (e.g. a hand with Fist, Point, Open). Mouths and head
        views are handled separately.
        """
        skip = set(self.mouths) | {self.nodes[k].parent for _, k in self.views.values()}
        skip |= {self.nodes[k].parent for r in ("left_blink", "right_blink") for k in self._keys(r)}
        self.swap_sets: dict[str, str] = {}
        for key, node in self.nodes.items():
            if node.tag != "g" or key in skip or not node.name:
                continue
            kids = [c for c in node.children if c not in self._handle_keys]
            hidden = [c for c in kids if self.nodes[c].hidden]
            if len(kids) >= 2 and hidden and len(kids) - len(hidden) <= 1:
                self.swap_sets.setdefault(node.norm, key)
        self.swaps: dict[str, str | None] = {}

    def swap_options(self, swap_set: str) -> list[str]:
        """Names of the alternatives in a swap set."""
        key = self._swap_key(swap_set)
        return [self.nodes[c].name for c in self.nodes[key].children if c not in self._handle_keys]

    def _swap_key(self, name):
        n = norm(name)
        for cand in (n, n + "swapset", n + "swap", n + "set"):
            if cand in self.swap_sets:
                return self.swap_sets[cand]
        hits = [k for nn, k in self.swap_sets.items() if nn.startswith(n)]
        if len(hits) == 1:
            return hits[0]
        raise KeyError(f"no swap set {name!r}; puppet has {sorted(self.nodes[k].name for k in self.swap_sets.values())}")

    def set_swap(self, swap_set: str, choice: str | None = None) -> "Puppet":
        """Show one alternative of a swap set, e.g. ``set_swap("Rhand", "Fist")``.

        ``choice=None`` goes back to the artwork's default.
        """
        key = self._swap_key(swap_set)
        if choice is None:
            self.swaps.pop(key, None)
            return self.render()
        kids = [c for c in self.nodes[key].children if c not in self._handle_keys]
        n = norm(choice)
        pick = next((c for c in kids if self.nodes[c].norm == n), None) \
            or next((c for c in kids if self.nodes[c].norm.startswith(n)), None)
        if pick is None:
            raise KeyError(f"{choice!r} is not in swap set {self.nodes[key].name!r}: "
                           f"{[self.nodes[c].name for c in kids]}")
        self.swaps[key] = pick
        return self.render()

    def _find_limbs(self):
        self.limbs: dict[str, Limb] = {}
        specs = {}
        for side in ("left", "right"):
            for tname, t in LIMB_TEMPLATES.items():
                f = lambda names: tuple(n.format(side=side) for n in names)
                specs[tname.format(side=side)] = {
                    "segments": [f(s) for s in t["segments"]],
                    "joints": [f(j) for j in t["joints"]],
                    "effector": f(t["effector"]),
                    "attach": [f(a) for a in t["attach"]],
                    "bend": t["bend"], "auto": True}
        for name, spec in self.config.get("limbs", {}).items():
            wrap = lambda v: [(x,) if isinstance(x, str) else tuple(x) for x in v]
            specs[name] = {"segments": wrap(spec["segments"]),
                           "joints": wrap(spec.get("joints", [])),
                           "effector": (spec["effector"],) if isinstance(spec.get("effector"), str)
                           else tuple(spec.get("effector", ())),
                           "attach": wrap(spec.get("attach", [])),
                           "bend": spec.get("bend", 1), "auto": False}
        for name, spec in specs.items():
            limb = self._build_limb(name, spec)
            if limb:
                if spec["auto"] and len(limb.rest_joints) == 3:
                    limb.bend = self._rest_bend(limb.rest_joints, limb.bend)
                self.limbs[name] = limb
            elif not spec["auto"]:
                raise ValueError(f"limb {name!r}: could not find its layers/handles")

    def _find_dangles(self):
        """``[dangle.<name>]``: an existing limb, or a new chain (same keys as
        ``[limbs]``), plus physics settings."""
        self.dangles: dict[str, DangleChain] = {}
        self._dangle_time: float | None = None
        H = getattr(self, "head_size", None)
        for name, spec in self.config.get("dangle", {}).items():
            spec = dict(spec)
            settings = {k: spec.pop(k) for k in list(spec) if k in DangleSettings.keys()}
            if name not in self.limbs:
                if "segments" not in spec and "joints" not in spec:
                    raise ValueError(f"[dangle.{name}]: no limb {name!r}; give its segments or joints")
                wrap = lambda v: [(x,) if isinstance(x, str) else tuple(x) for x in v]
                limb = self._build_limb(name, {
                    "segments": wrap(spec.get("segments", [])), "joints": wrap(spec.get("joints", [])),
                    "effector": (spec["effector"],) if isinstance(spec.get("effector"), str)
                    else tuple(spec.get("effector", ())),
                    "attach": wrap(spec.get("attach", [])), "bend": 1.0})
                if limb is None:
                    raise ValueError(f"[dangle.{name}]: could not find its layers/handles")
                self.limbs[name] = limb
            elif set(spec) - {"limb"}:
                raise ValueError(f"[dangle.{name}]: unknown settings {sorted(set(spec) - {'limb'})}")
            self.dangles[name] = DangleChain(self.limbs[name].rest_joints,
                                             DangleSettings().update(**settings), H or 1.0,
                                             phase=len(self.dangles) * 1.7)

    def dangle(self, limb: str, **settings) -> "Puppet":
        """Make a limb dangle, or change its settings: ``dangle("tail", gravity=6, wind=1)``.

        Settings: ``stiffness``, ``damping``, ``gravity``, ``wind``, ``gusts``,
        ``root_stiffness``, ``enabled``. See :mod:`manim_puppet.dangle`."""
        if limb not in self.limbs:
            raise KeyError(f"no limb {limb!r}; puppet has {sorted(self.limbs)}")
        if limb in self.dangles:
            self.dangles[limb].settings.update(**settings)
        else:
            self.dangles[limb] = DangleChain(self.limbs[limb].rest_joints,
                                             DangleSettings().update(**settings), self.head_size,
                                             phase=len(self.dangles) * 1.7)
        return self

    def settle(self) -> "Puppet":
        """Put every dangle back to its drawn shape, at rest."""
        for chain in self.dangles.values():
            chain.pos = None
        self._dangle_time = None
        return self.render()

    def _active_dangles(self) -> bool:
        return any(c.settings.enabled for c in self.dangles.values())

    @staticmethod
    def _rest_bend(J, default):
        """Bend the way the artwork already bends (a slightly bent elbow at rest
        says which way it folds); fall back to ``default`` for straight limbs."""
        a, m = J[2] - J[0], J[1] - J[0]
        cross = a[0] * m[1] - a[1] * m[0]
        if abs(cross) > 0.03 * np.linalg.norm(a) * np.linalg.norm(m):
            return float(np.sign(cross))
        return default

    def _first(self, names, groups_only=False):
        for n in names:
            for key in self._by_norm.get(norm(n), []):
                if key in self._handle_keys and groups_only:
                    continue
                return key
        return None

    def _deform_layers(self) -> set[str]:
        keys = set()
        for n in self.config.get("deform", {}).get("layers", []):
            k = self.find(n)
            if k is None:
                raise ValueError(f"[deform] layer {n!r} not found")
            keys.add(k)
        return keys

    def _mesh_layer_for(self, name, handle_keys, have_segments):
        """Which layer a limb should bend as a mesh, or None for rigid segments."""
        inside = lambda layer: all(k in set(self.tree.descendants(layer)) for k in handle_keys)
        for layer in self._deform_layers():
            if inside(layer):
                return layer
        if have_segments or not self.config.get("deform", {}).get("auto", True):
            return None
        named = self.find(name)  # e.g. a "Left Arm" group drawn as one piece
        if named and self.nodes[named].tag == "g" and inside(named):
            return named
        # lowest group containing every handle (not the document root)
        for anc in self.tree.ancestors(handle_keys[0]):
            if anc != self.tree.root_key and inside(anc):
                return anc
        return None

    def _build_limb(self, name, spec):
        segs = [self._first(s, groups_only=True) for s in spec["segments"]]
        have_segments = bool(segs) and all(s is not None for s in segs)
        n_joints = len(segs) if segs else len(spec["joints"])
        jks = [next((self.handles[norm(n)] for n in spec["joints"][i] if norm(n) in self.handles), None)
               if i < len(spec["joints"]) else None for i in range(n_joints)]
        ek0 = next((self.handles[norm(n)] for n in spec["effector"] if norm(n) in self.handles), None)
        if n_joints and all(jks) and ek0:
            mesh = self._mesh_layer_for(name, jks + [ek0], have_segments)
            if mesh:
                inside = set(self.tree.descendants(mesh))
                attach = [k for k in (self._first(a, groups_only=True) for a in spec["attach"])
                          if k and k not in inside]
                joints = [self.handle_position(k)[:2] for k in jks + [ek0]]
                return Limb(name, [], np.array(joints), attach, float(spec["bend"]), mesh, mesh=mesh)
        if not have_segments:
            return None
        joints = []
        for i, seg in enumerate(segs):
            hk = None
            if i < len(spec["joints"]):
                hk = next((self.handles[norm(n)] for n in spec["joints"][i] if norm(n) in self.handles), None)
            joints.append(self.handle_position(hk) if hk else self.pivot(seg))
        ek = next((self.handles[norm(n)] for n in spec["effector"] if norm(n) in self.handles), None)
        if ek:
            eff = self.handle_position(ek)
        else:  # far end of the last segment
            lo, hi = self._rest_bounds(segs[-1])
            corners = np.array([[x, y, 0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])])
            eff = corners[np.argmax(np.linalg.norm(corners - joints[-1], axis=1))]
        attach = [k for k in (self._first(a, groups_only=True) for a in spec["attach"])
                  if k and k not in segs]
        # common parent of the chain, for following the body
        parent = self.nodes[segs[0]].parent
        return Limb(name, segs, np.array([j[:2] for j in joints] + [eff[:2]]),
                    attach, float(spec["bend"]), parent)

    def _build_meshes(self):
        """Build a deformable mesh for every layer that needs one."""
        cfg = self.config.get("deform", {})
        sticks = cfg.get("sticks", True)
        stick_t = (0.25, 0.5, 0.75) if sticks is True else tuple(sticks or ())
        self.meshes: dict[str, dict] = {}
        layers = {lb.mesh for lb in self.limbs.values() if lb.mesh} | self._deform_layers()
        for layer in layers:
            limbs = [lb for lb in self.limbs.values() if lb.mesh == layer]
            cons = []  # (kind, limb name, index, rest point)
            bones = []
            for lb in limbs:
                J = lb.rest_joints
                cons += [("joint", lb.name, i, p) for i, p in enumerate(J)]
                for i in range(len(J) - 1):
                    bones.append((J[i], J[i + 1]))
                    cons += [("stick", lb.name, i, J[i] + t * (J[i + 1] - J[i])) for t in stick_t]
            used = {tuple(np.round(c[3], 6)) for c in cons}
            for hk in self._handle_keys & set(self.tree.descendants(layer)):
                p = self.handle_position(hk)[:2]
                if tuple(np.round(p, 6)) not in used:
                    cons.append(("rigid", None, None, p))
            ends = [(lb.rest_joints[-1], np.linalg.norm(lb.rest_joints[-1] - lb.rest_joints[-2]))
                    for lb in limbs]
            cons += [("rigid", None, None, p) for p in self._anchors(layer, bones, ends)]
            mobs = [m for m in self.tree.mobjects_of(layer) if len(m._pp_rest)]
            # hidden alternatives (swap sets) ride along but don't shape the mesh
            shown = [m for m in mobs if m._pp_owner not in self._rest_hidden
                     and m._pp_owner not in self._handle_keys]
            mesh = LayerMesh(mobs, np.array([c[3] for c in cons]).reshape(-1, 2),
                             resolution=cfg.get("resolution", 48),
                             iterations=cfg.get("iterations", 10), mask_mobjects=shown)
            for m in mobs:
                m._pp_mesh = layer
            self.meshes[layer] = {"mesh": mesh, "constraints": cons,
                                  "limbs": [lb.name for lb in limbs]}

    def _anchors(self, layer, bones, ends=(), count=16):
        """Points of a mesh layer far from every bone: they hold the rest of it still.

        Hands and feet (anything close to a limb's end) never get anchors:
        they must travel with the limb.
        """
        if not bones:
            return []
        mobs = [m for m in self.tree.mobjects_of(layer)
                if m._pp_owner not in self._handle_keys and len(m._pp_rest)]
        mobs = [m for m in mobs if m._pp_owner not in self._rest_hidden] or mobs
        if not mobs:
            return []
        pts = np.vstack([m._pp_rest[:, :2] for m in mobs])
        def seg_dist(a, b):
            ab = b - a
            t = np.clip(((pts - a) @ ab) / max(ab @ ab, 1e-12), 0, 1)
            return np.linalg.norm(pts - (a + t[:, None] * ab), axis=1)
        d = np.min([seg_dist(a, b) for a, b in bones], axis=0)
        reach = max(np.linalg.norm(b - a) for a, b in bones) * 2
        ok = d > _ANCHOR_FRAC * reach
        for end, bone_len in ends:
            ok &= np.linalg.norm(pts - end, axis=1) > 1.5 * bone_len
        cand = pts[ok]
        if not len(cand):
            return []
        chosen = [cand[np.argmax(np.linalg.norm(cand - cand.mean(0), axis=1))]]
        while len(chosen) < min(count, len(cand)):
            dist = np.min([np.linalg.norm(cand - c, axis=1) for c in chosen], axis=0)
            chosen.append(cand[np.argmax(dist)])
        return chosen

    def _find_breathing(self):
        """The chest layer that breathes, and what rides on top of it."""
        self._breath = None
        cfg = self.config.get("breathe", {})
        names = cfg.get("layers") or cfg.get("layer") or BREATHE_NAMES
        names = [names] if isinstance(names, str) else list(names)
        chest = []
        for n in names:
            k = self._first([n], groups_only=True)
            if k and k not in self._rest_hidden:
                chest = [k]
                break
        if not chest:
            if cfg.get("layer") or cfg.get("layers"):
                raise ValueError(f"[breathe] layer {names} not found")
            return
        b = self._rest_bounds(chest[0])
        if b is None:
            return
        lo, hi = b
        # layers drawn on the chest (lapels, buttons...) breathe with it
        scope = self.roles.get("body") or self.nodes[chest[0]].parent
        skip = set(self.tree.ancestors(chest[0])) | set(self.tree.descendants(chest[0]))
        skip |= {lb.mesh for lb in self.limbs.values()} | {s_ for lb in self.limbs.values() for s_ in lb.segments}
        for c in self.tree.descendants(scope, include_self=False) if scope else []:
            if c in skip or c in self._handle_keys or any(a in chest for a in self.tree.ancestors(c)):
                continue
            if any(a in skip and a not in self.tree.ancestors(chest[0]) for a in self.tree.ancestors(c)):
                continue  # inside an arm, leg...
            cb = self._rest_bounds(c)
            if cb is not None and np.all(cb[0][:2] >= lo[:2] - 1e-6) and np.all(cb[1][:2] <= hi[:2] + 1e-6):
                chest.append(c)
        inside = {k for c in chest for k in self.tree.descendants(c)}
        pivot = np.array([(lo[0] + hi[0]) / 2, lo[1]])
        top = hi[1]
        riders = []  # (layer, point that moves with the chest)
        head = self.roles.get("head")
        if head and head not in inside:
            riders.append((head, np.array([self.pivot(head)[0], top])))
        for lb in self.limbs.values():
            if lb.rest_joints[0][1] <= pivot[1] + 0.5 * (top - pivot[1]):
                continue  # legs
            # a mesh arm moves as one layer; a jointed arm moves all its parts
            # together (the topmost of its segments and attached layers)
            parts = [lb.mesh] if lb.mesh else [*lb.segments, *lb.attach]
            for layer in parts:
                if layer and layer not in inside and not any(
                        a in parts for a in self.tree.ancestors(layer)):
                    riders.append((layer, lb.rest_joints[0][:2]))
        self._breath = {"layers": chest, "pivot": pivot, "riders": riders}

    def _apply_breath(self, amount, add):
        br = self._breath
        sy, sx = 1 + amount, 1 + 0.5 * amount
        S = _S(sx, sy, np.array([*br["pivot"], 0.0]))
        for k in br["layers"]:
            add(k, S)
        for k, p in br["riders"]:
            add(k, _T(_apply(S, p) - p))

    # ------------------------------------------------------------ body follow
    BODY_DEFAULTS = {"follow": 0.0, "follow_tilt": 0.0, "follow_turn": 0.0,
                     "lag": 0.0, "shoulder_lift": 0.0, "neck": 0.08, "neck_stretch": 0.05}

    def _setup_body(self, cfg: dict):
        """Torso that follows the head and shrugs with raised arms (``[body]``).

        The chest layers (the breathing layers) bend from the hips rather
        than moving rigidly: hips stay put, shoulders follow the head by
        ``follow`` (position) and ``follow_tilt`` (angle), lagging by
        ``lag`` seconds. ``shoulder_lift`` (head heights) raises the
        jacket's shoulder and the arm's root as the arm is lifted.
        ``neck_stretch`` (head heights) is the furthest the head gets from
        where the shoulders hold it (see :meth:`_head_offset`); 0 turns the
        limit off.
        """
        unknown = set(cfg) - set(self.BODY_DEFAULTS) - {"layers"}
        if unknown:
            raise ValueError(f"unknown [body] settings {sorted(unknown)}")
        self.body = {k: float(cfg.get(k, v)) for k, v in self.BODY_DEFAULTS.items()}
        self._sway = np.zeros(3)       # dx, dy, angle (radians), rest units
        self._sway_v = np.zeros(3)
        self._sway_target = np.zeros(3)
        self._sway_snap = True
        self._lifts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._body_keys: set[str] = set()
        br = self._breath
        if br is None:
            return
        lo_hi = [self._rest_bounds(k) for k in br["layers"]]
        top = max(b[1][1] for b in lo_hi if b is not None)
        self._body_frame = (br["pivot"].copy(), float(top))
        for k in br["layers"]:
            self._body_keys.update(self.tree.descendants(k))

    def _setup_neck(self):
        """Keep the head on the neck.

        The neck is usually drawn as part of the body, so when the head moves
        (or the body follows it only part of the way) the neck has to bend to
        meet it, as Character Animator's neck does. The body's shapes in a
        band ``neck`` head heights tall, ending at the head's pivot and about
        as wide as a neck, blend from following the body (bottom) to following
        the head (top). Only shapes that tuck up behind the head (above its
        pivot) count as the neck, so collars around it keep their shape."""
        self._neck: list[tuple[VMobject, np.ndarray]] = []
        head = self.roles.get("head")
        span = self.body["neck"]
        if head is None or span <= 0:
            return
        H = self.head_size
        px, py = self.pivot(head)[:2]
        y0, y1 = py - span * H, py
        inner, outer = 0.14 * H, 0.32 * H
        skip = set(self.tree.descendants(head)) | self._handle_keys
        for lb in self.limbs.values():
            for seg in lb.segments:
                skip.update(self.tree.descendants(seg))
            if lb.mesh:
                skip.update(self.tree.descendants(lb.mesh))
        within = set(self.tree.descendants(self.roles["body"])) if "body" in self.roles else None

        def smooth(u):
            u = np.clip(u, 0.0, 1.0)
            return u * u * (3 - 2 * u)
        for mob in self._leaves:
            key = mob._pp_owner
            if key in skip or (within is not None and key not in within) or not len(mob._pp_rest):
                continue
            r = mob._pp_rest[:, :2]
            if r[:, 1].max() < py + 0.02 * H:
                continue   # only a neck tucks up behind the head; collars and shirts stay put
            w = smooth((r[:, 1] - y0) / (y1 - y0)) * (1 - smooth((np.abs(r[:, 0] - px) - inner) / (outer - inner)))
            if w.max() > 1e-3:
                self._neck.append((mob, w))
        self._neck_ids = {id(m) for m, _ in self._neck}

    def set_body(self, **values) -> "Puppet":
        """``set_body(follow=0.4, follow_tilt=0.3, lag=0.12, shoulder_lift=0.06)``."""
        bad = set(values) - set(self.BODY_DEFAULTS)
        if bad:
            raise TypeError(f"unknown body settings {sorted(bad)}")
        self.body.update({k: float(v) for k, v in values.items()})
        self._sway_snap = True
        return self.render()

    def _body_active(self) -> bool:
        return bool(self._body_keys) and any(self.body[k] for k in
                                             ("follow", "follow_tilt", "follow_turn", "shoulder_lift"))

    def _body_weight(self, y):
        """0 at the hips, 1 at the shoulders, smooth in between."""
        (px, py), top = self._body_frame
        u = np.clip((np.asarray(y) - py) / max(top - py, 1e-6), 0.0, 1.0)
        return u * u * (3 - 2 * u)

    def _sway_for(self, pose: Pose) -> np.ndarray:
        H, b = self.head_size, self.body
        return np.array([(b["follow"] * pose.head_x + b["follow_turn"] * 0.08 * pose.head_turn) * H,
                         b["follow"] * pose.head_y * H,
                         np.radians(b["follow_tilt"] * pose.head_tilt)])

    def _head_offset(self, pose: Pose, piv: np.ndarray) -> np.ndarray:
        """How far the head's pivot moves: the pose's ``head_x``/``head_y``,
        carried by the shoulders as they lean, and kept within ``neck_stretch``
        of where the shoulders hold it.

        A leaning chest turns about the hips, so the shoulders (and the base
        of the neck) swing sideways; the head goes with them, as the arms do.
        Otherwise the neck would bend away from the head to cover the
        difference. What remains between head and shoulders (the part of the
        head's move the body does not follow, and the body's lag) is what the
        neck stretches over; past half of ``neck_stretch`` it eases off
        towards the limit."""
        H = self.head_size
        move = np.array([pose.head_x, pose.head_y]) * H
        if not self._body_keys or not np.any(self._sway):
            held = np.zeros(2)          # the shoulders are where they were drawn
        else:
            dx, dy, th = self._sway
            w = float(self._body_weight(piv[1]))
            hips = self._body_frame[0]
            lean = _apply(ik.rotation_about(th * w, hips), piv[:2]) - piv[:2]
            move = move + lean
            held = lean + np.array([dx, dy]) * w
        limit = self.body["neck_stretch"] * H
        if limit <= 0 or not getattr(self, "_neck", None):
            return move
        gap = move - held
        n = float(np.hypot(*gap))
        knee = 0.5 * limit
        if n > knee:
            gap *= (knee + (limit - knee) * np.tanh((n - knee) / (limit - knee))) / n
        return held + gap

    def _sway_points(self, pts: np.ndarray) -> np.ndarray:
        """Bend (N, 2) rest-frame points by the current sway."""
        dx, dy, th = self._sway
        if not (dx or dy or th):
            return pts
        piv = self._body_frame[0]
        w = self._body_weight(pts[:, 1])
        a = th * w
        c, s_ = np.cos(a), np.sin(a)
        rel = pts - piv
        out = np.empty_like(pts)
        out[:, 0] = piv[0] + c * rel[:, 0] - s_ * rel[:, 1] + dx * w
        out[:, 1] = piv[1] + s_ * rel[:, 0] + c * rel[:, 1] + dy * w
        return out

    def _sway_affine(self, p) -> np.ndarray:
        """The rigid motion the sway gives a rider attached at ``p``."""
        dx, dy, th = self._sway
        w = float(self._body_weight(p[1]))
        piv = self._body_frame[0]
        return _T(np.array([dx, dy]) * w) @ ik.rotation_about(th * w, piv)

    def _body_warp(self, pts: np.ndarray) -> np.ndarray:
        out = self._sway_points(pts)
        if self._lifts:
            R2 = (0.3 * self.head_size) ** 2
            w = self._body_weight(pts[:, 1])
            for centre, lift in self._lifts.values():
                g = np.exp(-np.sum((pts - centre) ** 2, axis=1) / R2) * w
                out = out + g[:, None] * lift
        return out

    def _arm_lift(self, limb: Limb, sol: np.ndarray, root: np.ndarray) -> np.ndarray:
        """How far the shoulder rises for this arm pose (rest units)."""
        amt = self.body["shoulder_lift"]
        if not amt or not self._body_keys or limb.rest_joints[0][1] < self._body_frame[0][1]:
            return np.zeros(2)   # legs don't shrug
        def down_angle(v):
            return np.arccos(np.clip(-v[1] / (np.linalg.norm(v) + 1e-9), -1, 1))
        a0 = down_angle(limb.rest_joints[1] - limb.rest_joints[0])
        a = down_angle(sol[1] - sol[0])
        r = float(np.clip((a - a0) / np.radians(120), 0.0, 1.0))
        inward = np.sign(self._body_frame[0][0] - root[0])
        return np.array([0.25 * inward, 1.0]) * amt * self.head_size * r * float(self._body_weight(root[1]))

    def _measure(self):
        head = self.roles.get("head")
        b = self._rest_bounds(head) if head else None
        lo, hi = b if b else (self.tree.get_corner([-1, -1, 0]), self.tree.get_corner([1, 1, 0]))
        self.head_size = float(max(hi[1] - lo[1], 1e-3))
        self.ranges = {"brow": 0.06, "brow_down": 0.5, "brow_angle": 18.0, "brow_link": 0.6, "parallax": 0.06, "nod": 0.04, "gaze": 0.85,
                       "view_threshold": 0.5, "breathe": 0.02}
        self.ranges.update(self.config.get("ranges", {}))
        for chain in self.dangles.values():   # physics is in head heights
            chain.scale = self.head_size

    # ------------------------------------------------------------ placement
    def placement(self) -> np.ndarray:
        """3x3 matrix from rest coordinates to current scene coordinates."""
        p = self._anchor.points
        o = p[0]
        ex = (p[1] - o) / _ANCHOR
        ey = (p[2] - o) / _ANCHOR
        L = np.array([[ex[0], ey[0]], [ex[1], ey[1]]])
        M = np.eye(3)
        M[:2, :2] = L
        M[:2, 2] = o[:2] - L @ self._anchor_rest[:2]
        return M

    def to_rest(self, point) -> np.ndarray:
        return _apply(np.linalg.inv(self.placement()), point)

    def to_scene(self, rest_point) -> np.ndarray:
        p = _apply(self.placement(), rest_point)
        return np.array([p[0], p[1], 0.0])

    # -------------------------------------------------------------- posing
    def set_pose(self, **values) -> "Puppet":
        """Set pose fields directly, e.g. ``puppet.set_pose(head_tilt=10)``."""
        self.pose.update(values)
        self._sway_snap = True
        self.render()
        return self

    def reset_pose(self) -> "Puppet":
        self.pose = Pose()
        self.limb_targets.clear()
        self._sway_snap = True
        return self.render()

    def effective_pose(self) -> Pose:
        """The base pose plus any running performance and auto-blink."""
        pose = self.pose.copy()
        if self._playing():
            self._perf_limbs, self._perf_swaps, self._perf_arms = {}, {}, {}
        for perf in (self._performance, self._clip):   # the clip plays on top
            if not perf:
                continue
            t = self.time - perf.start
            if perf.loop and perf.duration > 0:
                t %= perf.duration
            if perf.motion is not None:
                pose.update(self.strengthen(perf.motion.sample(t, only=Pose.numeric_fields())))
                self._performance_extras(perf.motion, t)
            if perf.lipsync is not None:
                pose.viseme = perf.lipsync.at(t)
        self._apply_idle(pose)
        if self._blink_start is not None:
            k = (self.time - self._blink_start) / 0.15
            b = max(0.0, 1 - abs(2 * k - 1)) if 0 <= k <= 1 else 0.0
            pose.blink_left = max(pose.blink_left, b)
            pose.blink_right = max(pose.blink_right, b)
        if self._breathing and self.breath_rate > 0:
            phase = 2 * np.pi * self.time * self.breath_rate / 60.0
            pose.breathe += (1 - np.cos(phase)) / 2   # smooth in, smooth out
        return self._limit(pose)

    def strengthen(self, values: dict) -> dict:
        """Apply :attr:`strength` to performance values (scaled away from rest)."""
        rest = Pose()
        return {k: getattr(rest, k) + (v - getattr(rest, k)) * self.strength.get(k, 1.0)
                for k, v in values.items()}

    def _performance_extras(self, motion: MotionTrack, t: float):
        """Dragged limbs (``limb.<name>.x/y/on``) and triggers (``swap.<set>``) of a take."""
        names = [k for k in motion.channels if k.startswith(("limb.", "swap.", "arm."))]
        if not names:
            return
        v = motion.sample(t, only=names)
        self._perf_arms.update(self.arms_from_channels(v))
        limbs, swaps = {}, {}
        for name in self.limbs:
            on = v.get(f"limb.{name}.on")
            if on is not None and on >= 0.5 and f"limb.{name}.x" in v:
                limbs[name] = np.array([v[f"limb.{name}.x"], v[f"limb.{name}.y"]])
        for n, key in self.swap_sets.items():
            if f"swap.{n}" in v:
                opts = [c for c in self.nodes[key].children if c not in self._handle_keys]
                i = int(round(v[f"swap.{n}"]))
                swaps[key] = opts[i] if 0 <= i < len(opts) else None
        self._perf_limbs.update(limbs)
        self._perf_swaps.update(swaps)

    def _playing(self) -> bool:
        return self._performance is not None or self._clip is not None

    # ---------------------------------------------------------- tracked arms
    def arm_sides(self) -> dict[str, str]:
        """Which arm limb shows on which side of the screen: ``{"screen_left": "right_arm", ...}``."""
        arms = [n for n in ("left_arm", "right_arm") if n in self.limbs]
        arms.sort(key=lambda n: self.limbs[n].rest_joints[0][0])
        if len(arms) == 1:  # a lone arm: by which side of the body it is on
            mid = self._rest_bounds(self.tree.root_key)
            side = "screen_left" if self.limbs[arms[0]].rest_joints[0][0] < (mid[0][0] + mid[1][0]) / 2 \
                else "screen_right"
            return {side: arms[0]}
        return dict(zip(_ARM_SIDES, arms))

    def arms_from_channels(self, values: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """``arm.<side>.*`` channel values -> ``{limb: (wrist, elbow)}`` for visible arms."""
        out = {}
        for side, limb in self.arm_sides().items():
            k = f"arm.{side}."
            if values.get(k + "on", 0.0) >= 0.5 and k + "x" in values:
                out[limb] = (np.array([values[k + "x"], values[k + "y"]], float),
                             np.array([values.get(k + "ex", 0.0), values.get(k + "ey", 0.0)], float))
        return out

    def track_arms(self, values: dict | None) -> "Puppet":
        """Pose the arms from live ``arm.*`` values (as :class:`~manim_puppet.mocap.ArmSolver`
        gives them). ``None`` lets them go."""
        self.arm_tracking = self.arms_from_channels(values) if values else {}
        return self

    def _arm_length(self, limb) -> float:
        return float(np.linalg.norm(np.diff(limb.rest_joints, axis=0), axis=1).sum())

    def _tracked_arm(self, name: str, wrist, elbow) -> tuple[np.ndarray, float]:
        """Strength-scaled wrist offset (rest units, from the shoulder) and elbow bend."""
        lb = self.limbs[name]
        L = self._arm_length(lb)
        rest_w = (lb.rest_joints[-1] - lb.rest_joints[0]) / L
        s = float(self.strength.get("arms", 1.0))
        w = rest_w + s * (np.asarray(wrist) - rest_w)
        n = float(np.linalg.norm(w))
        if n > 0.999:
            w = w * 0.999 / n
        bend = self._arm_bend.get(name, lb.bend)
        if len(lb.rest_joints) == 3:
            cross = float(w[0] * elbow[1] - w[1] * elbow[0])
            if abs(cross) > 0.04:              # a clearly bent elbow sets the side (hysteresis)
                bend = float(np.sign(cross))
        self._arm_bend[name] = bend
        return w * L, bend

    def all_limb_targets(self) -> dict[str, np.ndarray]:
        """Pinned limbs, limbs dragged in a playing take and tracked arms (scene points).

        Pins and drags win over tracking."""
        tracked = dict(self.arm_tracking)
        if self._playing():
            tracked.update(self._perf_arms)
        self._tracked_now = {}
        out = {}
        for name, (wrist, elbow) in tracked.items():
            if name in self.limbs:
                off, bend = self._tracked_arm(name, wrist, elbow)
                self._tracked_now[name] = (off, bend)
                out[name] = self.to_scene(np.array([*(self.limbs[name].rest_joints[0] + off), 0.0]))
        out.update(self.limb_targets)
        if self._playing():
            for name, p in self._perf_limbs.items():
                out[name] = self.to_scene(p)
        for name in set(self.limb_targets) | (set(self._perf_limbs) if self._playing() else set()):
            self._tracked_now.pop(name, None)
        return out

    def _limit(self, pose: Pose) -> Pose:
        """Clamp each channel to ``limits`` (largest distance from rest)."""
        rest = Pose()
        for k, lim in self.limits.items():
            if lim is None:
                continue
            r0 = getattr(rest, k)
            setattr(pose, k, float(np.clip(getattr(pose, k), r0 - lim, r0 + lim)))
        return pose

    def set_strength(self, **strength) -> "Puppet":
        """How strongly recorded performances move each channel, e.g.
        ``set_strength(head_turn=0.5, head_x=0.3)`` (1 = as recorded)."""
        for k in strength:
            if k not in Pose.numeric_fields() and k not in EXTRA_STRENGTH:
                raise ValueError(f"unknown pose channel {k!r}")
        self.strength.update(strength)
        return self.render()

    def set_limits(self, **limits) -> "Puppet":
        """Largest movement away from rest for each channel, e.g.
        ``set_limits(head_x=0.05, head_y=0.03, head_turn=0.4)``.
        Applies to everything (poses, takes, animations); ``None`` removes a limit."""
        for k in limits:
            if k not in Pose.numeric_fields():
                raise ValueError(f"unknown pose channel {k!r}")
        self.limits.update(limits)
        return self.render()

    def breathing(self, on: bool = True, rate: float | None = None,
                  depth: float | None = None) -> "Puppet":
        """Character Animator's *Breathe* behaviour: the chest slowly swells.

        ``rate`` is breaths per minute (default 13), ``depth`` the extra
        scale at full breath (default 0.02, i.e. 102%).
        """
        self._breathing = on
        if rate is not None:
            self.breath_rate = float(rate)
        if depth is not None:
            self.ranges["breathe"] = float(depth)
        return self

    def _choose_viseme(self, pose: Pose, visemes: dict | None = None) -> str | None:
        visemes = self.visemes if visemes is None else visemes
        v = pose.viseme
        if v is None:
            if pose.mouth_open > 0.55:
                v = "Aa"
            elif pose.mouth_open > 0.25:
                v = "Uh"
            elif pose.smile > 0.5:
                v = "Smile"
            else:
                v = "Neutral"
        v = canonical_viseme(v) or v
        seen = []
        queue = [v]
        while queue:
            c = queue.pop(0)
            if c in visemes:
                return c
            seen.append(c)
            queue += [f for f in VISEME_FALLBACKS.get(c, []) if f not in seen]
        return next(iter(visemes), None)

    def _locals(self, pose: Pose):
        local: dict[str, np.ndarray] = {}
        hidden: set[str] = set()
        H = self.head_size
        r = self.ranges
        R = self.roles

        def add(key, M):
            local[key] = M @ local.get(key, I3)

        body_M = None
        if "body" in R:
            piv = self.pivot(R["body"])
            body_M = _T(np.array([pose.body_x, pose.body_y]) * H) @ ik.rotation_about(np.radians(pose.body_tilt), piv)
            add(R["body"], body_M)
        if "head" in R:
            piv = self.pivot(R["head"])
            add(R["head"], _T(self._head_offset(pose, piv))
                @ ik.rotation_about(np.radians(pose.head_tilt), piv)
                @ _S(pose.head_scale, pose.head_scale, piv))
        if self._breath and pose.breathe:
            self._apply_breath(pose.breathe * r["breathe"], add)
        if self._body_keys and np.any(self._sway):
            head = R.get("head")
            for k, pt in self._breath["riders"]:
                if k != head:   # arms ride the shoulders; the head has its own pose
                    add(k, self._sway_affine(pt))
        if body_M is not None and not np.allclose(body_M, I3):
            # the body carries the head (and anything riding it) drawn outside the body layer
            inside = set(self.tree.descendants(R["body"]))
            riders = [R.get("head")] + ([k for k, _ in self._breath["riders"]] if self._breath else [])
            for k in dict.fromkeys(riders):
                if k is not None and k not in inside and not any(a in inside for a in self.tree.ancestors(k)):
                    add(k, body_M)
        for role, amount in PARALLAX.items():
            for k in self._keys(role):
                add(k, _T(np.array([pose.head_turn * amount * r["parallax"],
                                    pose.head_nod * amount * r["nod"]]) * H))
        shown: set[str] = set()
        for side in ("left", "right"):
            raise_ = getattr(pose, f"brow_{side}")
            # inner end up (+) or down (-); a frown also pulls the inner end down
            tilt = getattr(pose, f"brow_angle_{side}") + r["brow_link"] * min(raise_, 0.0)
            # the inner end of the puppet's right brow (screen-left) points to +x
            deg = (1.0 if side == "right" else -1.0) * tilt * r["brow_angle"]
            for brow in self._keys(f"{side}_eyebrow"):
                if deg:
                    b = self._rest_bounds(brow)
                    if b is not None:
                        add(brow, ik.rotation_about(np.radians(deg), (b[0][:2] + b[1][:2]) / 2))
                lift = raise_ * (r["brow_down"] if raise_ < 0 else 1.0)  # glasses sit just below
                add(brow, _T(np.array([0, lift * r["brow"] * H])))
            gaze = np.array([pose.gaze_x, pose.gaze_y]) * r["gaze"]
            balls = self._keys(f"{side}_eyeball")
            pupils = self._keys(f"{side}_pupil")
            for pupil in pupils:
                ball = self._closest(pupil, balls)
                pb = self._rest_bounds(pupil)
                bb = self._rest_bounds(ball) if ball else None
                if pb is None:
                    continue
                if bb is None:
                    rx = ry = 0.04 * H
                else:
                    rx = max(0.0, (bb[1][0] - bb[0][0]) - (pb[1][0] - pb[0][0])) / 2
                    ry = max(0.0, (bb[1][1] - bb[0][1]) - (pb[1][1] - pb[0][1])) / 2
                add(pupil, _T(gaze * [rx, ry]))
            if not pupils:  # the eyeball is the dark of the eye: nudge it
                for ball in balls:
                    bb = self._rest_bounds(ball)
                    if bb is not None:
                        add(ball, _T(gaze * (bb[1][:2] - bb[0][:2]) * 0.22))
            blink = getattr(pose, f"blink_{side}")
            eyes = self._keys(f"{side}_eye")
            blink_layers = self._keys(f"{side}_blink")
            for bl in blink_layers:
                if blink >= 0.5:
                    parent = self._closest(bl, eyes) or self.nodes[bl].parent
                    if parent == bl:
                        parent = self.nodes[bl].parent
                    shown.add(bl)
                    for c in self.nodes[parent].children:
                        if c != bl and c not in self._handle_keys:
                            hidden.add(c)
                    inside = set(self.tree.descendants(parent))
                    hidden.update(k for k in pupils + balls if k in inside)
                else:
                    hidden.add(bl)
            if blink > 0 and not blink_layers:
                for target in (eyes or balls):
                    c = self.pivot(target)
                    add(target, _S(1.0, max(1.0 - blink, 0.06), c))
        for mouth, visemes in self.mouths.items():
            show = self._choose_viseme(pose, visemes)
            for v, k in visemes.items():
                (shown if v == show else hidden).add(k)
        if self.views:
            turn = pose.head_turn * 0.5 / max(self.ranges["view_threshold"], 1e-6)
            chosen = min(self.views.values(), key=lambda vk: (abs(vk[0] - turn), abs(vk[0])))[1]
            for _, k in self.views.values():
                (shown if k == chosen else hidden).add(k)
        swaps = dict(self.swaps)
        if self._playing():
            swaps.update({k: v for k, v in self._perf_swaps.items()})
        for group, pick in swaps.items():
            if pick is None:
                continue
            for c in self.nodes[group].children:
                if c not in self._handle_keys:
                    (shown if c == pick else hidden).add(c)
        hidden |= self._default_hidden - shown
        return local, hidden

    def _worlds(self, local, overrides):
        world = {}
        for key in self.tree.descendants(self.tree.root_key):
            if key in overrides:
                world[key] = overrides[key]
            else:
                p = self.nodes[key].parent
                base = world[p] if p is not None else I3
                world[key] = base @ local[key] if key in local else base
        return world

    def _solve_limbs(self, world, local):
        overrides = {}
        self._solutions = {}
        self._lifts = {}
        P_inv = np.linalg.inv(self.placement())
        targets = self.all_limb_targets()
        for name, target in targets.items():
            limb = self.limbs[name]
            base = world[limb.parent] if limb.parent else I3
            root = _apply(base, limb.rest_joints[0])
            tgt = _apply(P_inv, target)
            bend = limb.bend
            if name in self._tracked_now:  # tracked arm: reach from where the shoulder is now
                off, bend = self._tracked_now[name]
                tgt = root + off
            sol = ik.solve_chain(limb.rest_joints, tgt, root=root, bend=bend,
                                 previous=limb.last_solution)
            lift = self._arm_lift(limb, sol, root)
            if np.any(lift):
                self._lifts[name] = (root.copy(), lift)
                if name in self._tracked_now:
                    tgt = root + lift + off
                sol = ik.solve_chain(limb.rest_joints, tgt, root=root + lift, bend=bend,
                                     previous=sol)
            limb.last_solution = sol
            if name in self.dangles:            # held by IK: physics carries on from here
                self.dangles[name].follow(sol)
            self._use_solution(limb, sol, local, overrides)
        # dangles that nothing holds swing on their own, from the layer they hang on
        dt = 0.0 if self._dangle_time is None else self.time - self._dangle_time
        self._dangle_time = self.time
        for name, chain in self.dangles.items():
            if name in targets or not chain.settings.enabled:
                continue
            limb = self.limbs[name]
            frame = world[limb.parent] if limb.parent else I3
            sol = chain.pos.copy() if dt <= 0 and chain.pos is not None else chain.step(dt, frame, self.time)
            limb.last_solution = None
            self._use_solution(limb, np.array(sol), local, overrides)
        return overrides

    def _use_solution(self, limb, sol, local, overrides):
        mats = ik.segment_transforms(limb.rest_joints, sol)
        self._solutions[limb.name] = (sol, mats)
        for seg, M in zip(limb.segments, mats):
            overrides[seg] = M @ local.get(seg, I3)
        for a in limb.attach:
            overrides[a] = mats[-1] @ local.get(a, I3)

    def render(self) -> "Puppet":
        """Recompute every shape from the rest artwork and the current pose."""
        pose = self.effective_pose()
        self._last_effective = pose
        if self._body_keys:
            self._sway_target = self._sway_for(pose)
            if self._sway_snap or self.body["lag"] <= 0:
                self._sway, self._sway_v, self._sway_snap = self._sway_target.copy(), np.zeros(3), False
        local, hidden = self._locals(pose)
        world = self._worlds(local, {})
        self._solutions = {}
        self._lifts = {}
        if self.all_limb_targets() or self._active_dangles():
            world = self._worlds(local, self._solve_limbs(world, local))
        self._last_world = world
        deformed = self._deform_meshes(world)
        hidden_all = self._hidden_shapes(hidden)
        P = self.placement()
        warp = self._body_keys if (np.any(self._sway) or self._lifts) else ()
        head = self.roles.get("head")
        neck = {id(m): w for m, w in self._neck} if head is not None else {}
        for mob in self._leaves:
            key = mob._pp_owner
            if id(mob) in deformed:
                M, rest = P, deformed[id(mob)]
            elif key in warp and len(mob._pp_rest):
                W = world[key]
                bent = mob._pp_rest.copy()
                bent[:, :2] = self._body_warp(mob._pp_rest[:, :2] @ W[:2, :2].T + W[:2, 2])
                M, rest = P, bent
            else:
                M, rest = P @ world[key], mob._pp_rest
            if id(mob) in neck:            # bend the neck to meet the head
                if M is P:
                    base = rest[:, :2]
                else:
                    W = world[key]
                    base = rest[:, :2] @ W[:2, :2].T + W[:2, 2]
                Wh = world[head]
                on_head = mob._pp_rest[:, :2] @ Wh[:2, :2].T + Wh[:2, 2]
                w = neck[id(mob)][:, None]
                rest = rest.copy()
                rest[:, :2] = base + w * (on_head - base)
                M = P
            if len(rest):
                # a shape its layer carries rigidly keeps its points while the layer
                # stays put: assigning them anyway makes renderers that watch for
                # changed points (Manim after 0.22) rebuild every path every frame
                drawn = (id(rest), M.tobytes()) if rest is mob._pp_rest else None
                last = getattr(mob, "_pp_drawn", None)
                if drawn is None or last is None or last[0] != drawn or last[1] is not mob.points:
                    pts = rest.copy()
                    pts[:, :2] = rest[:, :2] @ M[:2, :2].T + M[:2, 2]
                    mob.points = pts
                    mob._pp_drawn = (drawn, mob.points) if drawn is not None else None
            visible = key not in hidden_all
            if visible != mob._pp_visible:
                mob._pp_visible = visible
                # hide by making transparent, so the family never changes shape;
                # skip a shape whose stops were changed since loading
                for rest, now, setter in ((mob._pp_fill, mob.get_fill_opacities(), mob.set_fill),
                                          (mob._pp_stroke, mob.get_stroke_opacities(), mob.set_stroke)):
                    if len(now) == len(rest):
                        setter(opacity=list(rest) if visible else 0, family=False)
        return self

    def _hidden_shapes(self, hidden) -> set:
        """Every layer under the hidden layers (the tree is fixed once built)."""
        memo = self.__dict__.setdefault("_hidden_memo", {})
        key = frozenset(hidden)
        out = memo.get(key)
        if out is None:
            out = set()
            for h in hidden:
                out.update(self.tree.descendants(h))
            if len(memo) > 256:
                memo.clear()
            memo[key] = out
        return out

    def shown_shapes(self) -> list:
        """The shapes that can be seen now, in drawing order: not hidden by a
        viseme, view, blink or swap, and not a handle. Drawing only these looks
        the same as drawing the whole puppet, and costs less."""
        out = []
        for m in self.family_members_with_points():
            if not getattr(m, "_pp_visible", True):
                continue
            shows = m.__dict__.get("_pp_shows")
            if shows is None:
                fill, stroke = getattr(m, "_pp_fill", None), getattr(m, "_pp_stroke", None)
                shows = fill is None or bool(fill.max(initial=0) > 0) or (
                    bool(stroke.max(initial=0) > 0) and m.get_stroke_width() > 0)
                m._pp_shows = shows
            if shows:
                out.append(m)
        return out

    def _deform_meshes(self, world) -> dict[int, np.ndarray]:
        """Bend mesh layers whose limbs are being posed; others stay rigid."""
        out = {}
        for layer, info in self.meshes.items():
            mesh = info["mesh"]
            if not any(n in self._solutions for n in info["limbs"]):
                mesh.reset()  # nothing bends: the layer moves rigidly with world[layer]
                continue
            W = world[layer]
            targets = []
            for kind, lname, i, p in info["constraints"]:
                if lname in self._solutions:
                    sol, mats = self._solutions[lname]
                    targets.append(sol[i] if kind == "joint" else _apply(mats[i], p))
                else:
                    targets.append(_apply(W, p))
            for mob, pts in zip(mesh.mobjects, mesh.deform(np.array(targets), W)):
                out[id(mob)] = pts
        return out

    # ------------------------------------------------------------------ IK
    def _rest_end_rest_frame(self, lb, world):
        base = lb.segments[-1] if lb.segments else lb.parent
        return _apply(world[base] if base else I3, lb.rest_joints[-1])

    def limb_end(self, limb: str) -> np.ndarray:
        """Current scene position of a limb's effector (wrist, ankle...)."""
        lb = self.limbs[limb]
        local, _ = self._locals(self._last_effective)
        world = self._worlds(local, {})
        if limb in self.all_limb_targets():
            self._solve_limbs(world, local)
            return self.to_scene(self._solutions[limb][0][-1])
        if limb in self.dangles and limb in getattr(self, "_solutions", {}):
            return self.to_scene(self._solutions[limb][0][-1])   # swinging
        return self.to_scene(self._rest_end_rest_frame(lb, world))

    def limb_ends_fast(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """``{limb: (current end, rest end)}`` in scene coordinates, from the last render."""
        world = getattr(self, "_last_world", None)
        if world is None:
            self.render()
            world = self._last_world
        out = {}
        for name, lb in self.limbs.items():
            rest = self.to_scene(self._rest_end_rest_frame(lb, world))
            sol = self._solutions.get(name)
            out[name] = (self.to_scene(sol[0][-1]) if sol else rest, rest)
        return out

    def limb_rest_end(self, limb: str) -> np.ndarray:
        """Scene position the effector has when the limb hangs at rest."""
        local, _ = self._locals(self._last_effective)
        return self.to_scene(self._rest_end_rest_frame(self.limbs[limb], self._worlds(local, {})))

    def pin(self, limb: str, target) -> "Puppet":
        """Hold a limb's end at a scene point (like a Character Animator *Fixed* handle)."""
        if limb not in self.limbs:
            raise KeyError(f"no limb {limb!r}; puppet has {sorted(self.limbs)}")
        self.limb_targets[limb] = np.array(target, float)[:3] if len(target) >= 3 \
            else np.array([*target, 0.0])
        return self.render()

    def release(self, limb: str | None = None) -> "Puppet":
        """Let a limb (or all limbs) go back to the rest pose."""
        if limb is None:
            self.limb_targets.clear()
        else:
            self.limb_targets.pop(limb, None)
            self.limbs[limb].last_solution = None
        return self.render()

    # ---------------------------------------------------------- performance
    def perform(self, lipsync: VisemeTrack | None = None, motion=None,
                *, loop: bool = False, layer: bool = False) -> float:
        """Start playing tracks from the puppet's current time.

        The puppet advances its own clock every frame, so after
        ``puppet.perform(...)`` you can ``self.wait()`` or ``self.play(...)``
        other animations and the performance keeps running. Returns the
        performance duration in seconds.

        ``motion`` can be a list of takes recorded separately, such as a face
        take and an arms take: they play together (see
        :meth:`MotionTrack.layered`). A new ``perform`` replaces a running
        one, unless ``layer=True``: then the new tracks start now, on top of
        the running performance, and it is an error for both to drive the
        same channel (or both to have lip sync).
        """
        if isinstance(motion, (list, tuple)):  # takes recorded separately: play them together
            motion = MotionTrack.layered(*motion)
        old = self._performance
        if layer and old is not None:
            if old.loop or loop:
                raise ValueError("layer=True does not work with looping performances")
            now = self.time - old.start
            if lipsync is not None and old.lipsync is not None:
                raise ValueError("both performances have lip sync")
            lipsync = lipsync.shifted(now) if lipsync is not None else old.lipsync
            if motion is not None:
                motion = MotionTrack.layered(old.motion, motion, starts=[0, now]) \
                    if old.motion is not None else MotionTrack.layered(motion, starts=[now])
            else:
                motion = old.motion
            dur = max(old.duration, lipsync.duration if lipsync else 0, motion.duration if motion else 0)
            self._performance = _Performance(lipsync, motion, old.start, dur, False)
            return dur - now
        dur = max(lipsync.duration if lipsync else 0, motion.duration if motion else 0)
        self._performance = _Performance(lipsync, motion, self.time, dur, loop)
        self._perf_limbs, self._perf_swaps, self._perf_arms = {}, {}, {}
        return dur

    # ---------------------------------------------------------- bundle files
    @property
    def takes(self) -> dict[str, Path]:
        """Recorded takes in the bundle: ``{name: path to <name>.motion.json}``."""
        folder = self.bundle / _bundle.TAKES if self.bundle else None
        if not folder or not folder.is_dir():
            return {}
        return {f.name[:-len(".motion.json")]: f for f in sorted(folder.glob("*.motion.json"))}

    def take(self, name: str) -> MotionTrack:
        """Load a recorded take from the bundle's ``takes/`` folder by name."""
        takes = self.takes
        if name not in takes:
            raise KeyError(f"no take {name!r}; the bundle has {sorted(takes) or 'none'}")
        return MotionTrack.load(takes[name])

    def audio(self, name: str) -> Path:
        """Path of a sound file in the bundle's ``audio/`` folder (extension optional)."""
        folder = self.bundle / _bundle.AUDIO if self.bundle else None
        if folder and folder.is_dir():
            if (folder / name).is_file():
                return folder / name
            hits = [f for f in sorted(folder.iterdir()) if f.stem == name and not f.name.endswith(".json")]
            if hits:
                return hits[0]
        raise KeyError(f"no audio {name!r} in the bundle")

    def stop(self) -> "Puppet":
        self._performance = None
        self._clip = None
        self._perf_limbs, self._perf_swaps, self._perf_arms = {}, {}, {}
        return self.render()

    IDLE_FADE = 0.6   # seconds to ease idle motion in or out

    def idle(self, on: bool = True, **settings) -> "Puppet":
        """Switch idle motion on or off, and change its settings.

        ``puppet.idle()`` turns it on; ``puppet.idle(False)`` eases it out;
        ``puppet.idle(amount=0.5, speed=1.5)`` changes it (and turns it on).
        Settings: ``amount`` (overall size, 1 = a person sitting still),
        ``speed``, ``tremor`` (a quicker wobble, as a share of the drift; off by default),
        ``gaze`` (how far the eyes hop), ``fixation`` (seconds between hops)
        and ``seed`` (a different, repeatable performance). Switching eases
        in or out over :attr:`IDLE_FADE` seconds. Channels a playing take
        drives are left alone, since real capture already moves.
        """
        self._idle.settings.update(**settings)
        now = self._idle_weight()
        target = 1.0 if on else 0.0
        if target != self._idle_fade[2]:
            self._idle_fade = (self.time, now, target)
        return self

    @property
    def idle_settings(self) -> dict:
        """The idle motion settings, and whether it is on."""
        return {**self._idle.settings.to_dict(), "on": self._idle_fade[2] > 0}

    def _idle_weight(self) -> float:
        t0, a, b = self._idle_fade
        k = float(np.clip((self.time - t0) / self.IDLE_FADE, 0.0, 1.0))
        return a + (b - a) * k * k * (3 - 2 * k)

    def _apply_idle(self, pose: Pose) -> None:
        w = self._idle_weight()
        if w <= 0:
            return
        driven = set()
        for perf in (self._performance, self._clip):
            if perf is not None and perf.motion is not None:
                driven.update(perf.motion.channels)
        for k, v in self._idle.offsets(self.time).items():
            if k not in driven:
                setattr(pose, k, getattr(pose, k) + w * v)

    def auto_blink(self, on: bool = True) -> "Puppet":
        self._blink_auto = on
        return self

    def _tick(self, dt: float):
        self.time += dt
        lag = self.body["lag"] if self._body_keys else 0.0
        if lag > 0 and dt > 0:
            # slightly springy follow: the torso trails the head, then settles
            self._sway_target = self._sway_for(self.effective_pose())
            w, zeta = 2.0 / lag, 0.75
            n = max(1, int(np.ceil(dt * w * 4)))
            h = dt / n
            for _ in range(n):
                acc = w * w * (self._sway_target - self._sway) - 2 * zeta * w * self._sway_v
                self._sway_v = self._sway_v + acc * h
                self._sway = self._sway + self._sway_v * h
        perf = self._performance
        if perf and not perf.loop and self.time - perf.start > perf.duration:
            self._performance = None
        if self._blink_auto:
            if self._blink_start is not None and self.time - self._blink_start > 0.15:
                self._blink_start = None
            if self._blink_start is None and self.time >= self._next_blink:
                self._blink_start = self.time
                self._next_blink = self.time + self._rng.uniform(2.0, 5.5)
        self.render()

    # --------------------------------------------------------------- debug
    def describe(self) -> str:
        """Human-readable summary of what was recognised in the artwork."""
        lines = [f"Puppet: {self.source}", f"  head size: {self.head_size:.3f}", "  roles:"]
        for role, key in self.roles.items():
            n = len(self._keys(role))
            lines.append(f"    {role:14s} -> {self.nodes[key].name}" + (f" (x{n})" if n > 1 else ""))
        missing = [r for r in ROLE_NAMES if r not in self.roles]
        if missing:
            lines.append(f"  roles not found: {', '.join(missing)}")
        lines.append(f"  visemes: {', '.join(self.visemes) or '(none)'}"
                     + (f" ({len(self.mouths)} mouths)" if len(self.mouths) > 1 else ""))
        if self.views:
            lines.append("  head views: " + ", ".join(
                f"{self.nodes[k].name} (turn {v:+g})" for v, k in sorted(self.views.values())))
        for k in self.swap_sets.values():
            opts = [self.nodes[c].name for c in self.nodes[k].children if c not in self._handle_keys]
            lines.append(f"  swap set {self.nodes[k].name}: {', '.join(opts)}")
        for name, lb in self.limbs.items():
            segs = (" > ".join(self.nodes[s].name for s in lb.segments) if lb.segments
                    else f"mesh '{self.nodes[lb.mesh].name}' bent at {len(lb.rest_joints)} handles")
            att = ", ".join(self.nodes[a].name for a in lb.attach)
            lines.append(f"  limb {name}: {segs}" + (f" (+ {att})" if att else ""))
        for name, chain in self.dangles.items():
            st = chain.settings
            lines.append(f"  dangle {name}: gravity {st.gravity:g}, stiffness {st.stiffness:g}, "
                         f"damping {st.damping:g}, wind {st.wind:g}" + ("" if st.enabled else " (off)"))
        for layer, info in self.meshes.items():
            m = info["mesh"].mesh
            lines.append(f"  mesh {self.nodes[layer].name}: {len(m.vertices)} vertices, "
                         f"{len(m.triangles)} triangles, {len(info['constraints'])} constraints")
        if self._breath:
            riders = ", ".join(self.nodes[k].name or k for k, _ in self._breath["riders"])
            lines.append(f"  breathing: {', '.join(self.nodes[k].name for k in self._breath['layers'])}"
                         f" ({'on' if self._breathing else 'off'}, {self.breath_rate:g}/min,"
                         f" +{self.ranges['breathe']:.0%}; carries {riders or 'nothing'})")
        if self._body_active():
            b = self.body
            lines.append(f"  body follow: {b['follow']:g} position, {b['follow_tilt']:g} tilt,"
                         f" {b['follow_turn']:g} turn, lag {b['lag']:g}s,"
                         f" shoulder lift {b['shoulder_lift']:g}")
        if self._neck:
            lines.append(f"  neck: {', '.join(sorted({self.nodes[m._pp_owner].name or self.nodes[self.nodes[m._pp_owner].parent].name or '?' for m, _ in self._neck}))}"
                         f" bends to meet the head ({self.body['neck']:g} head heights)")
        if self.idle_settings["on"]:
            st = self._idle.settings
            lines.append(f"  idle motion: amount {st.amount:g}, speed {st.speed:g}, tremor {st.tremor:g},"
                         f" gaze {st.gaze:g}, fixation {st.fixation:g}s, seed {st.seed}")
        if self.strength:
            lines.append("  take strength: " + ", ".join(f"{k} x{v:g}" for k, v in self.strength.items()))
        lims = {k: v for k, v in self.limits.items() if v is not None}
        if lims:
            lines.append("  limits: " + ", ".join(f"{k} ±{v:g}" for k, v in lims.items()))
        lines.append(f"  handles: {', '.join(sorted(self.nodes[k].name or k for k in self._handle_keys))}")
        return "\n".join(lines)
