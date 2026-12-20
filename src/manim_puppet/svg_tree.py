"""Load an SVG into Manim while keeping its layer tree.

Manim's :class:`~manim.SVGMobject` flattens the file into a list of shapes.
:class:`LayeredSVG` keeps that list (so z-order is unchanged) and records,
for every group and shape, its name and its parent, so the puppet can move
whole layers.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import svgelements as se
from manim import SVGMobject, VMobject, logger

from .naming import decode_name, norm
from .svg_gradients import (apply_svg_gradient, base_fill_opacity, finish_gradients,
                            gradient_id, gradients_from_tree, install_camera_gradients)

INKSCAPE_LABEL = "{http://www.inkscape.org/namespaces/inkscape}label"
SKIP_TAGS = {"defs", "style", "metadata", "title", "desc", "clipPath", "mask",
             "linearGradient", "radialGradient", "pattern", "symbol", "filter"}
SHAPES = (se.Path, se.SimpleLine, se.Rect, se.Circle, se.Ellipse, se.Polygon,
          se.Polyline, se.Text)


@dataclass
class Node:
    """One SVG element (group or shape)."""

    key: str
    name: str | None
    tag: str
    parent: str | None
    children: list[str] = field(default_factory=list)
    #: shapes generated directly from this element (one at most for shapes)
    mobjects: list[VMobject] = field(default_factory=list)
    #: hidden until shown (``data-hidden="1"`` or ``display:none``), like an
    #: unchecked Character Animator / Illustrator layer
    hidden: bool = False

    @property
    def norm(self) -> str:
        return norm(self.name)


def _pop_hidden(el: ET.Element) -> bool:
    """Is the element switched off? Its art is still loaded so it can be shown."""
    hidden = el.get("data-hidden") in ("1", "true")
    if el.get("display") == "none":
        hidden = True
        del el.attrib["display"]
    if el.get("visibility") == "hidden":
        hidden = True
        del el.attrib["visibility"]
    style = el.get("style")
    if style and ("display:none" in style.replace(" ", "")
                  or "visibility:hidden" in style.replace(" ", "")):
        hidden = True
        el.set("style", ";".join(p for p in style.split(";")
                                 if p.replace(" ", "") not in ("display:none", "visibility:hidden")))
    return hidden


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


class LayeredSVG(SVGMobject):
    """An :class:`SVGMobject` that remembers its layer tree in :attr:`nodes`."""

    def __init__(self, file_name, **kwargs):
        self.nodes: dict[str, Node] = {}
        self.root_key = "__root"
        self.gradients: dict = {}
        kwargs.setdefault("use_svg_cache", False)
        kwargs.setdefault("stroke_width", None)
        install_camera_gradients()
        super().__init__(file_name, **kwargs)
        finish_gradients(self)

    # -- 1. name every element before svgelements sees the file -------------
    def modify_xml_tree(self, element_tree: ET.ElementTree) -> ET.ElementTree:
        root = element_tree.getroot()
        self.gradients = gradients_from_tree(root)
        self.nodes = {self.root_key: Node(self.root_key, None, "svg", None)}
        used_ids = {el.get("id") for el in root.iter() if el.get("id")}
        counter = 0

        def visit(el: ET.Element, parent_key: str) -> None:
            nonlocal counter
            for child in el:
                tag = _local_tag(child.tag)
                if tag in SKIP_TAGS:
                    continue
                raw_id = child.get("id")
                name = (child.get(INKSCAPE_LABEL) or child.get("data-name")
                        or (decode_name(raw_id) if raw_id else None))
                if raw_id:
                    key = raw_id
                else:
                    while f"__pp{counter}" in used_ids:
                        counter += 1
                    key = f"__pp{counter}"
                    counter += 1
                    child.set("id", key)
                if key in self.nodes:  # duplicate id in the file
                    key = f"{key}__{counter}"
                    counter += 1
                    child.set("id", key)
                hidden = _pop_hidden(child)
                self.nodes[key] = Node(key, name, tag, parent_key, hidden=hidden)
                self.nodes[parent_key].children.append(key)
                visit(child, key)

        visit(root, self.root_key)
        return super().modify_xml_tree(element_tree)

    # -- 2. convert shapes, remembering which element each came from --------
    def get_mobjects_from(self, svg: se.SVG):
        result: list[VMobject] = []
        stack: list[tuple[se.SVGElement, str]] = [(svg, self.root_key)]
        while stack:
            element, owner = stack.pop()
            el_id = getattr(element, "id", None)
            key = el_id if el_id in self.nodes else owner
            if isinstance(element, (se.Group, se.Use)):
                stack.extend((sub, key) for sub in element[::-1])
                continue
            if not isinstance(element, SHAPES):
                continue
            try:
                mob = self.get_mob_from_shape_element(element)
            except Exception as exc:  # pragma: no cover - mirrors Manim
                logger.error(f"manim-puppet: could not convert {key}: {exc}")
                continue
            if mob is not None:
                result.append(mob)
                self.nodes[key].mobjects.append(mob)
                gid = gradient_id(element)
                if gid in self.gradients:  # Manim would draw these black
                    apply_svg_gradient(mob, self.gradients[gid], base_fill_opacity(element))
        return result, {}

    # -- queries -------------------------------------------------------------
    def descendants(self, key: str, include_self: bool = True):
        if include_self:
            yield key
        for c in self.nodes[key].children:
            yield from self.descendants(c)

    def mobjects_of(self, key: str) -> list[VMobject]:
        return [m for k in self.descendants(key) for m in self.nodes[k].mobjects]

    def ancestors(self, key: str):
        p = self.nodes[key].parent
        while p is not None:
            yield p
            p = self.nodes[p].parent
