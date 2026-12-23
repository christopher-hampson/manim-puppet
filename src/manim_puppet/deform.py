"""Automatic mesh deformation for layers (Character Animator-style warping).

How it works
------------
1. **Raster snapshot.** The layer's artwork is drawn into a hidden
   black-and-white mask with Cairo. This only defines where the artwork is;
   it is never shown.
2. **Mesh.** A triangle mesh is generated over the mask. Parts that don't
   touch, such as an arm hanging beside the torso, are not connected, so
   moving one never drags the other.
3. **Deformation.** Handles (joints from IK, plus "stick" points along each
   bone and anchors that keep the rest of the layer in place) pull on the
   mesh, and an as-rigid-as-possible (ARAP) solve bends it smoothly. This is
   the same family of technique as Character Animator's mesh warp and the
   After Effects Puppet tool.
4. **Vector mapping.** Every Bezier control point of the original artwork is
   tied to a mesh triangle (barycentric coordinates) and follows it. Curves
   are subdivided first so long straight edges can bend. The result stays
   crisp vector art at any resolution.

Only SciPy and Cairo are needed; Manim already depends on both.
"""

from __future__ import annotations

import copy

import cairo
import numpy as np
from manim.utils.bezier import partial_bezier_points
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from .svg_gradients import resplit_gradient

SUPERSAMPLE = 4  # mask pixels per mesh cell, per axis


# --------------------------------------------------------------------------
# artwork preparation
# --------------------------------------------------------------------------
def split_counts(points: np.ndarray, max_len: float) -> list[int]:
    """How many pieces :func:`subdivide` cuts each cubic of ``points`` into."""
    quads = points.reshape(-1, 4, points.shape[1])
    return [max(1, int(np.ceil(np.linalg.norm(np.diff(q, axis=0), axis=1).sum() / max_len)))
            for q in quads]


def subdivide(points: np.ndarray, max_len: float, counts: list[int] | None = None) -> np.ndarray:
    """Split cubic Beziers (Manim's 4-point layout) so no piece is longer than ``max_len``,
    or into ``counts`` pieces each (to split other points of the same curves alike)."""
    if len(points) < 4 or (counts is None and max_len <= 0):
        return points
    if counts is None:
        counts = split_counts(points, max_len)
    out = []
    for quad, k in zip(points.reshape(-1, 4, points.shape[1]), counts):
        if k == 1:
            out.append(quad)
        else:
            out += [partial_bezier_points(quad, i / k, (i + 1) / k) for i in range(k)]
    return np.concatenate(out)


def _subpaths(points: np.ndarray):
    """Yield arrays of 4-point quads, one per connected subpath."""
    quads = points.reshape(-1, 4, points.shape[1])
    start = 0
    for i in range(1, len(quads) + 1):
        if i == len(quads) or not np.allclose(quads[i - 1][3], quads[i][0], atol=1e-6):
            yield quads[start:i]
            start = i


def rasterize(shapes, origin, pix, size) -> np.ndarray:
    """Draw ``shapes`` [(points, filled, stroke_width_scene)] into a boolean mask.

    Row 0 of the mask is the *top* of the region.
    """
    w, h = size
    surf = cairo.ImageSurface(cairo.FORMAT_A8, w, h)
    ctx = cairo.Context(surf)
    y_top = origin[1] + h * pix
    ctx.set_matrix(cairo.Matrix(1 / pix, 0, 0, -1 / pix, -origin[0] / pix, y_top / pix))
    ctx.set_source_rgba(0, 0, 0, 1)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.set_line_join(cairo.LINE_JOIN_ROUND)
    for points, filled, stroke in shapes:
        if len(points) < 4:
            continue
        ctx.new_path()
        for sp in _subpaths(points):
            ctx.move_to(*sp[0][0][:2])
            for _, h1, h2, b in sp:
                ctx.curve_to(h1[0], h1[1], h2[0], h2[1], b[0], b[1])
        if filled:
            ctx.fill_preserve()
        if stroke > 0:
            ctx.set_line_width(stroke)
            ctx.stroke_preserve()
        ctx.new_path()
    surf.flush()
    data = np.frombuffer(surf.get_data(), np.uint8).reshape(h, surf.get_stride())[:, :w]
    return data > 0


# --------------------------------------------------------------------------
# mesh
# --------------------------------------------------------------------------
class GridMesh:
    """Triangle mesh over the cells of a mask; points map in via barycentrics."""

    def __init__(self, mask: np.ndarray, origin, cell: float):
        ss = SUPERSAMPLE
        ny, nx = mask.shape[0] // ss, mask.shape[1] // ss
        kept = mask[:ny * ss, :nx * ss].reshape(ny, ss, nx, ss).any(axis=(1, 3))
        if not kept.any():
            raise ValueError("layer has no visible artwork to build a mesh from")
        self.origin = np.asarray(origin, float)
        self.cell = cell
        self.y_top = self.origin[1] + ny * cell
        self.kept = kept
        vid = -np.ones((ny + 1, nx + 1), int)
        rows, cols = np.nonzero(kept)
        for r, c in zip(rows, cols):
            vid[r:r + 2, c:c + 2] = 0  # mark used
        used = np.argwhere(vid == 0)
        vid[used[:, 0], used[:, 1]] = np.arange(len(used))
        self.vid = vid
        self.vertices = np.column_stack([self.origin[0] + used[:, 1] * cell,
                                         self.y_top - used[:, 0] * cell])
        tris = []
        for r, c in zip(rows, cols):
            v00, v01, v10, v11 = vid[r, c], vid[r, c + 1], vid[r + 1, c], vid[r + 1, c + 1]
            tris += [(v00, v10, v11), (v00, v11, v01)]
        self.triangles = np.array(tris)
        self._cells = np.column_stack([rows, cols])
        centres = np.column_stack([self.origin[0] + (cols + 0.5) * cell,
                                   self.y_top - (rows + 0.5) * cell])
        self._tree = cKDTree(centres)

    def weights(self, points: np.ndarray) -> sparse.csr_matrix:
        """Sparse matrix W with ``W @ vertices == points`` (affine, extrapolates outside)."""
        pts = np.asarray(points, float)[:, :2]
        ny, nx = self.kept.shape
        c = np.floor((pts[:, 0] - self.origin[0]) / self.cell).astype(int)
        r = np.floor((self.y_top - pts[:, 1]) / self.cell).astype(int)
        inside = (r >= 0) & (r < ny) & (c >= 0) & (c < nx)
        ok = np.zeros(len(pts), bool)
        ok[inside] = self.kept[r[inside], c[inside]]
        if (~ok).any():
            _, idx = self._tree.query(pts[~ok])
            r[~ok], c[~ok] = self._cells[idx, 0], self._cells[idx, 1]
        u = (pts[:, 0] - (self.origin[0] + c * self.cell)) / self.cell
        v = ((self.y_top - r * self.cell) - pts[:, 1]) / self.cell
        V = self.vid
        lower = v >= u
        # lower triangle (v00, v10, v11): (1-v), (v-u), u
        # upper triangle (v00, v11, v01): (1-u), v, (u-v)
        i0 = V[r, c]
        i1 = np.where(lower, V[r + 1, c], V[r + 1, c + 1])
        i2 = np.where(lower, V[r + 1, c + 1], V[r, c + 1])
        w0 = np.where(lower, 1 - v, 1 - u)
        w1 = np.where(lower, v - u, v)
        w2 = np.where(lower, u, u - v)
        n = len(pts)
        rows = np.repeat(np.arange(n), 3)
        cols = np.column_stack([i0, i1, i2]).ravel()
        vals = np.column_stack([w0, w1, w2]).ravel()
        return sparse.csr_matrix((vals, (rows, cols)), shape=(n, len(self.vertices)))


# --------------------------------------------------------------------------
# ARAP
# --------------------------------------------------------------------------
class ARAP:
    """2D as-rigid-as-possible deformation with soft point constraints.

    Constraint points can lie anywhere on the mesh (not only on vertices).
    The system matrix is factorised once; each frame is a few cheap solves.
    """

    def __init__(self, vertices, triangles, constraint_weights: sparse.csr_matrix,
                 stiffness: float = 1e4):
        self.P = np.asarray(vertices, float)
        t = np.asarray(triangles)
        e = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
        e = np.unique(np.sort(e, axis=1), axis=0)
        self.I = np.concatenate([e[:, 0], e[:, 1]])  # directed edges i -> j
        self.J = np.concatenate([e[:, 1], e[:, 0]])
        n = len(self.P)
        A = sparse.csr_matrix((np.ones(len(self.I)), (self.I, self.J)), shape=(n, n))
        L = sparse.diags(np.asarray(A.sum(1)).ravel()) - A
        self.C = constraint_weights
        self.k = stiffness
        self.lu = splu((L + self.k * (self.C.T @ self.C)).tocsc())
        self.E = self.P[self.I] - self.P[self.J]
        self.x = None

    def _initial(self, targets):
        src = self.C @ self.P
        mu_s, mu_t = src.mean(0), targets.mean(0)
        a, b = src - mu_s, targets - mu_t
        if len(src) < 2 or np.abs(a).sum() < 1e-9:
            return self.P - mu_s + mu_t
        H = a.T @ b
        ang = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        return (self.P - mu_s) @ R.T + mu_t

    def solve(self, targets, iterations: int = 10, warm: bool = True) -> np.ndarray:
        targets = np.asarray(targets, float)[:, :2]
        x = self.x if (warm and self.x is not None) else self._initial(targets)
        I, J, E = self.I, self.J, self.E
        ct = self.k * (self.C.T @ targets)
        n = len(self.P)
        for _ in range(iterations):
            d = x[I] - x[J]
            s = np.bincount(I, E[:, 0] * d[:, 1] - E[:, 1] * d[:, 0], n)
            c = np.bincount(I, E[:, 0] * d[:, 0] + E[:, 1] * d[:, 1], n)
            th = np.arctan2(s, c)
            cs, sn = np.cos(th), np.sin(th)
            ri = np.column_stack([cs[I] * E[:, 0] - sn[I] * E[:, 1], sn[I] * E[:, 0] + cs[I] * E[:, 1]])
            rj = np.column_stack([cs[J] * E[:, 0] - sn[J] * E[:, 1], sn[J] * E[:, 0] + cs[J] * E[:, 1]])
            b = 0.5 * (ri + rj)
            rhs = np.column_stack([np.bincount(I, b[:, 0], n), np.bincount(I, b[:, 1], n)]) + ct
            x = np.column_stack([self.lu.solve(rhs[:, 0]), self.lu.solve(rhs[:, 1])])
        self.x = x
        return x

    def reset(self):
        self.x = None

    def __deepcopy__(self, memo):
        # the factorisation and rest data are read-only: share them
        new = copy.copy(self)
        new.x = None if self.x is None else self.x.copy()
        memo[id(self)] = new
        return new


# --------------------------------------------------------------------------
class LayerMesh:
    """A deformable layer: mesh + ARAP + mapping for its artwork.

    Parameters
    ----------
    mobjects
        The layer's shapes. Their ``_pp_rest`` points are subdivided in place.
    constraint_points
        (m, 2) rest positions of every handle/stick/anchor point.
    resolution
        Mesh cells along the layer's longer side.
    mask_mobjects
        The shapes that make up the mesh (default: all of ``mobjects``).
        Others, e.g. hidden swap-set alternatives, are carried along by the
        mesh without adding to it.
    """

    def __init__(self, mobjects, constraint_points, resolution: int = 48,
                 stiffness: float = 1e4, iterations: int = 10, mask_mobjects=None):
        mask_mobjects = [m for m in (mask_mobjects or mobjects) if len(m._pp_rest)] \
            or [m for m in mobjects if len(m._pp_rest)]
        pts = np.vstack([m._pp_rest for m in mask_mobjects])
        lo, hi = pts[:, :2].min(0), pts[:, :2].max(0)
        cell = max(hi - lo) / resolution
        for m in mobjects:  # let long straight edges bend
            if len(m._pp_rest):
                counts = split_counts(m._pp_rest, cell * 0.75)
                m._pp_rest = subdivide(m._pp_rest, 0, counts)
                m.points = m._pp_rest.copy()
                resplit_gradient(m, lambda ref: subdivide(ref, 0, counts))
        max_stroke = max((m.get_stroke_width() * 0.01 for m in mask_mobjects), default=0)
        origin = lo - cell - max_stroke
        span = hi - lo + 2 * (cell + max_stroke)
        n = np.ceil(span / cell).astype(int) + 1
        pix = cell / SUPERSAMPLE
        shapes = [(m._pp_rest, m._pp_fill.max(initial=0) > 0,
                   m.get_stroke_width() * 0.01 if m._pp_stroke.max(initial=0) > 0 else 0)
                  for m in mask_mobjects]
        mask = rasterize(shapes, origin, pix, (n[0] * SUPERSAMPLE, n[1] * SUPERSAMPLE))
        self.mask = mask
        self.mesh = GridMesh(mask, origin, cell)
        self.mobjects = list(mobjects)
        self.offsets = np.cumsum([0] + [len(m._pp_rest) for m in self.mobjects])
        all_pts = np.vstack([m._pp_rest for m in self.mobjects])
        self.W = self.mesh.weights(all_pts)
        user = np.asarray(constraint_points, float).reshape(-1, 2)
        self.n_user = len(user)
        # islands of the mesh that no handle touches get two rigid anchors
        extra = self._island_anchors(self.mesh.weights(user) if len(user) else None)
        self.rest_constraints = np.vstack([user, extra]) if len(extra) else user
        self.arap = ARAP(self.mesh.vertices, self.mesh.triangles,
                         self.mesh.weights(self.rest_constraints), stiffness)
        self.iterations = iterations
        self._z = all_pts[:, 2:].copy()

    def _island_anchors(self, Wc):
        from scipy.sparse.csgraph import connected_components

        t = self.mesh.triangles
        n = len(self.mesh.vertices)
        e = np.vstack([t[:, [0, 1]], t[:, [1, 2]]])
        adj = sparse.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
        k, label = connected_components(adj, directed=False)
        touched = set()
        if Wc is not None:
            cols = np.unique(Wc.nonzero()[1])
            touched = set(label[cols])
        out = []
        V = self.mesh.vertices
        for comp in range(k):
            if comp in touched:
                continue
            idx = np.flatnonzero(label == comp)
            a = V[idx[np.argmin(np.linalg.norm(V[idx] - V[idx].mean(0), axis=1))]]
            b = V[idx[np.argmax(np.linalg.norm(V[idx] - a, axis=1))]]
            out += [a, b]
        return np.array(out).reshape(-1, 2)

    def deform(self, targets, rigid=None) -> list[np.ndarray]:
        """New rest-frame points for each mobject.

        ``targets`` are positions for the constraint points given at
        construction; ``rigid`` (3x3) moves the automatic island anchors.
        """
        targets = np.asarray(targets, float).reshape(-1, 2)
        extra = self.rest_constraints[self.n_user:]
        if len(extra):
            M = np.eye(3) if rigid is None else rigid
            targets = np.vstack([targets, extra @ M[:2, :2].T + M[:2, 2]])
        V = self.arap.solve(targets, self.iterations)
        xy = self.W @ V
        pts = np.hstack([xy, self._z])
        return [pts[a:b] for a, b in zip(self.offsets[:-1], self.offsets[1:])]

    def reset(self):
        self.arap.reset()
