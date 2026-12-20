"""2D inverse kinematics.

* :func:`solve_two_bone` - exact solution for arms and legs.
* :func:`solve_fabrik` - FABRIK for chains of any length.
* :func:`solve_smooth` - reaches like FABRIK but keeps the drawn curve
  (tails, tentacles): each joint stays as close to its rest angle as it can.
* :func:`solve_chain` - picks one of the above.

All functions work on 2D numpy points and return the new joint positions
(root first, effector last). The root never moves.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-9


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > EPS else np.array([1.0, 0.0])


def _rot(v, a):
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def solve_two_bone(root, l1, l2, target, bend=1.0):
    """Joint positions ``[root, middle, end]`` reaching toward ``target``.

    ``bend`` (+1 / -1) picks which way the middle joint (elbow, knee) bends:
    +1 bends counter-clockwise from the root->target line.
    If the target is out of reach the limb points straight at it.
    """
    root = np.asarray(root, float)
    target = np.asarray(target, float)
    to_t = target - root
    d = np.linalg.norm(to_t)
    d = np.clip(d, abs(l1 - l2) + 1e-6, l1 + l2 - 1e-6)
    axis = _unit(to_t)
    cos_a = np.clip((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1.0, 1.0)
    a = np.arccos(cos_a)
    mid = root + l1 * _rot(axis, np.sign(bend or 1) * a)
    end = mid + l2 * _unit(root + d * axis - mid)
    return np.array([root, mid, end])


def solve_fabrik(joints, target, iterations=20, tolerance=1e-4, pole=None):
    """FABRIK: ``joints`` is the current chain (root first), lengths are kept.

    ``pole`` optionally pulls interior joints toward a point, which keeps the
    chain bending a consistent way.
    """
    p = np.array(joints, float)
    lengths = np.linalg.norm(np.diff(p, axis=0), axis=1)
    root = p[0].copy()
    target = np.asarray(target, float)
    if np.linalg.norm(target - root) >= lengths.sum():
        d = _unit(target - root)
        for i in range(1, len(p)):
            p[i] = p[i - 1] + d * lengths[i - 1]
        return p
    if pole is not None:
        pole = np.asarray(pole, float)
        for i in range(1, len(p) - 1):
            p[i] = p[i] + 0.25 * (pole - p[i])
    for _ in range(iterations):
        p[-1] = target
        for i in range(len(p) - 2, -1, -1):
            p[i] = p[i + 1] + _unit(p[i] - p[i + 1]) * lengths[i]
        p[0] = root
        for i in range(1, len(p)):
            p[i] = p[i - 1] + _unit(p[i] - p[i - 1]) * lengths[i - 1]
        if np.linalg.norm(p[-1] - target) < tolerance:
            break
    return p


def _angles(points):
    """Relative joint angles of a chain (first one absolute)."""
    d = np.diff(np.asarray(points, float), axis=0)
    a = np.arctan2(d[:, 1], d[:, 0])
    rel = np.diff(a, prepend=0.0)
    return (rel + np.pi) % (2 * np.pi) - np.pi if len(rel) else rel


def _forward(root, lengths, theta):
    a = np.cumsum(theta)
    steps = lengths[:, None] * np.stack([np.cos(a), np.sin(a)], axis=1)
    return np.vstack([root, root + np.cumsum(steps, axis=0)])


def solve_smooth(rest_joints, target, root=None, previous=None, iterations=60, stiffness=0.5):
    """Reach ``target`` while bending as little as possible from the rest shape.

    Damped least squares on the joint angles. The null-space step pulls every
    joint back toward its rest angle, so a curled tip stays curled and the
    bending is spread along the chain instead of collecting in kinks.
    If the target is out of reach the chain stretches toward it.
    """
    rest = np.asarray(rest_joints, float)
    root = rest[0] if root is None else np.asarray(root, float)[:2]
    target = np.asarray(target, float)[:2]
    lengths = np.linalg.norm(np.diff(rest, axis=0), axis=1)
    total = lengths.sum()
    theta_rest = _angles(rest)
    theta = _angles(previous) if previous is not None else theta_rest.copy()
    tol = 1e-9 * max(total, 1.0)
    for it in range(iterations + 10):
        p = _forward(root, lengths, theta)
        e = target - p[-1]
        r = p[-1] - p[:-1]
        J = np.stack([-r[:, 1], r[:, 0]])                       # 2 x n
        mu = 1e-3 * total if it < iterations else 1e-9 * total  # polish exactly at the end
        Jp = J.T @ np.linalg.inv(J @ J.T + (mu * mu) * np.eye(2))
        step = Jp @ e
        if it < iterations:
            pull = (theta_rest - theta + np.pi) % (2 * np.pi) - np.pi
            step = step + stiffness * (pull - Jp @ (J @ pull))
        elif e @ e < tol * tol:
            break
        biggest = np.abs(step).max()
        if biggest > 0.35:
            step *= 0.35 / biggest
        theta = theta + step
    return _forward(root, lengths, theta)


def solve_chain(rest_joints, target, root=None, bend=1.0, previous=None):
    """Solve a chain given its rest joint positions (root ... effector).

    ``root`` is where the chain's root currently is (defaults to rest).
    ``previous`` is the last solution, used as the FABRIK starting point for
    smooth motion.
    """
    rest = np.asarray(rest_joints, float)
    root = rest[0] if root is None else np.asarray(root, float)
    lengths = np.linalg.norm(np.diff(rest, axis=0), axis=1)
    if len(rest) == 2:
        return np.array([root, root + lengths[0] * _unit(np.asarray(target) - root)])
    if len(rest) == 3:
        return solve_two_bone(root, lengths[0], lengths[1], target, bend)
    return solve_smooth(rest, target, root=root, previous=previous)


def segment_transforms(rest_joints, new_joints):
    """3x3 affine matrices moving each rest segment onto the solved one."""
    rest = np.asarray(rest_joints, float)
    new = np.asarray(new_joints, float)
    mats = []
    for i in range(len(rest) - 1):
        a0 = np.arctan2(*(rest[i + 1] - rest[i])[::-1])
        a1 = np.arctan2(*(new[i + 1] - new[i])[::-1])
        mats.append(rotation_about(a1 - a0, rest[i], new[i]))
    return mats


def rotation_about(angle, pivot, to=None):
    """Rotate by ``angle`` about ``pivot`` then move the pivot to ``to``."""
    to = pivot if to is None else to
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s], [s, c]])
    M = np.eye(3)
    M[:2, :2] = R
    M[:2, 2] = np.asarray(to)[:2] - R @ np.asarray(pivot)[:2]
    return M
