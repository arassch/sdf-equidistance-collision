"""Shared test/benchmark scenes with precomputed poses and ground truth.

A scene is shapes + body->grid map + pairs + poses for every frame
(``poses[f, b] = (x, y, z, qx, qy, qz, qw)``) + the true signed gap per
(frame, pair). Sphere-box and sphere-sphere truth is closed form; box-box truth
comes from FCL's GJK/EPA (exact for primitives).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .narrowphase import quat_axis_angle
from .shapes import Shape, make_box, make_sphere


@dataclass
class Scene:
    name: str
    shapes: list[Shape]
    body_grid: list[int]
    pairs: np.ndarray          # (P, 2)
    poses: np.ndarray          # (F, N, 7)
    truth: np.ndarray          # (F, P) signed gap
    eps: float
    cell: float


def quat_rotate_inv(q, v):
    """Rotate v by the inverse of unit quaternion q (xyzw)."""
    u, w = -np.asarray(q[:3]), q[3]
    return 2 * np.dot(u, v) * u + (w * w - np.dot(u, u)) * v + 2 * w * np.cross(u, v)


def pair_gap(shapes, gi, gj, pi, pj, fcl_ref=None):
    """True signed gap between body i (grid gi, pose pi) and body j."""
    si, sj = shapes[gi], shapes[gj]
    if si.kind == "sphere" and sj.kind == "sphere":
        return float(np.linalg.norm(pi[:3] - pj[:3]) - si.size[0] - sj.size[0])
    if si.kind == "sphere" or sj.kind == "sphere":
        if si.kind == "sphere":
            si, sj, pi, pj = sj, si, pj, pi
        local = quat_rotate_inv(pi[3:], pj[:3] - pi[:3])
        return float(si.sdf(local[None])[0] - sj.size[0])
    if fcl_ref is None:
        from .baselines import FclReference
        fcl_ref = FclReference(shapes, "gjk")
    return fcl_ref.gap(gi, gj, pi, pj)


def _truth(shapes, body_grid, pairs, poses):
    ref = None
    if any(shapes[body_grid[a]].kind == "box" and shapes[body_grid[b]].kind == "box" for a, b in pairs):
        from .baselines import FclReference
        ref = FclReference(shapes, "gjk")
    F = poses.shape[0]
    out = np.zeros((F, len(pairs)))
    for f in range(F):
        for p, (a, b) in enumerate(pairs):
            out[f, p] = pair_gap(shapes, body_grid[a], body_grid[b], poses[f, a], poses[f, b], ref)
    return out


def sweep(frames: int = 120, cell: float = 0.04, eps: float = 0.1, point_spacing: float | None = None) -> Scene:
    """A ball sweeps past a spinning box: approach, near miss, contact, separation.

    Body 0 is the box (A, spinning about z), body 1 the ball (B, moving in the
    z = 0 plane), so a z = 0 slice shows the whole story.
    """
    pad = eps + 6 * cell
    shapes = [make_box((0.5, 0.3, 0.4), cell, pad, point_spacing), make_sphere(0.45, cell, pad, point_spacing)]
    poses = np.zeros((frames, 2, 7), dtype=np.float32)
    for f in range(frames):
        t = f / max(1, frames - 1)
        poses[f, 0, 3:] = quat_axis_angle([0, 0, 1], 1.8 * t)
        poses[f, 1, :3] = [-1.6 + 3.2 * t, 1.02 - 0.12 * math.sin(math.pi * t), 0.0]
        poses[f, 1, 6] = 1.0
    pairs = np.array([[0, 1]], dtype=np.int32)
    return Scene("sweep", shapes, [0, 1], pairs, poses, _truth(shapes, [0, 1], pairs, poses), eps, cell)


def row(bodies: int = 16, frames: int = 120, cell: float = 0.04, eps: float = 0.05,
        point_spacing: float | None = None, spacing: float = 1.05) -> Scene:
    """A row of alternating balls and boxes that wobble and spin into their neighbours.

    Same motion as bench/bench_transfers.py; that benchmark packs bodies at
    spacing 0.95 (always touching), the default here leaves room for near misses.
    """
    pad = eps + 4 * cell
    shapes = [make_sphere(0.5, cell, pad, point_spacing), make_box((0.4, 0.4, 0.4), cell, pad, point_spacing)]
    body_grid = [b % 2 for b in range(bodies)]
    poses = np.zeros((frames, bodies, 7), dtype=np.float32)
    for f in range(frames):
        t = f / 60.0
        for b in range(bodies):
            poses[f, b, :3] = [b * spacing + 0.08 * math.sin(2 * t + b), 0, 0]
            poses[f, b, 3:] = quat_axis_angle([0.3, 1.0, 0.2 * b], 0.7 * t + b)
    pairs = np.array([[b, b + 1] for b in range(bodies - 1)], dtype=np.int32)
    return Scene("row", shapes, body_grid, pairs, poses, _truth(shapes, body_grid, pairs, poses), eps, cell)
