"""Analytic signed distance functions (host side, NumPy) and grid baking.

These are used only at setup time to bake SDF grids and to compute ground
truth. Nothing here runs inside the per-frame loop.
Convention: negative inside, positive outside, unit: world length.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def sphere_sdf(p: np.ndarray, radius: float) -> np.ndarray:
    return np.linalg.norm(p, axis=-1) - radius


def box_sdf(p: np.ndarray, half_extents) -> np.ndarray:
    b = np.asarray(half_extents, dtype=np.float64)
    q = np.abs(p) - b
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
    inside = np.minimum(np.max(q, axis=-1), 0.0)
    return outside + inside


@dataclass
class SdfGrid:
    """A dense SDF sampled at grid nodes, in the body's local frame.

    Node (i, j, k) sits at origin + cell * (i, j, k). Cells are cubes.
    data has shape (nx, ny, nz).
    """

    data: np.ndarray
    origin: np.ndarray
    cell: float

    @property
    def res(self):
        return self.data.shape

    def sample(self, p: np.ndarray) -> np.ndarray:
        """Trilinear interpolation at points p (n, 3), same as the device sampler inside the grid."""
        q = (np.asarray(p, dtype=np.float64) - self.origin) / self.cell
        hi = np.array(self.res) - 1
        q = np.clip(q, 0, hi)
        i = np.minimum(np.floor(q).astype(int), hi - 1)
        f = q - i
        v = np.zeros(len(q))
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    w = ((f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
                         * (f[:, 2] if dz else 1 - f[:, 2]))
                    v += w * self.data[i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz]
        return v

    def project(self, p: np.ndarray, steps: int = 4) -> np.ndarray:
        """Move points onto the grid's own zero isosurface (Newton steps on the trilinear field)."""
        p = np.asarray(p, dtype=np.float64).copy()
        e = 0.25 * self.cell
        for _ in range(steps):
            d = self.sample(p)
            g = np.stack([(self.sample(p + e * ax) - self.sample(p - e * ax)) / (2 * e) for ax in np.eye(3)], 1)
            p -= (d / np.maximum((g * g).sum(1), 1e-12))[:, None] * g
        return p


def bake(sdf_fn, half_size, cell: float, padding: float) -> SdfGrid:
    """Sample sdf_fn on a cubic-cell grid covering [-half_size - padding, +half_size + padding].

    padding must exceed the near-contact margin plus a couple of cells, so the
    equal-distance surface of near (not yet touching) bodies lies inside both grids.
    """
    hs = np.asarray(half_size, dtype=np.float64) + padding
    n = np.ceil(2.0 * hs / cell).astype(int) + 1
    origin = -0.5 * cell * (n - 1)
    axes = [origin[a] + cell * np.arange(n[a]) for a in range(3)]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    pts = np.stack([X, Y, Z], axis=-1)
    return SdfGrid(data=sdf_fn(pts).astype(np.float32), origin=origin.astype(np.float32), cell=float(cell))


def sphere_grid(radius: float, cell: float, padding: float) -> SdfGrid:
    return bake(lambda p: sphere_sdf(p, radius), [radius] * 3, cell, padding)


def box_grid(half_extents, cell: float, padding: float) -> SdfGrid:
    return bake(lambda p: box_sdf(p, half_extents), half_extents, cell, padding)


# ---------------------------------------------------------------------------
# Surface samples (for the point-vs-SDF baseline)
# ---------------------------------------------------------------------------
def sphere_surface_points(radius: float, spacing: float) -> np.ndarray:
    """Roughly uniform points on a sphere (Fibonacci lattice), about `spacing` apart."""
    n = max(16, int(np.ceil(4.0 * np.pi * radius * radius / (spacing * spacing))))
    k = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * k / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * k
    p = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)
    return (radius * p).astype(np.float32)


def box_surface_points(half_extents, spacing: float) -> np.ndarray:
    """Points on the six faces of a box on a grid about `spacing` apart (edges and corners included)."""
    b = np.asarray(half_extents, dtype=np.float64)
    pts = []
    for ax in range(3):
        u, v = [a for a in range(3) if a != ax]
        nu = int(np.ceil(2 * b[u] / spacing)) + 1
        nv = int(np.ceil(2 * b[v] / spacing)) + 1
        U, V = np.meshgrid(np.linspace(-b[u], b[u], nu), np.linspace(-b[v], b[v], nv), indexing="ij")
        for s in (-1.0, 1.0):
            p = np.zeros((U.size, 3))
            p[:, ax] = s * b[ax]
            p[:, u] = U.ravel()
            p[:, v] = V.ravel()
            pts.append(p)
    p = np.unique(np.round(np.concatenate(pts), 9), axis=0)
    return p.astype(np.float32)


@dataclass
class Shape:
    """A body shape: its SDF grid plus what the baselines need."""

    kind: str                 # "sphere" | "box"
    size: tuple               # (radius,) or half extents
    grid: SdfGrid
    points: np.ndarray        # surface samples, local frame

    def sdf(self, p: np.ndarray) -> np.ndarray:
        """Exact SDF in the local frame."""
        if self.kind == "sphere":
            return sphere_sdf(p, self.size[0])
        return box_sdf(p, self.size)


def make_sphere(radius: float, cell: float, padding: float, point_spacing: float | None = None) -> Shape:
    return Shape("sphere", (float(radius),), sphere_grid(radius, cell, padding),
                 sphere_surface_points(radius, point_spacing or cell))


def make_box(half_extents, cell: float, padding: float, point_spacing: float | None = None) -> Shape:
    he = tuple(float(x) for x in half_extents)
    return Shape("box", he, box_grid(he, cell, padding), box_surface_points(he, point_spacing or cell))
