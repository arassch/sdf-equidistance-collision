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
