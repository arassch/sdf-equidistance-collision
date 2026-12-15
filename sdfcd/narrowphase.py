"""Equal-distance-surface contact and near-contact detection between SDF bodies.

Everything in this module that runs per frame is a Warp kernel operating on
device arrays. A frame needs no host<->device copies: poses live on the device,
result buffers are reset with device-side fills, and nothing is read back
unless the caller explicitly asks (outside the timed loop).

Method (brute-force baseline, step 1 of the plan)
-------------------------------------------------
For each body pair (A, B) and each cell of A's grid:

1. Sample dA and dB at the cell centre (B through the relative pose).
2. Lipschitz culling: an SDF changes by at most the distance moved, so inside a
   cell of half-diagonal r, dA + dB changes by at most 2r and |dA| - |dB| by at
   most 2r. Skip the cell if dA + dB > eps + 2r (too far apart to be a near
   contact) or if ||dA| - |dB|| > 2r (the equal-distance surface cannot cross it).
3. Corner test: the cell holds the equal-distance surface if f = |dA| - |dB|
   changes sign over its 8 corners.
4. Keep only same-sign cells (both outside: separated, both inside: overlapping).
   Mixed-sign equal-distance sheets lie inside one body only and are not contacts.
5. Project the cell centre onto the surface with one Newton step on f = dA - dB.
6. gap = dA + dB at that point: < 0 is penetration depth (negated), 0..eps is a
   near contact. Normal = normalise(grad dB - grad dA), pointing from B to A.

Fixes relative to the 2013 code: B is always sampled in B's local frame, the
reported depth is dA + dB (not dB alone, which is about half of it), CPU/GPU
use one criterion, and same-sign filtering replaces the ad-hoc thresholds.
"""
from __future__ import annotations

import math

import numpy as np
import warp as wp

from .shapes import SdfGrid

BIG = 1.0e30


@wp.func
def grid_node(data: wp.array(dtype=float), off: int, res: wp.vec3i, i: int, j: int, k: int):
    return data[off + (i * res[1] + j) * res[2] + k]


@wp.func
def grid_sample(
    data: wp.array(dtype=float), off: int, res: wp.vec3i, origin: wp.vec3, cell: float, p: wp.vec3
):
    """Trilinear SDF sample in the grid's local frame.

    Points outside the grid are clamped to it and the clamp distance is added,
    which keeps far-away samples large (an upper bound, fine for culling).
    """
    q = (p - origin) / cell
    hi = wp.vec3(float(res[0] - 1), float(res[1] - 1), float(res[2] - 1))
    qc = wp.vec3(wp.clamp(q[0], 0.0, hi[0]), wp.clamp(q[1], 0.0, hi[1]), wp.clamp(q[2], 0.0, hi[2]))
    extra = wp.length(q - qc) * cell

    i0 = wp.min(int(wp.floor(qc[0])), res[0] - 2)
    j0 = wp.min(int(wp.floor(qc[1])), res[1] - 2)
    k0 = wp.min(int(wp.floor(qc[2])), res[2] - 2)
    fx = qc[0] - float(i0)
    fy = qc[1] - float(j0)
    fz = qc[2] - float(k0)

    c000 = grid_node(data, off, res, i0, j0, k0)
    c100 = grid_node(data, off, res, i0 + 1, j0, k0)
    c010 = grid_node(data, off, res, i0, j0 + 1, k0)
    c110 = grid_node(data, off, res, i0 + 1, j0 + 1, k0)
    c001 = grid_node(data, off, res, i0, j0, k0 + 1)
    c101 = grid_node(data, off, res, i0 + 1, j0, k0 + 1)
    c011 = grid_node(data, off, res, i0, j0 + 1, k0 + 1)
    c111 = grid_node(data, off, res, i0 + 1, j0 + 1, k0 + 1)

    c00 = c000 * (1.0 - fx) + c100 * fx
    c10 = c010 * (1.0 - fx) + c110 * fx
    c01 = c001 * (1.0 - fx) + c101 * fx
    c11 = c011 * (1.0 - fx) + c111 * fx
    c0 = c00 * (1.0 - fy) + c10 * fy
    c1 = c01 * (1.0 - fy) + c11 * fy
    return c0 * (1.0 - fz) + c1 * fz + extra


@wp.func
def sample_body(
    data: wp.array(dtype=float),
    offsets: wp.array(dtype=int),
    resolutions: wp.array(dtype=wp.vec3i),
    origins: wp.array(dtype=wp.vec3),
    cells: wp.array(dtype=float),
    g: int,
    p: wp.vec3,
):
    return grid_sample(data, offsets[g], resolutions[g], origins[g], cells[g], p)


@wp.func
def grad_pair(
    data: wp.array(dtype=float),
    offsets: wp.array(dtype=int),
    resolutions: wp.array(dtype=wp.vec3i),
    origins: wp.array(dtype=wp.vec3),
    cells: wp.array(dtype=float),
    ga: int,
    gb: int,
    a_to_b: wp.transform,
    p: wp.vec3,
    step: float,
):
    """Central-difference gradient of (dB - dA), in A's local frame."""
    g = wp.vec3(0.0, 0.0, 0.0)
    for ax in range(3):
        e = wp.vec3(0.0, 0.0, 0.0)
        e[ax] = step
        pp = p + e
        pm = p - e
        fp = sample_body(data, offsets, resolutions, origins, cells, gb, wp.transform_point(a_to_b, pp)) - sample_body(
            data, offsets, resolutions, origins, cells, ga, pp
        )
        fm = sample_body(data, offsets, resolutions, origins, cells, gb, wp.transform_point(a_to_b, pm)) - sample_body(
            data, offsets, resolutions, origins, cells, ga, pm
        )
        g[ax] = (fp - fm) / (2.0 * step)
    return g


@wp.kernel
def detect_pairs(
    pairs: wp.array(dtype=wp.vec2i),
    body_grid: wp.array(dtype=int),
    poses: wp.array(dtype=wp.transform),
    data: wp.array(dtype=float),
    offsets: wp.array(dtype=int),
    resolutions: wp.array(dtype=wp.vec3i),
    origins: wp.array(dtype=wp.vec3),
    cells: wp.array(dtype=float),
    eps: float,
    capacity: int,
    # outputs
    count: wp.array(dtype=int),
    out_pair: wp.array(dtype=int),
    out_point: wp.array(dtype=wp.vec3),
    out_normal: wp.array(dtype=wp.vec3),
    out_gap: wp.array(dtype=float),
    pair_count: wp.array(dtype=int),
    pair_min_gap: wp.array(dtype=float),
):
    pid, i, j, k = wp.tid()
    pr = pairs[pid]
    ba = pr[0]
    bb = pr[1]
    ga = body_grid[ba]
    gb = body_grid[bb]

    res_a = resolutions[ga]
    if i >= res_a[0] - 1 or j >= res_a[1] - 1 or k >= res_a[2] - 1:
        return

    h = cells[ga]
    r = 0.8660254 * h  # half cell diagonal
    xa = poses[ba]
    a_to_b = wp.transform_multiply(wp.transform_inverse(poses[bb]), xa)

    corner0 = origins[ga] + h * wp.vec3(float(i), float(j), float(k))
    c = corner0 + wp.vec3(0.5 * h, 0.5 * h, 0.5 * h)

    da = sample_body(data, offsets, resolutions, origins, cells, ga, c)
    db = sample_body(data, offsets, resolutions, origins, cells, gb, wp.transform_point(a_to_b, c))

    # Lipschitz culling from a single sample.
    if da + db > eps + 2.0 * r:
        return
    if wp.abs(wp.abs(da) - wp.abs(db)) > 2.0 * r:
        return
    # Same-sign filter: mixed-sign equal-distance sheets are inside one body only.
    if da * db < 0.0 and (wp.abs(da) > r or wp.abs(db) > r):
        return

    # Corner sign-change test on f = |dA| - |dB|.
    npos = int(0)
    nneg = int(0)
    for corner in range(8):
        off = wp.vec3(float(corner & 1), float((corner >> 1) & 1), float((corner >> 2) & 1)) * h
        pc = corner0 + off
        fa = sample_body(data, offsets, resolutions, origins, cells, ga, pc)
        fb = sample_body(data, offsets, resolutions, origins, cells, gb, wp.transform_point(a_to_b, pc))
        if wp.abs(fa) - wp.abs(fb) >= 0.0:
            npos += 1
        else:
            nneg += 1
    if npos == 0 or nneg == 0:
        return

    # One Newton step onto dA - dB = 0, staying inside the cell.
    step = 0.5 * h
    g = grad_pair(data, offsets, resolutions, origins, cells, ga, gb, a_to_b, c, step)  # grad(dB - dA)
    gg = wp.dot(g, g)
    p = c
    if gg > 1.0e-12:
        p = c + (da - db) / gg * g
        d = p - c
        dl = wp.length(d)
        if dl > r:
            p = c + d * (r / dl)

    da = sample_body(data, offsets, resolutions, origins, cells, ga, p)
    db = sample_body(data, offsets, resolutions, origins, cells, gb, wp.transform_point(a_to_b, p))
    gap = da + db
    if gap > eps:
        return

    n_local = wp.vec3(0.0, 0.0, 0.0)
    if gg > 1.0e-12:
        n_local = g / wp.sqrt(gg)

    slot = wp.atomic_add(count, 0, 1)
    if slot < capacity:
        out_pair[slot] = pid
        out_point[slot] = wp.transform_point(xa, p)
        out_normal[slot] = wp.transform_vector(xa, n_local)
        out_gap[slot] = gap
    wp.atomic_add(pair_count, pid, 1)
    wp.atomic_min(pair_min_gap, pid, gap)


class GridAtlas:
    """All SDF grids packed into flat device arrays (uploaded once at setup)."""

    def __init__(self, grids: list[SdfGrid], device=None):
        offs, flat = [], []
        o = 0
        for g in grids:
            offs.append(o)
            flat.append(g.data.reshape(-1))
            o += g.data.size
        self.device = wp.get_device(device)
        self.grids = grids
        self.data = wp.array(np.concatenate(flat).astype(np.float32), dtype=float, device=device)
        self.offsets = wp.array(np.array(offs, dtype=np.int32), dtype=int, device=device)
        self.resolutions = wp.array(np.array([g.res for g in grids], dtype=np.int32), dtype=wp.vec3i, device=device)
        self.origins = wp.array(np.array([g.origin for g in grids], dtype=np.float32), dtype=wp.vec3, device=device)
        self.cells = wp.array(np.array([g.cell for g in grids], dtype=np.float32), dtype=float, device=device)
        self.max_cells = tuple(int(max(g.res[a] for g in grids)) - 1 for a in range(3))

    @property
    def nbytes(self) -> int:
        return int(self.data.capacity)


class Detector:
    """Owns the device-resident pair list and result buffers.

    `run()` launches work only; it never copies to or from the host.
    `results()` reads back and is meant for tests and debugging, outside timed loops.
    """

    def __init__(self, atlas: GridAtlas, body_grid, pairs, eps: float, capacity: int = 1 << 16):
        dev = atlas.device
        self.atlas = atlas
        self.eps = float(eps)
        self.capacity = int(capacity)
        self.body_grid = wp.array(np.asarray(body_grid, dtype=np.int32), dtype=int, device=dev)
        self.pairs = wp.array(np.asarray(pairs, dtype=np.int32).reshape(-1, 2), dtype=wp.vec2i, device=dev)
        n_pairs = self.pairs.shape[0]
        self.count = wp.zeros(1, dtype=int, device=dev)
        self.out_pair = wp.zeros(self.capacity, dtype=int, device=dev)
        self.out_point = wp.zeros(self.capacity, dtype=wp.vec3, device=dev)
        self.out_normal = wp.zeros(self.capacity, dtype=wp.vec3, device=dev)
        self.out_gap = wp.zeros(self.capacity, dtype=float, device=dev)
        self.pair_count = wp.zeros(n_pairs, dtype=int, device=dev)
        self.pair_min_gap = wp.full(n_pairs, BIG, dtype=float, device=dev)

    def run(self, poses: wp.array):
        """Reset result buffers and detect, entirely on the device."""
        a = self.atlas
        self.count.zero_()
        self.pair_count.zero_()
        self.pair_min_gap.fill_(BIG)
        mx = a.max_cells
        wp.launch(
            detect_pairs,
            dim=(self.pairs.shape[0], mx[0], mx[1], mx[2]),
            inputs=[
                self.pairs, self.body_grid, poses,
                a.data, a.offsets, a.resolutions, a.origins, a.cells,
                self.eps, self.capacity,
            ],
            outputs=[
                self.count, self.out_pair, self.out_point, self.out_normal, self.out_gap,
                self.pair_count, self.pair_min_gap,
            ],
            device=a.device,
        )

    def results(self) -> dict:
        """Copy results to the host (debug/test only)."""
        n = int(self.count.numpy()[0])
        m = min(n, self.capacity)
        return {
            "count": n,
            "overflow": n > self.capacity,
            "pair": self.out_pair.numpy()[:m],
            "point": self.out_point.numpy()[:m],
            "normal": self.out_normal.numpy()[:m],
            "gap": self.out_gap.numpy()[:m],
            "pair_count": self.pair_count.numpy(),
            "pair_min_gap": self.pair_min_gap.numpy(),
        }


def make_poses(positions, quats=None, device=None) -> wp.array:
    """Host helper: build a pose array (xyz + quaternion xyzw)."""
    positions = np.asarray(positions, dtype=np.float32).reshape(-1, 3)
    n = positions.shape[0]
    if quats is None:
        quats = np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (n, 1))
    quats = np.asarray(quats, dtype=np.float32).reshape(-1, 4)
    return wp.array(np.concatenate([positions, quats], axis=1), dtype=wp.transform, device=device)


def quat_axis_angle(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    s = math.sin(0.5 * angle)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, math.cos(0.5 * angle)], dtype=np.float32)
