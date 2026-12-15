"""Equal-distance-surface contact and near-contact detection between SDF bodies.

Everything in this module that runs per frame is a Warp kernel operating on
device arrays. A frame needs no host<->device copies: poses live on the device,
result buffers are reset with device-side fills, the frame counter lives on the
device, and nothing is read back unless the caller explicitly asks (outside
timed loops). All methods can be captured in a CUDA graph.

The cell test (shared by every method)
--------------------------------------
For a body pair (A, B) and one cell of A's grid:

1. Sample dA and dB at the cell centre (B through the relative pose).
2. Lipschitz culling: an SDF changes by at most the distance moved, so inside a
   cell of half-diagonal r, dA + dB changes by at most 2r and |dA| - |dB| by at
   most 2r. Skip the cell if dA + dB > margin + 2r or ||dA| - |dB|| > 2r.
3. Corner test: the cell holds the equal-distance surface if f = |dA| - |dB|
   changes sign over its 8 corners.
4. Keep only same-sign cells (both outside: separated, both inside: overlapping).
   Mixed-sign equal-distance sheets lie inside one body only and are not contacts.
5. Project the cell centre onto the surface with one Newton step on f = dA - dB.
6. gap = dA + dB at that point: < 0 is penetration depth (negated), 0..eps is a
   near contact. Normal = normalise(grad dB - grad dA), pointing from B to A.

Methods (which cells get tested)
--------------------------------
* ``brute``        every cell of A's grid, every frame.
* ``hierarchical`` blocks of BxBxB cells are tested first with the same
                   Lipschitz bounds at block scale; only surviving blocks are
                   refined to cells.
* ``tracked``      the equal-distance surface found last frame (cells with
                   gap <= track margin) is followed: only cells within
                   ``track_radius`` of last frame's surface cells are tested.
                   Pairs with no tracked surface get a hierarchical search
                   every frame (this seeds approaching bodies); pairs with one
                   are re-searched every ``reseed_every`` frames (0 = never) to
                   catch new, disconnected contact regions.

Fixes relative to the 2013 code: B is always sampled in B's frame, depth is
dA + dB (dB alone is about half of it), one criterion on every backend, a
symmetric tracking window, and periodic re-seeding.
"""
from __future__ import annotations

import math

import numpy as np
import warp as wp

from .shapes import SdfGrid

BIG = 1.0e30


# ---------------------------------------------------------------------------
# Data passed to kernels
# ---------------------------------------------------------------------------
@wp.struct
class Atlas:
    data: wp.array(dtype=float)
    offsets: wp.array(dtype=int)
    resolutions: wp.array(dtype=wp.vec3i)
    origins: wp.array(dtype=wp.vec3)
    cells: wp.array(dtype=float)
    body_grid: wp.array(dtype=int)


@wp.struct
class Output:
    eps: float            # report contacts with gap <= eps
    track_eps: float      # remember surface cells with gap <= track_eps (>= eps)
    capacity: int
    count: wp.array(dtype=int)
    pair: wp.array(dtype=int)
    point: wp.array(dtype=wp.vec3)
    normal: wp.array(dtype=wp.vec3)
    gap: wp.array(dtype=float)
    pair_count: wp.array(dtype=int)
    pair_min_gap: wp.array(dtype=float)
    # tracked surface cells, ping-pong by frame parity: [parity * track_cap + slot]
    track_cap: int
    track_list: wp.array(dtype=wp.vec4i)
    track_count: wp.array(dtype=int)      # [2]
    pair_track: wp.array(dtype=int)       # [2 * n_pairs] tracked cells per pair, by parity
    n_pairs: int
    frame: wp.array(dtype=int)            # [1]
    # cell visit stamps for de-duplication: [pid * stride + linear cell]
    stamp: wp.array(dtype=int)
    stride: int
    use_stamp: int
    work: wp.array(dtype=int)             # [1] cells tested this frame
    count_work: int


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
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
def sample_grid(at: Atlas, g: int, p: wp.vec3):
    return grid_sample(at.data, at.offsets[g], at.resolutions[g], at.origins[g], at.cells[g], p)


@wp.func
def grad_pair(at: Atlas, ga: int, gb: int, a_to_b: wp.transform, p: wp.vec3, step: float):
    """Central-difference gradient of (dB - dA), in A's local frame."""
    g = wp.vec3(0.0, 0.0, 0.0)
    for ax in range(3):
        e = wp.vec3(0.0, 0.0, 0.0)
        e[ax] = step
        pp = p + e
        pm = p - e
        fp = sample_grid(at, gb, wp.transform_point(a_to_b, pp)) - sample_grid(at, ga, pp)
        fm = sample_grid(at, gb, wp.transform_point(a_to_b, pm)) - sample_grid(at, ga, pm)
        g[ax] = (fp - fm) / (2.0 * step)
    return g


# ---------------------------------------------------------------------------
# Pair helpers
# ---------------------------------------------------------------------------
@wp.func
def pair_frames(at: Atlas, pairs: wp.array(dtype=wp.vec2i), poses: wp.array(dtype=wp.transform), pid: int):
    pr = pairs[pid]
    xa = poses[pr[0]]
    a_to_b = wp.transform_multiply(wp.transform_inverse(poses[pr[1]]), xa)
    return xa, a_to_b


@wp.func
def claim_cell(o: Output, pid: int, res_a: wp.vec3i, i: int, j: int, k: int):
    """True the first time a cell is visited this frame (when de-duplication is on)."""
    if o.use_stamp == 0:
        return True
    idx = pid * o.stride + (i * res_a[1] + j) * res_a[2] + k
    tag = o.frame[0] + 1
    old = wp.atomic_exch(o.stamp, idx, tag)
    return old != tag


@wp.func
def test_cell(
    at: Atlas, o: Output, pid: int, ga: int, gb: int, xa: wp.transform, a_to_b: wp.transform,
    i: int, j: int, k: int,
):
    """The shared cell test. Returns 1 if a surface cell within track_eps was found."""
    if o.count_work != 0:
        wp.atomic_add(o.work, 0, 1)
    h = at.cells[ga]
    r = 0.8660254 * h  # half cell diagonal
    corner0 = at.origins[ga] + h * wp.vec3(float(i), float(j), float(k))
    c = corner0 + wp.vec3(0.5 * h, 0.5 * h, 0.5 * h)

    da = sample_grid(at, ga, c)
    db = sample_grid(at, gb, wp.transform_point(a_to_b, c))

    # Lipschitz culling from a single sample.
    if da + db > o.track_eps + 2.0 * r:
        return 0
    if wp.abs(wp.abs(da) - wp.abs(db)) > 2.0 * r:
        return 0
    # Same-sign filter: mixed-sign equal-distance sheets are inside one body only.
    if da * db < 0.0 and (wp.abs(da) > r or wp.abs(db) > r):
        return 0

    # Corner sign-change test on f = |dA| - |dB|.
    npos = int(0)
    nneg = int(0)
    for corner in range(8):
        off = wp.vec3(float(corner & 1), float((corner >> 1) & 1), float((corner >> 2) & 1)) * h
        pc = corner0 + off
        fa = sample_grid(at, ga, pc)
        fb = sample_grid(at, gb, wp.transform_point(a_to_b, pc))
        if wp.abs(fa) - wp.abs(fb) >= 0.0:
            npos += 1
        else:
            nneg += 1
    if npos == 0 or nneg == 0:
        return 0

    # One Newton step onto dA - dB = 0, staying inside the cell.
    g = grad_pair(at, ga, gb, a_to_b, c, 0.5 * h)  # grad(dB - dA)
    gg = wp.dot(g, g)
    p = c
    if gg > 1.0e-12:
        p = c + (da - db) / gg * g
        d = p - c
        dl = wp.length(d)
        if dl > r:
            p = c + d * (r / dl)

    da = sample_grid(at, ga, p)
    db = sample_grid(at, gb, wp.transform_point(a_to_b, p))
    gap = da + db
    if gap > o.track_eps:
        return 0

    # Remember this surface cell for next frame's tracking.
    parity = o.frame[0] % 2
    ts = wp.atomic_add(o.track_count, parity, 1)
    if ts < o.track_cap:
        o.track_list[parity * o.track_cap + ts] = wp.vec4i(pid, i, j, k)
        wp.atomic_add(o.pair_track, parity * o.n_pairs + pid, 1)

    if gap > o.eps:
        return 1

    n_local = wp.vec3(0.0, 0.0, 0.0)
    if gg > 1.0e-12:
        n_local = g / wp.sqrt(gg)
    slot = wp.atomic_add(o.count, 0, 1)
    if slot < o.capacity:
        o.pair[slot] = pid
        o.point[slot] = wp.transform_point(xa, p)
        o.normal[slot] = wp.transform_vector(xa, n_local)
        o.gap[slot] = gap
    wp.atomic_add(o.pair_count, pid, 1)
    wp.atomic_min(o.pair_min_gap, pid, gap)
    return 1


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------
@wp.kernel
def begin_frame(o: Output):
    # Reset this frame's tracking list (the other parity holds last frame's).
    o.track_count[o.frame[0] % 2] = 0
    o.count[0] = 0
    o.work[0] = 0


@wp.kernel
def clear_pair_track(o: Output):
    pid = wp.tid()
    o.pair_track[(o.frame[0] % 2) * o.n_pairs + pid] = 0


@wp.kernel
def end_frame(o: Output):
    o.frame[0] = o.frame[0] + 1


@wp.kernel
def brute_cells(at: Atlas, pairs: wp.array(dtype=wp.vec2i), poses: wp.array(dtype=wp.transform), o: Output):
    pid, i, j, k = wp.tid()
    pr = pairs[pid]
    ga = at.body_grid[pr[0]]
    gb = at.body_grid[pr[1]]
    res_a = at.resolutions[ga]
    if i >= res_a[0] - 1 or j >= res_a[1] - 1 or k >= res_a[2] - 1:
        return
    xa, a_to_b = pair_frames(at, pairs, poses, pid)
    test_cell(at, o, pid, ga, gb, xa, a_to_b, i, j, k)


@wp.kernel
def coarse_blocks(
    at: Atlas, pairs: wp.array(dtype=wp.vec2i), poses: wp.array(dtype=wp.transform), o: Output,
    block: int, reseed_every: int,
    block_count: wp.array(dtype=int), block_list: wp.array(dtype=wp.vec4i), block_cap: int,
):
    """Cull BxBxB blocks with the cell test's Lipschitz bounds at block scale."""
    pid, bi, bj, bk = wp.tid()
    f = o.frame[0]
    if reseed_every >= 0:
        # Tracking mode. A pair with no tracked surface is searched every frame
        # (that is how approaching bodies get seeded); a pair that has one is
        # re-searched only every reseed_every frames (0 = never) to catch new,
        # disconnected contact regions.
        prev_tracked = o.pair_track[((f + 1) % 2) * o.n_pairs + pid]
        if f > 0 and prev_tracked > 0:
            if reseed_every == 0:
                return
            if f % reseed_every != 0:
                return
    pr = pairs[pid]
    ga = at.body_grid[pr[0]]
    gb = at.body_grid[pr[1]]
    res_a = at.resolutions[ga]
    i0 = bi * block
    j0 = bj * block
    k0 = bk * block
    if i0 >= res_a[0] - 1 or j0 >= res_a[1] - 1 or k0 >= res_a[2] - 1:
        return
    xa, a_to_b = pair_frames(at, pairs, poses, pid)
    h = at.cells[ga]
    size = float(block) * h
    rb = 0.8660254 * size
    c = at.origins[ga] + h * wp.vec3(float(i0), float(j0), float(k0)) + wp.vec3(0.5 * size, 0.5 * size, 0.5 * size)
    da = sample_grid(at, ga, c)
    db = sample_grid(at, gb, wp.transform_point(a_to_b, c))
    if da + db > o.track_eps + 2.0 * rb:
        return
    if wp.abs(wp.abs(da) - wp.abs(db)) > 2.0 * rb:
        return
    s = wp.atomic_add(block_count, 0, 1)
    if s < block_cap:
        block_list[s] = wp.vec4i(pid, i0, j0, k0)


@wp.kernel
def reset_count(c: wp.array(dtype=int)):
    c[0] = 0


@wp.kernel
def fine_blocks(
    at: Atlas, pairs: wp.array(dtype=wp.vec2i), poses: wp.array(dtype=wp.transform), o: Output,
    block: int, block_count: wp.array(dtype=int), block_list: wp.array(dtype=wp.vec4i), block_cap: int,
):
    t, local = wp.tid()
    if t >= wp.min(block_count[0], block_cap):
        return
    b = block_list[t]
    pid = b[0]
    i = b[1] + local / (block * block)
    j = b[2] + (local / block) % block
    k = b[3] + local % block
    pr = pairs[pid]
    ga = at.body_grid[pr[0]]
    gb = at.body_grid[pr[1]]
    res_a = at.resolutions[ga]
    if i >= res_a[0] - 1 or j >= res_a[1] - 1 or k >= res_a[2] - 1:
        return
    if not claim_cell(o, pid, res_a, i, j, k):
        return
    xa, a_to_b = pair_frames(at, pairs, poses, pid)
    test_cell(at, o, pid, ga, gb, xa, a_to_b, i, j, k)


@wp.kernel
def tracked_cells(
    at: Atlas, pairs: wp.array(dtype=wp.vec2i), poses: wp.array(dtype=wp.transform), o: Output, radius: int,
):
    """Test the neighbourhood of every surface cell found last frame."""
    t, local = wp.tid()
    prev = (o.frame[0] + 1) % 2
    n_prev = wp.min(o.track_count[prev], o.track_cap)
    if t >= n_prev:
        return
    cell = o.track_list[prev * o.track_cap + t]
    w = 2 * radius + 1
    pid = cell[0]
    i = cell[1] + local / (w * w) - radius
    j = cell[2] + (local / w) % w - radius
    k = cell[3] + local % w - radius
    pr = pairs[pid]
    ga = at.body_grid[pr[0]]
    gb = at.body_grid[pr[1]]
    res_a = at.resolutions[ga]
    if i < 0 or j < 0 or k < 0 or i >= res_a[0] - 1 or j >= res_a[1] - 1 or k >= res_a[2] - 1:
        return
    if not claim_cell(o, pid, res_a, i, j, k):
        return
    xa, a_to_b = pair_frames(at, pairs, poses, pid)
    test_cell(at, o, pid, ga, gb, xa, a_to_b, i, j, k)


# ---------------------------------------------------------------------------
# Host-side setup (runs once)
# ---------------------------------------------------------------------------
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


METHODS = ("brute", "hierarchical", "tracked")


class Detector:
    """Owns the device-resident pair list, tracking state and result buffers.

    `run()` launches work only; it never copies to or from the host.
    `results()` reads back and is meant for tests and debugging, outside timed loops.
    """

    def __init__(
        self, atlas: GridAtlas, body_grid, pairs, eps: float, *, method: str = "brute",
        capacity: int = 1 << 16, block: int = 4, track_radius: int = 2, reseed_every: int = 8,
        track_margin: float | None = None, track_capacity: int | None = None, count_work: bool = False,
    ):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        dev = atlas.device
        self.atlas = atlas
        self.method = method
        self.block = int(block)
        self.track_radius = int(track_radius)
        self.reseed_every = int(reseed_every)
        self.capacity = int(capacity)
        pairs = np.asarray(pairs, dtype=np.int32).reshape(-1, 2)
        self.n_pairs = pairs.shape[0]
        self.pairs = wp.array(pairs, dtype=wp.vec2i, device=dev)

        at = Atlas()
        at.data, at.offsets, at.resolutions = atlas.data, atlas.offsets, atlas.resolutions
        at.origins, at.cells = atlas.origins, atlas.cells
        at.body_grid = wp.array(np.asarray(body_grid, dtype=np.int32), dtype=int, device=dev)
        self.at = at

        mx = atlas.max_cells
        if track_margin is None:
            track_margin = 2.0 * max(g.cell for g in atlas.grids)
        o = Output()
        o.eps = float(eps)
        o.track_eps = float(eps) + float(track_margin)
        o.capacity = self.capacity
        o.count = wp.zeros(1, dtype=int, device=dev)
        o.pair = wp.zeros(self.capacity, dtype=int, device=dev)
        o.point = wp.zeros(self.capacity, dtype=wp.vec3, device=dev)
        o.normal = wp.zeros(self.capacity, dtype=wp.vec3, device=dev)
        o.gap = wp.zeros(self.capacity, dtype=float, device=dev)
        o.pair_count = wp.zeros(self.n_pairs, dtype=int, device=dev)
        o.pair_min_gap = wp.full(self.n_pairs, BIG, dtype=float, device=dev)
        if track_capacity is None:
            track_capacity = 2048 * self.n_pairs  # surface cells kept for tracking
        o.track_cap = int(track_capacity)
        o.track_list = wp.zeros(2 * o.track_cap, dtype=wp.vec4i, device=dev)
        o.track_count = wp.zeros(2, dtype=int, device=dev)
        o.pair_track = wp.zeros(2 * self.n_pairs, dtype=int, device=dev)
        o.n_pairs = self.n_pairs
        o.frame = wp.zeros(1, dtype=int, device=dev)
        o.use_stamp = 1 if method == "tracked" else 0
        o.stride = (mx[0] + 1) * (mx[1] + 1) * (mx[2] + 1)
        o.stamp = wp.zeros(self.n_pairs * o.stride if o.use_stamp else 1, dtype=int, device=dev)
        o.work = wp.zeros(1, dtype=int, device=dev)
        o.count_work = 1 if count_work else 0
        self.out = o

        nb = tuple(int(math.ceil(m / self.block)) for m in mx)
        self.n_blocks = nb
        self.block_cap = self.n_pairs * nb[0] * nb[1] * nb[2]
        self.block_count = wp.zeros(1, dtype=int, device=dev)
        self.block_list = wp.zeros(max(1, self.block_cap), dtype=wp.vec4i, device=dev)

    # -- per-frame --------------------------------------------------------------
    def run(self, poses: wp.array):
        """Detect for the current poses, entirely on the device."""
        a, o, dev = self.atlas, self.out, self.atlas.device
        wp.launch(begin_frame, dim=1, inputs=[o], device=dev)
        wp.launch(clear_pair_track, dim=self.n_pairs, inputs=[o], device=dev)
        o.pair_count.zero_()
        o.pair_min_gap.fill_(BIG)
        if self.method == "brute":
            mx = a.max_cells
            wp.launch(brute_cells, dim=(self.n_pairs, mx[0], mx[1], mx[2]),
                      inputs=[self.at, self.pairs, poses, o], device=dev)
        else:
            if self.method == "tracked":
                w = 2 * self.track_radius + 1
                wp.launch(tracked_cells, dim=(o.track_cap, w * w * w),
                          inputs=[self.at, self.pairs, poses, o, self.track_radius], device=dev)
            reseed = -1 if self.method == "hierarchical" else self.reseed_every
            wp.launch(reset_count, dim=1, inputs=[self.block_count], device=dev)
            nb = self.n_blocks
            wp.launch(coarse_blocks, dim=(self.n_pairs, nb[0], nb[1], nb[2]),
                      inputs=[self.at, self.pairs, poses, o, self.block, reseed,
                              self.block_count, self.block_list, self.block_cap], device=dev)
            wp.launch(fine_blocks, dim=(self.block_cap, self.block ** 3),
                      inputs=[self.at, self.pairs, poses, o, self.block,
                              self.block_count, self.block_list, self.block_cap], device=dev)
        wp.launch(end_frame, dim=1, inputs=[o], device=dev)

    def buffers(self) -> dict:
        """Device-side result arrays (no copy). Used by ContactReducer and benchmarks."""
        o = self.out
        return {"count": o.count, "pair": o.pair, "point": o.point, "normal": o.normal, "gap": o.gap,
                "capacity": self.capacity, "n_pairs": self.n_pairs}

    # -- host read-back (debug / tests / visualisation only) ---------------------
    def results(self) -> dict:
        o = self.out
        n = int(o.count.numpy()[0])
        m = min(n, self.capacity)
        f = int(o.frame.numpy()[0]) - 1  # frame just finished
        tc = o.track_count.numpy().copy()
        par = f % 2
        nt = min(int(tc[par]), o.track_cap)
        tl = o.track_list.numpy()[par * o.track_cap: par * o.track_cap + nt].copy()
        return {
            "count": n,
            "overflow": n > self.capacity,
            "pair": o.pair.numpy()[:m].copy(),
            "point": o.point.numpy()[:m].copy(),
            "normal": o.normal.numpy()[:m].copy(),
            "gap": o.gap.numpy()[:m].copy(),
            "pair_count": o.pair_count.numpy().copy(),
            "pair_min_gap": o.pair_min_gap.numpy().copy(),
            "track_cells": tl,
            "track_overflow": int(tc[par]) > o.track_cap,
            "work": int(o.work.numpy()[0]),
            "frame": f,
        }

    def visited_cells(self, pid: int = 0) -> np.ndarray:
        """Cells tested last frame for one pair (tracked method only), as (i, j, k)."""
        o = self.out
        if not o.use_stamp:
            raise ValueError("visited cells are only recorded by the tracked method")
        tag = int(o.frame.numpy()[0])  # == last frame + 1
        st = o.stamp.numpy()[pid * o.stride:(pid + 1) * o.stride]
        ga = int(self.at.body_grid.numpy()[int(self.pairs.numpy()[pid][0])])
        res = self.atlas.grids[ga].res
        lin = np.nonzero(st == tag)[0]
        i = lin // (res[1] * res[2])
        j = (lin // res[2]) % res[1]
        k = lin % res[2]
        return np.stack([i, j, k], axis=1)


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
