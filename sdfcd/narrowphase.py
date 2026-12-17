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
* ``points``       contact-point tracking. A pair is searched (hierarchically)
                   only when B may have moved more than the tracking margin
                   relative to A since its last search; the search keeps every
                   surface point within eps + margin. In between, last frame's
                   refined points are reused, and a point is re-refined only
                   once B has moved past it by more than ``point_tol`` (one
                   Newton step from the cell's search-time surface point back
                   onto dA = dB, then ``point_refine`` descent iterations). Points still farther
                   than eps + 2r plus the motion cost nothing.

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
    track_eps: float      # mark blocks holding surface with gap <= track_eps (>= eps)
    refine_below: float   # refine only candidates whose raw gap is below this
    fine_eps: float       # sub-blocks whose gap stays above this are tested as one 2h cell (<0: off)
    fine_scale: int       # 2: test every surviving sub-block as one 2h cell (refinement recovers the gap)
    refine: int           # gap-refinement iterations along the surface
    depth_mode: int       # 1: correct penetration depth to the deepest surface point
    depth_iters: int      # descent iterations for that correction
    capacity: int
    count: wp.array(dtype=int)
    cand_count: wp.array(dtype=int)       # [1] surface candidates found by the search this frame
    cand: wp.array(dtype=wp.vec4i)        # (pid, i, j, k)
    cand_p: wp.array(dtype=wp.vec3)       # projected surface point, A's frame
    cand_gap: wp.array(dtype=float)       # dA + dB there, before refinement
    cand_dir: wp.array(dtype=int)         # quantised contact normal (0..26), for binning
    normal_bins: int                      # 1: bins also split by normal direction
    # early reduction: keep the shallowest candidate per (pair, spatial bin)
    # before the finishing pass, so refinement and depth run on few points
    slots: int                            # 0: off
    inv_bin: float
    slot_gap: wp.array(dtype=float)
    slot_idx: wp.array(dtype=int)
    kept_count: wp.array(dtype=int)
    kept: wp.array(dtype=int)
    pair: wp.array(dtype=int)
    point: wp.array(dtype=wp.vec3)
    normal: wp.array(dtype=wp.vec3)
    gap: wp.array(dtype=float)
    pair_count: wp.array(dtype=int)
    pair_min_gap: wp.array(dtype=float)
    n_pairs: int
    frame: wp.array(dtype=int)            # [1]
    # blocks
    block: int
    nb: wp.vec3i                          # blocks per axis (max over grids)
    nblk: int                             # nb[0] * nb[1] * nb[2]
    block_cap: int
    block_count: wp.array(dtype=int)      # [1] blocks queued for the fine pass this frame
    block_list: wp.array(dtype=wp.vec4i)  # (pid, i0, j0, k0)
    sub_cap: int
    sub_count: wp.array(dtype=int)        # [1] 2x2x2 sub-blocks that survived the cull
    sub_list: wp.array(dtype=wp.vec4i)    # (pid, i0, j0, k0)
    # block tracking (tracked method only)
    use_track: int
    bstamp: wp.array(dtype=int)           # [pid * nblk + b] == frame+1: queued this frame
    bmark: wp.array(dtype=int)            # [pid * nblk + b] == frame+1: holds surface this frame
    active_cap: int
    active_list: wp.array(dtype=wp.vec2i)  # [parity * active_cap + slot] = (pid, b)
    active_count: wp.array(dtype=int)      # [2]
    pair_track: wp.array(dtype=int)        # [2 * n_pairs] active blocks per pair, by parity
    pair_box: wp.array(dtype=wp.vec3)      # [2 * n_pairs] B's grid box in A's frame (lo, hi), grown by track_eps
    work: wp.array(dtype=int)              # [1] cells tested this frame
    count_work: int
    # contact-point tracking (points method only)
    use_points: int
    pt_tol: float                          # re-refine a point once B has moved this far past it
    pt_refine: int                         # refinement iterations when re-refining a tracked point
    pt_cap: int
    pt_count: wp.array(dtype=int)          # [2] points per parity
    pt_cell: wp.array(dtype=wp.vec4i)      # [parity * pt_cap + s] (pid, i, j, k), fixed at search time
    pt_anchor: wp.array(dtype=wp.vec3)     # the cell's surface point at search time (A's frame)
    pt_p: wp.array(dtype=wp.vec3)          # refined equal-distance point (A's frame)
    pt_raw: wp.array(dtype=float)          # dA + dB at pt_p (before depth correction)
    pt_out_p: wp.array(dtype=wp.vec3)      # finished contact (A's frame)
    pt_out_n: wp.array(dtype=wp.vec3)
    pt_out_g: wp.array(dtype=float)
    pt_acc: wp.array(dtype=float)          # B's motion past the point since its last refinement
    pt_search: wp.array(dtype=int)         # [n_pairs] 1: pair re-searched this frame
    pt_ref: wp.array(dtype=wp.transform)   # [n_pairs] A-to-B pose at the pair's last search
    pt_ref_frame: wp.array(dtype=int)      # [n_pairs] frame of that search
    pt_prev: wp.array(dtype=wp.transform)  # [n_pairs] A-to-B pose last frame
    pt_now: wp.array(dtype=wp.transform)   # [n_pairs] A-to-B pose this frame
    pt_margin: float                       # re-search once B may have moved this far (= track margin)
    pt_reseed: int                         # also re-search every this many frames (0: never)
    pt_stats: wp.array(dtype=int)          # [4] totals: pair searches, points refined, points skipped, frames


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
def grad_grid(at: Atlas, g: int, p: wp.vec3, step: float):
    """Central-difference gradient of one SDF, in its own frame."""
    gr = wp.vec3(0.0, 0.0, 0.0)
    for ax in range(3):
        e = wp.vec3(0.0, 0.0, 0.0)
        e[ax] = step
        gr[ax] = (sample_grid(at, g, p + e) - sample_grid(at, g, p - e)) / (2.0 * step)
    return gr


@wp.func
def sample_b(at: Atlas, gb: int, a_to_b: wp.transform, p: wp.vec3):
    """dB at a point given in A's frame."""
    return sample_grid(at, gb, wp.transform_point(a_to_b, p))


@wp.func
def grad_b(at: Atlas, gb: int, a_to_b: wp.transform, p: wp.vec3, step: float):
    """Gradient of dB at a point given in A's frame, expressed in A's frame."""
    gl = grad_grid(at, gb, wp.transform_point(a_to_b, p), step)
    return wp.transform_vector(wp.transform_inverse(a_to_b), gl)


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
def block_index(o: Output, bi: int, bj: int, bk: int):
    return (bi * o.nb[1] + bj) * o.nb[2] + bk


@wp.func
def queue_block(o: Output, pid: int, bi: int, bj: int, bk: int):
    """Append a block to this frame's fine-pass list (once per frame when tracking)."""
    if o.use_track != 0:
        tag = o.frame[0] + 1
        if wp.atomic_exch(o.bstamp, pid * o.nblk + block_index(o, bi, bj, bk), tag) == tag:
            return
    s = wp.atomic_add(o.block_count, 0, 1)
    if s < o.block_cap:
        o.block_list[s] = wp.vec4i(pid, bi * o.block, bj * o.block, bk * o.block)


@wp.func
def mark_surface_block(o: Output, pid: int, i: int, j: int, k: int):
    """Remember the block of a surface cell for next frame's tracking."""
    b = block_index(o, i / o.block, j / o.block, k / o.block)
    tag = o.frame[0] + 1
    if wp.atomic_exch(o.bmark, pid * o.nblk + b, tag) == tag:
        return
    parity = o.frame[0] % 2
    s = wp.atomic_add(o.active_count, parity, 1)
    if s < o.active_cap:
        o.active_list[parity * o.active_cap + s] = wp.vec2i(pid, b)
        wp.atomic_add(o.pair_track, parity * o.n_pairs + pid, 1)


# ---------------------------------------------------------------------------
# Surface refinement and depth
# ---------------------------------------------------------------------------
@wp.func
def refine_gap(at: Atlas, ga: int, gb: int, a_to_b: wp.transform, p0: wp.vec3, c: wp.vec3,
               reach: float, h: float, iters: int):
    """Slide along dA = dB to lower dA + dB (projected descent with step halving).

    Separated bodies: converges to the midpoint of the closest pair of points, so
    the gap is the true distance instead of the value at the cell's own point.
    The point stays within `reach` of the cell centre.
    """
    p = p0
    da = sample_grid(at, ga, p)
    db = sample_b(at, gb, a_to_b, p)
    g = da + db
    s = 0.5 * h
    for _it in range(iters):
        ga_ = grad_grid(at, ga, p, 0.5 * h)
        gb_ = grad_b(at, gb, a_to_b, p, 0.5 * h)
        n = gb_ - ga_
        nn = wp.dot(n, n)
        if nn < 1.0e-12:
            break
        t = ga_ + gb_
        t = t - (wp.dot(t, n) / nn) * n
        tl = wp.length(t)
        if tl < 1.0e-6:
            break
        q = p - (s / tl) * t
        # back onto dA = dB along n
        fq = sample_grid(at, ga, q) - sample_b(at, gb, a_to_b, q)
        q = q + (fq / nn) * n
        if wp.length(q - c) > reach:
            s = 0.5 * s
            continue
        qa = sample_grid(at, ga, q)
        qb = sample_b(at, gb, a_to_b, q)
        if qa + qb < g:
            p = q
            da = qa
            db = qb
            g = qa + qb
        else:
            s = 0.5 * s
    return p, g


@wp.func
def onto_a(at: Atlas, ga: int, q: wp.vec3, h: float):
    """Project a point onto A's surface (two Newton steps with fresh gradients)."""
    for _k in range(2):
        n = grad_grid(at, ga, q, 0.5 * h)
        q = q - sample_grid(at, ga, q) * n / wp.max(wp.dot(n, n), 1.0e-12)
    return q


@wp.func
def onto_b(at: Atlas, gb: int, a_to_b: wp.transform, q: wp.vec3, h: float):
    """Project a point (A's frame) onto B's surface."""
    for _k in range(2):
        n = grad_b(at, gb, a_to_b, q, 0.5 * h)
        q = q - sample_b(at, gb, a_to_b, q) * n / wp.max(wp.dot(n, n), 1.0e-12)
    return q


@wp.func
def deepest_on_a(at: Atlas, ga: int, gb: int, a_to_b: wp.transform, p0: wp.vec3, h: float, iters: int):
    """min of dB over the solid A, from p0 (inside both): the deepest point of A inside B.

    Projected descent: step down grad dB; if the step leaves A, project back
    onto A's surface (from outside, where the SDF is an exact distance, so the
    projection lands on the closest surface point, edges and corners included).
    """
    q = p0
    best = sample_b(at, gb, a_to_b, q)
    s = 0.5 * h
    for _it in range(iters):
        t = wp.normalize(grad_b(at, gb, a_to_b, q, 0.5 * h))
        r = q - s * t
        if sample_grid(at, ga, r) > 0.0:
            r = onto_a(at, ga, r, h)
        v = sample_b(at, gb, a_to_b, r)
        if v < best and sample_grid(at, ga, r) < 0.05 * h:
            q = r
            best = v
            s = 1.5 * s
        else:
            s = 0.5 * s
    return best, q


@wp.func
def deepest_on_b(at: Atlas, ga: int, gb: int, a_to_b: wp.transform, p0: wp.vec3, h: float, iters: int):
    """min of dA over the solid B (points in A's frame): the deepest point of B inside A."""
    q = p0
    best = sample_grid(at, ga, q)
    s = 0.5 * h
    for _it in range(iters):
        t = wp.normalize(grad_grid(at, ga, q, 0.5 * h))
        r = q - s * t
        if sample_b(at, gb, a_to_b, r) > 0.0:
            r = onto_b(at, gb, a_to_b, r, h)
        v = sample_grid(at, ga, r)
        if v < best and sample_b(at, gb, a_to_b, r) < 0.05 * h:
            q = r
            best = v
            s = 1.5 * s
        else:
            s = 0.5 * s
    return best, q


# ---------------------------------------------------------------------------
# The shared cell test
# ---------------------------------------------------------------------------
@wp.func
def test_cell(
    at: Atlas, o: Output, pid: int, ga: int, gb: int, xa: wp.transform, a_to_b: wp.transform,
    i: int, j: int, k: int, scale: int,
):
    """Returns 1 if the cell holds a candidate surface point (finished by finish_candidates).

    ``scale`` 2 tests the 2x2x2 sub-block at (i, j, k) as one cell of twice the size
    (used away from contact, where full resolution is not needed).
    """
    if o.count_work != 0:
        wp.atomic_add(o.work, 0, 1)
    h = at.cells[ga] * float(scale)
    r = 0.8660254 * h  # half cell diagonal
    corner0 = at.origins[ga] + at.cells[ga] * wp.vec3(float(i), float(j), float(k))
    c = corner0 + wp.vec3(0.5 * h, 0.5 * h, 0.5 * h)

    da = sample_grid(at, ga, c)
    db = sample_b(at, gb, a_to_b, c)

    # Lipschitz culling from a single sample.
    if da + db > o.track_eps + 2.0 * r:
        return 0
    if wp.abs(da - db) > 2.0 * r:
        return 0

    # Newton step onto dA = dB (the same-sign sheet of |dA| = |dB|). The cell
    # owns the surface point its centre projects to, so each patch of surface
    # is reported by the cells containing those projections and no corner
    # sign test is needed.
    gA = grad_grid(at, ga, c, 0.5 * h)
    gB = grad_b(at, gb, a_to_b, c, 0.5 * h)
    n = gB - gA
    nn = wp.dot(n, n)
    if nn < 1.0e-12:
        return 0
    p = c + ((da - db) / nn) * n
    d = p - corner0
    if d[0] < 0.0 or d[1] < 0.0 or d[2] < 0.0 or d[0] >= h or d[1] >= h or d[2] >= h:
        return 0
    pa = sample_grid(at, ga, p)
    pb = sample_b(at, gb, a_to_b, p)
    if pa * pb < 0.0:
        # Mixed signs: the rim of an overlap, not a contact now. The points
        # method still tracks it because the rim moves out as the overlap
        # deepens; it is ranked last (top of the band) when bins pick one point.
        if o.use_points == 0:
            return 0
        pa = o.track_eps + 2.0 * r
        pb = 0.0
    gap = pa + pb
    if gap > o.track_eps + 2.0 * r:
        return 0

    # Hand the candidate to the finishing pass (refinement, depth, output).
    # Keeping that work out of this function keeps the three search kernels
    # small, which matters for CUDA compile time and for warp divergence.
    if o.use_track != 0:
        mark_surface_block(o, pid, i, j, k)
    # The points method keeps the whole tracking band: those points are watched
    # (cheaply) until motion brings them into range.
    lim = o.eps
    if o.use_points != 0:
        lim = o.track_eps
    if gap > lim + 2.0 * r:
        return 0
    slot = wp.atomic_add(o.cand_count, 0, 1)
    if slot < o.capacity:
        o.cand[slot] = wp.vec4i(pid, i, j, k)
        o.cand_p[slot] = p
        o.cand_gap[slot] = gap
        # 27 direction classes from the sign pattern of the normal (B to A).
        u = n / wp.sqrt(nn)
        dx = 0
        dy = 0
        dz = 0
        if u[0] > 0.38:
            dx = 1
        elif u[0] < -0.38:
            dx = 2
        if u[1] > 0.38:
            dy = 1
        elif u[1] < -0.38:
            dy = 2
        if u[2] > 0.38:
            dz = 1
        elif u[2] < -0.38:
            dz = 2
        o.cand_dir[slot] = dx * 9 + dy * 3 + dz
    return 1


@wp.func
def surface_depth(at: Atlas, ga: int, gb: int, a_to_b: wp.transform, p: wp.vec3, gap: float, nl: wp.vec3,
                  h: float, iters: int):
    """True-depth correction for an overlapping contact (point, normal, gap in A's frame).

    The equal-distance surface measures the overlap along |dA| = |dB|; at
    edges and corners that is shallower than the translational depth. Use the
    deepest surface point of either body inside the other, and the other
    body's outward normal there (pointing from B to A). The contact point
    moves to the middle of that overlap.
    """
    dsa, qa = deepest_on_a(at, ga, gb, a_to_b, p, h, iters)
    dsb, qb = deepest_on_b(at, ga, gb, a_to_b, p, h, iters)
    if dsa < gap and dsa <= dsb:
        gap = dsa
        nl = wp.normalize(grad_b(at, gb, a_to_b, qa, 0.5 * h))
        p = qa - (0.5 * gap) * nl
    elif dsb < gap:
        gap = dsb
        nl = -wp.normalize(grad_grid(at, ga, qb, 0.5 * h))
        p = qb + (0.5 * gap) * nl
    return p, gap, nl


@wp.kernel
def finish_candidates(at: Atlas, pairs: wp.array(dtype=wp.vec2i), poses: wp.array(dtype=wp.transform),
                      o: Output, lanes: int, defer_depth: int):
    """Refine each candidate surface point, mark tracked blocks, correct depth, write contacts."""
    lane = wp.tid()
    total = wp.min(o.cand_count[0], o.capacity)
    if o.slots > 0:
        total = o.kept_count[0]
    for it in range(lane, total, lanes):
        t = it
        if o.slots > 0:
            t = o.kept[it]
        cd = o.cand[t]
        pid = cd[0]
        i = cd[1]
        j = cd[2]
        k = cd[3]
        p = o.cand_p[t]
        pr = pairs[pid]
        ga = at.body_grid[pr[0]]
        gb = at.body_grid[pr[1]]
        xa, a_to_b = pair_frames(at, pairs, poses, pid)
        h = at.cells[ga]
        # fine_scale 2: every candidate came from a 2h cell at (i, j, k).
        sc = float(o.fine_scale)
        r = 0.8660254 * h * sc
        c = at.origins[ga] + h * wp.vec3(float(i) + 0.5 * sc, float(j) + 0.5 * sc, float(k) + 0.5 * sc)
        gap = sample_grid(at, ga, p) + sample_b(at, gb, a_to_b, p)
        if o.refine > 0 and gap <= o.refine_below and (o.fine_eps < 0.0 or gap <= o.fine_eps + 2.0 * r):
            # Refinement only near contact (fine_eps): far candidates carry no force.
            p, gap = refine_gap(at, ga, gb, a_to_b, p, c, 2.0 * r, h, o.refine)
        if gap > o.eps:
            continue

        nl = wp.normalize(grad_b(at, gb, a_to_b, p, 0.5 * h) - grad_grid(at, ga, p, 0.5 * h))
        if gap < 0.0 and o.depth_mode != 0 and defer_depth == 0:
            p, gap, nl = surface_depth(at, ga, gb, a_to_b, p, gap, nl, h, o.depth_iters)
        slot = wp.atomic_add(o.count, 0, 1)
        if slot < o.capacity:
            o.pair[slot] = pid
            o.point[slot] = wp.transform_point(xa, p)
            o.normal[slot] = wp.transform_vector(xa, nl)
            o.gap[slot] = gap
        wp.atomic_add(o.pair_count, pid, 1)
        wp.atomic_min(o.pair_min_gap, pid, gap)


@wp.kernel
def depth_contacts(at: Atlas, pairs: wp.array(dtype=wp.vec2i), poses: wp.array(dtype=wp.transform),
                   iters: int, count: wp.array(dtype=int), cap: int, pair: wp.array(dtype=int),
                   point: wp.array(dtype=wp.vec3), normal: wp.array(dtype=wp.vec3), gap: wp.array(dtype=float),
                   pair_min_gap: wp.array(dtype=float)):
    """Deferred true-depth correction, applied to (already reduced) world-frame contacts."""
    t = wp.tid()
    if t >= wp.min(count[0], cap):
        return
    g = gap[t]
    if g >= 0.0:
        return
    pid = pair[t]
    pr = pairs[pid]
    ga = at.body_grid[pr[0]]
    gb = at.body_grid[pr[1]]
    xa, a_to_b = pair_frames(at, pairs, poses, pid)
    xi = wp.transform_inverse(xa)
    p = wp.transform_point(xi, point[t])
    nl = wp.transform_vector(xi, normal[t])
    p, g, nl = surface_depth(at, ga, gb, a_to_b, p, g, nl, at.cells[ga], iters)
    point[t] = wp.transform_point(xa, p)
    normal[t] = wp.transform_vector(xa, nl)
    gap[t] = g
    wp.atomic_min(pair_min_gap, pid, g)


@wp.kernel
def refine_selected(at: Atlas, pairs: wp.array(dtype=wp.vec2i), poses: wp.array(dtype=wp.transform),
                    refine: int, depth_iters: int, min_gap: float, clamp_near: int, count: wp.array(dtype=int), cap: int,
                    pair: wp.array(dtype=int),
                    point: wp.array(dtype=wp.vec3), normal: wp.array(dtype=wp.vec3), gap: wp.array(dtype=float),
                    pair_min_gap: wp.array(dtype=float)):
    """Finish already-selected world-frame contacts: gap refinement, normal, true depth.

    Lets a selector run on raw candidates so only the kept few (tens per pair
    instead of thousands) pay for refinement and depth correction.
    """
    t = wp.tid()
    if t >= wp.min(count[0], cap):
        return
    g0 = gap[t]
    if g0 < min_gap:
        return  # already finished before selection
    pid = pair[t]
    pr = pairs[pid]
    ga = at.body_grid[pr[0]]
    gb = at.body_grid[pr[1]]
    xa, a_to_b = pair_frames(at, pairs, poses, pid)
    xi = wp.transform_inverse(xa)
    h = at.cells[ga]
    r = 0.8660254 * h
    p = wp.transform_point(xi, point[t])
    g = sample_grid(at, ga, p) + sample_b(at, gb, a_to_b, p)
    if refine > 0:
        p, g = refine_gap(at, ga, gb, a_to_b, p, p, 2.0 * r, h, refine)
    if clamp_near != 0 and g0 >= 0.0:
        # Kept as a near contact when selected (its stiffness is a speculative one,
        # kh x a fixed area): don't let refinement turn it into a force-carrying
        # overlap, which gave 1e4 N spikes on the Panda pen.
        g = wp.max(g, 0.0)
    nl = wp.normalize(grad_b(at, gb, a_to_b, p, 0.5 * h) - grad_grid(at, ga, p, 0.5 * h))
    if g < 0.0 and depth_iters > 0:
        p, g, nl = surface_depth(at, ga, gb, a_to_b, p, g, nl, h, depth_iters)
    point[t] = wp.transform_point(xa, p)
    normal[t] = wp.transform_vector(xa, nl)
    gap[t] = g
    wp.atomic_min(pair_min_gap, pid, g)


@wp.func
def cand_bin(at: Atlas, pairs: wp.array(dtype=wp.vec2i), poses: wp.array(dtype=wp.transform), o: Output,
             t: int):
    pid = o.cand[t][0]
    xa = poses[pairs[pid][0]]
    w = wp.transform_point(xa, o.cand_p[t])
    q = wp.vec3i(int(wp.floor(w[0] * o.inv_bin)), int(wp.floor(w[1] * o.inv_bin)), int(wp.floor(w[2] * o.inv_bin)))
    h = q[0] * 73856093 ^ q[1] * 19349663 ^ q[2] * 83492791
    if o.normal_bins != 0:
        # Opposite thread flanks share a spatial bin; keep a contact for each.
        h = h ^ ((o.cand_dir[t] + 1) * 49979693)
    return pid * o.slots + ((h % o.slots) + o.slots) % o.slots


@wp.kernel
def early_clear(o: Output):
    s = wp.tid()
    o.slot_gap[s] = BIG
    o.slot_idx[s] = -1
    if s == 0:
        o.kept_count[0] = 0


@wp.kernel
def early_min(at: Atlas, pairs: wp.array(dtype=wp.vec2i), poses: wp.array(dtype=wp.transform), o: Output,
              lanes: int):
    lane = wp.tid()
    for t in range(lane, wp.min(o.cand_count[0], o.capacity), lanes):
        wp.atomic_min(o.slot_gap, cand_bin(at, pairs, poses, o, t), o.cand_gap[t])


@wp.kernel
def early_claim(at: Atlas, pairs: wp.array(dtype=wp.vec2i), poses: wp.array(dtype=wp.transform), o: Output,
                lanes: int):
    lane = wp.tid()
    for t in range(lane, wp.min(o.cand_count[0], o.capacity), lanes):
        s = cand_bin(at, pairs, poses, o, t)
        if o.cand_gap[t] == o.slot_gap[s]:
            wp.atomic_max(o.slot_idx, s, t)


@wp.kernel
def early_compact(o: Output):
    s = wp.tid()
    c = o.slot_idx[s]
    if c >= 0:
        o.kept[wp.atomic_add(o.kept_count, 0, 1)] = c


# ---------------------------------------------------------------------------
# Contact-point tracking (points method)
# ---------------------------------------------------------------------------
@wp.func
def pose_motion_bound(t0: wp.transform, t1: wp.transform, c: wp.vec3, ext: wp.vec3):
    """max over x in the box (centre c, half extents ext) of |t1(x) - t0(x)|."""
    dc = wp.length(wp.transform_point(t1, c) - wp.transform_point(t0, c))
    qr = wp.mul(wp.transform_get_rotation(t1), wp.quat_inverse(wp.transform_get_rotation(t0)))
    # |R1 - R0| (spectral) = 2 sin(theta / 2) = 2 |vector part of R1 R0^-1|
    rot = 2.0 * wp.sqrt(qr[0] * qr[0] + qr[1] * qr[1] + qr[2] * qr[2])
    return dc + rot * wp.length(ext)


@wp.kernel
def points_decide(at: Atlas, pairs: wp.array(dtype=wp.vec2i), poses: wp.array(dtype=wp.transform), o: Output):
    """Per pair: re-search only if B may have moved more than the tracking margin since the last search.

    The search kept every surface point with gap <= eps + margin. dB at a fixed
    point of A's frame changes by at most B's motion there, so while that motion
    stays below the margin no point can come within eps that the search did
    not already keep. The motion is bounded over the part of A's grid that B's
    grid box covers now.
    """
    pid = wp.tid()
    f = o.frame[0]
    xa, a_to_b = pair_frames(at, pairs, poses, pid)
    o.pt_now[pid] = a_to_b
    if f == 0:
        o.pt_prev[pid] = a_to_b
    ga = at.body_grid[pairs[pid][0]]
    ra = at.resolutions[ga]
    lo = wp.max(at.origins[ga], o.pair_box[2 * pid])
    hi = wp.min(at.origins[ga] + at.cells[ga] * wp.vec3(float(ra[0] - 1), float(ra[1] - 1), float(ra[2] - 1)),
                o.pair_box[2 * pid + 1])
    search = 0
    if f == 0:
        search = 1
    elif o.pt_reseed > 0 and f - o.pt_ref_frame[pid] >= o.pt_reseed:
        search = 1
    elif lo[0] <= hi[0] and lo[1] <= hi[1] and lo[2] <= hi[2]:
        if pose_motion_bound(o.pt_ref[pid], a_to_b, 0.5 * (lo + hi), 0.5 * (hi - lo)) > o.pt_margin:
            search = 1
    o.pt_search[pid] = search
    if search != 0:
        o.pt_ref[pid] = a_to_b
        o.pt_ref_frame[pid] = f
        wp.atomic_add(o.pt_stats, 0, 1)


@wp.kernel
def points_carry(o: Output, lanes: int):
    """This frame's point list: last frame's points of pairs not re-searched, then the new candidates."""
    lane = wp.tid()
    f = o.frame[0]
    cur = f % 2
    prev = (f + 1) % 2
    n_old = 0
    if f > 0:
        n_old = wp.min(o.pt_count[prev], o.pt_cap)
    n_new = wp.min(o.cand_count[0], o.capacity)
    if o.slots > 0:
        n_new = o.kept_count[0]
    for it in range(lane, n_old + n_new, lanes):
        if it < n_old:
            src = prev * o.pt_cap + it
            pid = o.pt_cell[src][0]
            if o.pt_search[pid] != 0:
                continue
            s = wp.atomic_add(o.pt_count, cur, 1)
            if s < o.pt_cap:
                d = cur * o.pt_cap + s
                o.pt_cell[d] = o.pt_cell[src]
                o.pt_anchor[d] = o.pt_anchor[src]
                o.pt_p[d] = o.pt_p[src]
                o.pt_raw[d] = o.pt_raw[src]
                o.pt_out_p[d] = o.pt_out_p[src]
                o.pt_out_n[d] = o.pt_out_n[src]
                o.pt_out_g[d] = o.pt_out_g[src]
                o.pt_acc[d] = o.pt_acc[src]
        else:
            t = it - n_old
            if o.slots > 0:
                t = o.kept[t]
            s = wp.atomic_add(o.pt_count, cur, 1)
            if s < o.pt_cap:
                d = cur * o.pt_cap + s
                o.pt_cell[d] = o.cand[t]
                o.pt_anchor[d] = o.cand_p[t]
                o.pt_p[d] = o.cand_p[t]
                o.pt_raw[d] = o.cand_gap[t]
                o.pt_acc[d] = -1.0  # new: always finish


@wp.kernel
def points_finish(at: Atlas, pairs: wp.array(dtype=wp.vec2i), poses: wp.array(dtype=wp.transform),
                  o: Output, lanes: int, defer_depth: int):
    """Finish each tracked point: re-refine only those B has moved past by more than pt_tol."""
    lane = wp.tid()
    cur = o.frame[0] % 2
    total = wp.min(o.pt_count[cur], o.pt_cap)
    for it in range(lane, total, lanes):
        d = cur * o.pt_cap + it
        cd = o.pt_cell[d]
        pid = cd[0]
        pr = pairs[pid]
        ga = at.body_grid[pr[0]]
        gb = at.body_grid[pr[1]]
        xa = poses[pr[0]]
        a_to_b = o.pt_now[pid]
        h = at.cells[ga]
        sc = float(o.fine_scale)
        r = 0.8660254 * h * sc
        p = o.pt_p[d]
        acc = o.pt_acc[d]
        fresh = acc < 0.0
        if not fresh:
            acc = acc + wp.length(wp.transform_point(a_to_b, p) - wp.transform_point(o.pt_prev[pid], p))
        redo = fresh or acc > o.pt_tol
        if redo and not fresh and o.pt_raw[d] - acc > o.eps + 2.0 * r:
            # Still out of range whatever the motion did: no work yet.
            redo = False
        if not redo:
            o.pt_acc[d] = acc
            wp.atomic_add(o.pt_stats, 2, 1)
        else:
            wp.atomic_add(o.pt_stats, 1, 1)
            c = at.origins[ga] + h * wp.vec3(float(cd[1]) + 0.5 * sc, float(cd[2]) + 0.5 * sc, float(cd[3]) + 0.5 * sc)
            iters = o.refine
            if not fresh:
                iters = o.pt_refine
                # Restart from the cell's own surface point, not last frame's refined
                # one: refinement slides points downhill, and repeating it frame after
                # frame would bunch them up and leave holes in the contact patch.
                # One Newton step brings it onto the moved equal-distance surface.
                p = o.pt_anchor[d]
                gA = grad_grid(at, ga, p, 0.5 * h)
                gB = grad_b(at, gb, a_to_b, p, 0.5 * h)
                n = gB - gA
                nn = wp.dot(n, n)
                if nn > 1.0e-12:
                    q = p + ((sample_grid(at, ga, p) - sample_b(at, gb, a_to_b, p)) / nn) * n
                    if wp.length(q - c) <= 2.0 * r:
                        p = q
            pa = sample_grid(at, ga, p)
            pb = sample_b(at, gb, a_to_b, p)
            gap = pa + pb
            raw = gap
            if pa * pb < 0.0:
                gap = BIG  # off the same-sign sheet (overlap rim): not a contact now
                raw = 0.0  # but keep checking it as B moves
            elif gap <= o.eps + 2.0 * r:
                if iters > 0 and gap <= o.refine_below and (o.fine_eps < 0.0 or gap <= o.fine_eps + 2.0 * r):
                    p, gap = refine_gap(at, ga, gb, a_to_b, p, c, 2.0 * r, h, iters)
                raw = gap
            o.pt_p[d] = p
            o.pt_raw[d] = raw
            o.pt_acc[d] = 0.0
            nl = wp.vec3(0.0, 0.0, 1.0)
            op = p
            if gap <= o.eps:
                nl = wp.normalize(grad_b(at, gb, a_to_b, p, 0.5 * h) - grad_grid(at, ga, p, 0.5 * h))
                if gap < 0.0 and o.depth_mode != 0 and defer_depth == 0:
                    op, gap, nl = surface_depth(at, ga, gb, a_to_b, p, gap, nl, h, o.depth_iters)
            o.pt_out_p[d] = op
            o.pt_out_n[d] = nl
            o.pt_out_g[d] = gap
        g = o.pt_out_g[d]
        if g > o.eps:
            continue
        slot = wp.atomic_add(o.count, 0, 1)
        if slot < o.capacity:
            o.pair[slot] = pid
            o.point[slot] = wp.transform_point(xa, o.pt_out_p[d])
            o.normal[slot] = wp.transform_vector(xa, o.pt_out_n[d])
            o.gap[slot] = g
        wp.atomic_add(o.pair_count, pid, 1)
        wp.atomic_min(o.pair_min_gap, pid, g)


@wp.kernel
def points_end(o: Output):
    pid = wp.tid()
    o.pt_prev[pid] = o.pt_now[pid]
    if pid == 0:
        o.pt_stats[3] = o.pt_stats[3] + 1


# ---------------------------------------------------------------------------
# Kernels
# ---------------------------------------------------------------------------
@wp.kernel
def begin_frame(o: Output):
    # Reset this frame's active-block list (the other parity holds last frame's).
    o.active_count[o.frame[0] % 2] = 0
    o.count[0] = 0
    o.cand_count[0] = 0
    o.work[0] = 0
    o.block_count[0] = 0
    o.sub_count[0] = 0
    if o.use_points != 0:
        o.pt_count[o.frame[0] % 2] = 0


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
    test_cell(at, o, pid, ga, gb, xa, a_to_b, i, j, k, 1)


@wp.func
def block_survives(at: Atlas, o: Output, pairs: wp.array(dtype=wp.vec2i), poses: wp.array(dtype=wp.transform),
                   pid: int, bi: int, bj: int, bk: int):
    """The cell test's Lipschitz bounds applied to a whole block (2 samples)."""
    pr = pairs[pid]
    ga = at.body_grid[pr[0]]
    gb = at.body_grid[pr[1]]
    xa, a_to_b = pair_frames(at, pairs, poses, pid)
    h = at.cells[ga]
    size = float(o.block) * h
    rb = 0.8660254 * size
    c = (at.origins[ga] + h * wp.vec3(float(bi * o.block), float(bj * o.block), float(bk * o.block))
         + wp.vec3(0.5 * size, 0.5 * size, 0.5 * size))
    da = sample_grid(at, ga, c)
    db = sample_b(at, gb, a_to_b, c)
    if da + db > o.track_eps + 2.0 * rb:
        return False
    if wp.abs(da - db) > 2.0 * rb:
        return False
    return True


@wp.kernel
def tracked_blocks(o: Output, at: Atlas, pairs: wp.array(dtype=wp.vec2i), poses: wp.array(dtype=wp.transform),
                   halo: int, lanes: int):
    """Queue last frame's surface blocks and their neighbours (within `halo` blocks).

    Grid-stride: a fixed number of threads walks the work actually present, so
    the launch cost does not grow with the buffers' capacity.
    """
    lane = wp.tid()
    prev = (o.frame[0] + 1) % 2
    w = 2 * halo + 1
    w3 = w * w * w
    total = wp.min(o.active_count[prev], o.active_cap) * w3
    for item in range(lane, total, lanes):
        t = item / w3
        local = item % w3
        e = o.active_list[prev * o.active_cap + t]
        pid = e[0]
        b = e[1]
        bi = b / (o.nb[1] * o.nb[2]) + local / (w * w) - halo
        bj = (b / o.nb[2]) % o.nb[1] + (local / w) % w - halo
        bk = b % o.nb[2] + local % w - halo
        ga = at.body_grid[pairs[pid][0]]
        res_a = at.resolutions[ga]
        if bi < 0 or bj < 0 or bk < 0:
            continue
        if bi * o.block >= res_a[0] - 1 or bj * o.block >= res_a[1] - 1 or bk * o.block >= res_a[2] - 1:
            continue
        if not block_survives(at, o, pairs, poses, pid, bi, bj, bk):
            continue
        queue_block(o, pid, bi, bj, bk)


@wp.kernel
def pair_boxes(at: Atlas, pairs: wp.array(dtype=wp.vec2i), poses: wp.array(dtype=wp.transform), o: Output):
    """Per pair: B's grid box moved into A's frame (axis-aligned there), grown by track_eps.

    Blocks of A's grid outside it can hold no surface within range, so the coarse
    pass skips them without sampling either SDF.
    """
    pid = wp.tid()
    pr = pairs[pid]
    gb = at.body_grid[pr[1]]
    xa, a_to_b = pair_frames(at, pairs, poses, pid)
    b_to_a = wp.transform_inverse(a_to_b)
    rb = at.resolutions[gb]
    lo_b = at.origins[gb]
    hi_b = lo_b + at.cells[gb] * wp.vec3(float(rb[0] - 1), float(rb[1] - 1), float(rb[2] - 1))
    big = 1.0e30
    lo = wp.vec3(big, big, big)
    hi = wp.vec3(-big, -big, -big)
    for c in range(8):
        q = wp.vec3(lo_b[0], lo_b[1], lo_b[2])
        if c & 1:
            q = wp.vec3(hi_b[0], q[1], q[2])
        if c & 2:
            q = wp.vec3(q[0], hi_b[1], q[2])
        if c & 4:
            q = wp.vec3(q[0], q[1], hi_b[2])
        w = wp.transform_point(b_to_a, q)
        lo = wp.min(lo, w)
        hi = wp.max(hi, w)
    g = wp.vec3(o.track_eps, o.track_eps, o.track_eps)
    o.pair_box[2 * pid] = lo - g
    o.pair_box[2 * pid + 1] = hi + g


@wp.kernel
def coarse_blocks(
    at: Atlas, pairs: wp.array(dtype=wp.vec2i), poses: wp.array(dtype=wp.transform), o: Output,
    reseed_every: int,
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
    if o.use_points != 0:
        if o.pt_search[pid] == 0:
            return
    ga = at.body_grid[pairs[pid][0]]
    res_a = at.resolutions[ga]
    if bi * o.block >= res_a[0] - 1 or bj * o.block >= res_a[1] - 1 or bk * o.block >= res_a[2] - 1:
        return
    # Outside B's grid box (in A's frame): no surface within range, skip without sampling.
    h = at.cells[ga]
    blo = at.origins[ga] + h * wp.vec3(float(bi * o.block), float(bj * o.block), float(bk * o.block))
    bhi = blo + wp.vec3(float(o.block) * h, float(o.block) * h, float(o.block) * h)
    plo = o.pair_box[2 * pid]
    phi = o.pair_box[2 * pid + 1]
    if bhi[0] < plo[0] or bhi[1] < plo[1] or bhi[2] < plo[2] or blo[0] > phi[0] or blo[1] > phi[1] or blo[2] > phi[2]:
        return
    if not block_survives(at, o, pairs, poses, pid, bi, bj, bk):
        return
    queue_block(o, pid, bi, bj, bk)


@wp.kernel
def fine_blocks(at: Atlas, pairs: wp.array(dtype=wp.vec2i), poses: wp.array(dtype=wp.transform), o: Output,
                lanes: int):
    """Test every cell of the queued blocks (grid-stride over the cells actually queued)."""
    lane = wp.tid()
    B = o.block
    b3 = B * B * B
    total = wp.min(o.block_count[0], o.block_cap) * b3
    for item in range(lane, total, lanes):
        b = o.block_list[item / b3]
        local = item % b3
        pid = b[0]
        i = b[1] + local / (B * B)
        j = b[2] + (local / B) % B
        k = b[3] + local % B
        pr = pairs[pid]
        ga = at.body_grid[pr[0]]
        gb = at.body_grid[pr[1]]
        res_a = at.resolutions[ga]
        if i >= res_a[0] - 1 or j >= res_a[1] - 1 or k >= res_a[2] - 1:
            continue
        xa, a_to_b = pair_frames(at, pairs, poses, pid)
        test_cell(at, o, pid, ga, gb, xa, a_to_b, i, j, k, 1)


@wp.kernel
def cull_subblocks(at: Atlas, pairs: wp.array(dtype=wp.vec2i), poses: wp.array(dtype=wp.transform), o: Output,
                   lanes: int):
    """Keep the 2x2x2 sub-blocks of the queued blocks that can hold surface.

    One pair of samples at the sub-block centre rejects 8 cells at once. The
    survivors go to a list so the cell pass keeps one cell per thread.
    """
    lane = wp.tid()
    S = o.block / 2
    s3 = S * S * S
    total = wp.min(o.block_count[0], o.block_cap) * s3
    for item in range(lane, total, lanes):
        b = o.block_list[item / s3]
        local = item % s3
        pid = b[0]
        i0 = b[1] + 2 * (local / (S * S))
        j0 = b[2] + 2 * ((local / S) % S)
        k0 = b[3] + 2 * (local % S)
        pr = pairs[pid]
        ga = at.body_grid[pr[0]]
        gb = at.body_grid[pr[1]]
        res_a = at.resolutions[ga]
        if i0 >= res_a[0] - 1 or j0 >= res_a[1] - 1 or k0 >= res_a[2] - 1:
            continue
        xa, a_to_b = pair_frames(at, pairs, poses, pid)
        h = at.cells[ga]
        rs = 0.8660254 * 2.0 * h
        c = at.origins[ga] + h * wp.vec3(float(i0 + 1), float(j0 + 1), float(k0 + 1))
        da = sample_grid(at, ga, c)
        db = sample_b(at, gb, a_to_b, c)
        if da + db > o.track_eps + 2.0 * rs:
            continue
        if wp.abs(da - db) > 2.0 * rs:
            continue
        if o.fine_scale == 2 or (o.fine_eps >= 0.0 and da + db - 2.0 * rs > o.fine_eps):
            # Clearly apart here: one candidate for the whole sub-block is enough.
            test_cell(at, o, pid, ga, gb, xa, a_to_b, i0, j0, k0, 2)
            continue
        s = wp.atomic_add(o.sub_count, 0, 1)
        if s < o.sub_cap:
            o.sub_list[s] = wp.vec4i(pid, i0, j0, k0)


@wp.kernel
def fine_subblocks(at: Atlas, pairs: wp.array(dtype=wp.vec2i), poses: wp.array(dtype=wp.transform), o: Output,
                   lanes: int):
    """Test the 8 cells of each surviving sub-block, one cell per thread."""
    lane = wp.tid()
    total = wp.min(o.sub_count[0], o.sub_cap) * 8
    for item in range(lane, total, lanes):
        sb = o.sub_list[item / 8]
        q = item % 8
        pid = sb[0]
        i = sb[1] + q / 4
        j = sb[2] + (q / 2) % 2
        k = sb[3] + q % 2
        pr = pairs[pid]
        ga = at.body_grid[pr[0]]
        gb = at.body_grid[pr[1]]
        res_a = at.resolutions[ga]
        if i >= res_a[0] - 1 or j >= res_a[1] - 1 or k >= res_a[2] - 1:
            continue
        xa, a_to_b = pair_frames(at, pairs, poses, pid)
        test_cell(at, o, pid, ga, gb, xa, a_to_b, i, j, k, 1)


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


METHODS = ("brute", "hierarchical", "tracked", "points")


class Detector:
    """Owns the device-resident pair list, tracking state and result buffers.

    `run()` launches work only; it never copies to or from the host.
    `results()` reads back and is meant for tests and debugging, outside timed loops.

    Launch sizes are fixed at construction (so a frame can be captured in a
    CUDA graph): `blocks_per_pair` bounds the blocks refined per pair and frame,
    `active_per_pair` the surface blocks tracked per pair. `results()` reports
    overflow of either.
    """

    def __init__(
        self, atlas: GridAtlas, body_grid, pairs, eps: float, *, method: str = "brute",
        capacity: int = 1 << 16, block: int = 4, track_radius: int = 2, reseed_every: int = 8,
        track_margin: float | None = None, blocks_per_pair: int = 512, active_per_pair: int = 256,
        refine: int = 3, depth: str = "surface", depth_iters: int = 8, count_work: bool = False,
        lanes: int = 1 << 16, defer_depth: bool = False, slots: int = 0, bin_size: float = 0.0,
        normal_bins: bool = True, subcull: bool = True, fine_eps: float = -1.0, refine_below: float = 1.0e30,
        fine_scale: int = 1, point_tol: float | None = None, point_refine: int | None = None,
        point_capacity: int | None = None, point_reseed: int = 0,
    ):
        if block % 2 != 0:
            raise ValueError("block must be even (the fine pass culls 2x2x2 sub-blocks)")
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if depth not in ("surface", "equal_distance"):
            raise ValueError("depth must be 'surface' or 'equal_distance'")
        dev = atlas.device
        self.atlas = atlas
        self.method = method
        self.block = int(block)
        self.track_radius = int(track_radius)
        self.halo = max(1, int(math.ceil(self.track_radius / self.block)))
        self.reseed_every = int(reseed_every)
        self.capacity = int(capacity)
        self.lanes = int(lanes)
        # Deferred depth: the caller applies the true-depth correction later
        # (correct_depth), typically after contact reduction, so it runs on a
        # few contacts per pair instead of every surface cell.
        self.defer_depth = bool(defer_depth) and depth == "surface"
        pairs = np.asarray(pairs, dtype=np.int32).reshape(-1, 2)
        self.n_pairs = pairs.shape[0]
        self.pairs = wp.array(pairs, dtype=wp.vec2i, device=dev)

        at = Atlas()
        at.data, at.offsets, at.resolutions = atlas.data, atlas.offsets, atlas.resolutions
        at.origins, at.cells = atlas.origins, atlas.cells
        at.body_grid = wp.array(np.asarray(body_grid, dtype=np.int32), dtype=int, device=dev)
        self.at = at

        # Search runs over A's grid only, so size launches by the A-side grids.
        a_grids = sorted({int(np.asarray(body_grid)[pr[0]]) for pr in pairs})
        mx = tuple(int(max(atlas.grids[g].res[ax] for g in a_grids)) - 1 for ax in range(3))
        self.max_cells_a = mx
        nb = tuple(int(math.ceil(m / self.block)) for m in mx)
        nblk = nb[0] * nb[1] * nb[2]
        self.n_blocks = nb
        if track_margin is None:
            track_margin = 2.0 * max(g.cell for g in atlas.grids)
        o = Output()
        o.eps = float(eps)
        o.track_eps = float(eps) + float(track_margin)
        o.fine_eps = float(fine_eps) if subcull else -1.0
        o.refine_below = float(refine_below)
        if fine_scale not in (1, 2):
            raise ValueError("fine_scale must be 1 or 2")
        o.fine_scale = int(fine_scale) if subcull else 1
        o.refine = int(refine)
        o.depth_mode = 1 if depth == "surface" else 0
        o.depth_iters = int(depth_iters)
        o.capacity = self.capacity
        o.count = wp.zeros(1, dtype=int, device=dev)
        o.cand_count = wp.zeros(1, dtype=int, device=dev)
        o.cand = wp.zeros(self.capacity, dtype=wp.vec4i, device=dev)
        o.cand_p = wp.zeros(self.capacity, dtype=wp.vec3, device=dev)
        o.cand_gap = wp.zeros(self.capacity, dtype=float, device=dev)
        o.cand_dir = wp.zeros(self.capacity, dtype=int, device=dev)
        o.normal_bins = 1 if normal_bins else 0
        o.slots = int(slots)
        o.inv_bin = 1.0 / float(bin_size) if slots > 0 else 0.0
        ns = max(1, self.n_pairs * int(slots))
        o.slot_gap = wp.zeros(ns, dtype=float, device=dev)
        o.slot_idx = wp.zeros(ns, dtype=int, device=dev)
        o.kept_count = wp.zeros(1, dtype=int, device=dev)
        o.kept = wp.zeros(ns, dtype=int, device=dev)
        if slots > 0:
            self.defer_depth = False  # depth runs on the kept contacts anyway
        o.pair = wp.zeros(self.capacity, dtype=int, device=dev)
        o.point = wp.zeros(self.capacity, dtype=wp.vec3, device=dev)
        o.normal = wp.zeros(self.capacity, dtype=wp.vec3, device=dev)
        o.gap = wp.zeros(self.capacity, dtype=float, device=dev)
        o.pair_count = wp.zeros(self.n_pairs, dtype=int, device=dev)
        o.pair_min_gap = wp.full(self.n_pairs, BIG, dtype=float, device=dev)
        o.pair_box = wp.zeros(2 * self.n_pairs, dtype=wp.vec3, device=dev)
        o.n_pairs = self.n_pairs
        o.frame = wp.zeros(1, dtype=int, device=dev)
        o.block = self.block
        o.nb = wp.vec3i(*nb)
        o.nblk = nblk
        o.block_cap = self.n_pairs * min(nblk, int(blocks_per_pair))
        o.block_count = wp.zeros(1, dtype=int, device=dev)
        o.block_list = wp.zeros(o.block_cap, dtype=wp.vec4i, device=dev)
        self.subcull = bool(subcull)
        o.sub_cap = o.block_cap * (self.block // 2) ** 3 if self.subcull else 1
        o.sub_count = wp.zeros(1, dtype=int, device=dev)
        o.sub_list = wp.zeros(o.sub_cap, dtype=wp.vec4i, device=dev)
        o.use_track = 1 if method == "tracked" else 0
        nstamp = self.n_pairs * nblk if o.use_track else 1
        o.bstamp = wp.zeros(nstamp, dtype=int, device=dev)
        o.bmark = wp.zeros(nstamp, dtype=int, device=dev)
        o.active_cap = self.n_pairs * min(nblk, int(active_per_pair)) if o.use_track else 1
        o.active_list = wp.zeros(2 * o.active_cap, dtype=wp.vec2i, device=dev)
        o.active_count = wp.zeros(2, dtype=int, device=dev)
        o.pair_track = wp.zeros(2 * self.n_pairs, dtype=int, device=dev)
        o.work = wp.zeros(1, dtype=int, device=dev)
        o.count_work = 1 if count_work else 0
        # Contact-point tracking: keep last frame's finished points per pair and
        # re-search a pair only when its relative motion since its last search
        # exceeds the tracking margin (or every reseed_every frames if > 0).
        o.use_points = 1 if method == "points" else 0
        min_cell = min(g.cell for g in atlas.grids)
        o.pt_tol = float(point_tol) if point_tol is not None else 0.1 * min_cell
        o.pt_refine = int(point_refine) if point_refine is not None else int(refine)
        o.pt_margin = float(track_margin)
        o.pt_reseed = int(point_reseed)
        if o.use_points:
            ncap = int(point_capacity) if point_capacity is not None else (
                self.n_pairs * int(slots) if slots > 0 else self.capacity)
        else:
            ncap = 1
        o.pt_cap = ncap
        o.pt_count = wp.zeros(2, dtype=int, device=dev)
        o.pt_cell = wp.zeros(2 * ncap, dtype=wp.vec4i, device=dev)
        o.pt_anchor = wp.zeros(2 * ncap, dtype=wp.vec3, device=dev)
        o.pt_p = wp.zeros(2 * ncap, dtype=wp.vec3, device=dev)
        o.pt_raw = wp.zeros(2 * ncap, dtype=float, device=dev)
        o.pt_out_p = wp.zeros(2 * ncap, dtype=wp.vec3, device=dev)
        o.pt_out_n = wp.zeros(2 * ncap, dtype=wp.vec3, device=dev)
        o.pt_out_g = wp.zeros(2 * ncap, dtype=float, device=dev)
        o.pt_acc = wp.zeros(2 * ncap, dtype=float, device=dev)
        np_ = self.n_pairs if o.use_points else 1
        o.pt_search = wp.zeros(np_, dtype=int, device=dev)
        o.pt_ref = wp.zeros(np_, dtype=wp.transform, device=dev)
        o.pt_ref_frame = wp.zeros(np_, dtype=int, device=dev)
        o.pt_prev = wp.zeros(np_, dtype=wp.transform, device=dev)
        o.pt_now = wp.zeros(np_, dtype=wp.transform, device=dev)
        o.pt_stats = wp.zeros(4, dtype=int, device=dev)
        self.out = o

    # -- per-frame --------------------------------------------------------------
    def run(self, poses: wp.array):
        """Detect for the current poses, entirely on the device."""
        a, o, dev = self.atlas, self.out, self.atlas.device
        wp.launch(begin_frame, dim=1, inputs=[o], device=dev)
        wp.launch(clear_pair_track, dim=self.n_pairs, inputs=[o], device=dev)
        o.pair_count.zero_()
        o.pair_min_gap.fill_(BIG)
        if self.method == "brute":
            mx = self.max_cells_a
            wp.launch(brute_cells, dim=(self.n_pairs, mx[0], mx[1], mx[2]),
                      inputs=[self.at, self.pairs, poses, o], device=dev)
        else:
            if self.method == "tracked":
                w = 2 * self.halo + 1
                lanes = min(self.lanes, o.active_cap * w * w * w)
                wp.launch(tracked_blocks, dim=lanes,
                          inputs=[o, self.at, self.pairs, poses, self.halo, lanes], device=dev)
            reseed = self.reseed_every if self.method == "tracked" else -1
            nb = self.n_blocks
            wp.launch(pair_boxes, dim=self.n_pairs, inputs=[self.at, self.pairs, poses, o], device=dev)
            if o.use_points:
                wp.launch(points_decide, dim=self.n_pairs, inputs=[self.at, self.pairs, poses, o], device=dev)
            wp.launch(coarse_blocks, dim=(self.n_pairs, nb[0], nb[1], nb[2]),
                      inputs=[self.at, self.pairs, poses, o, reseed], device=dev)
            if self.subcull:
                lanes = min(4 * self.lanes, o.sub_cap)
                wp.launch(cull_subblocks, dim=lanes, inputs=[self.at, self.pairs, poses, o, lanes], device=dev)
                lanes = min(4 * self.lanes, o.sub_cap * 8)
                wp.launch(fine_subblocks, dim=lanes, inputs=[self.at, self.pairs, poses, o, lanes], device=dev)
            else:
                lanes = min(4 * self.lanes, o.block_cap * self.block ** 3)
                wp.launch(fine_blocks, dim=lanes, inputs=[self.at, self.pairs, poses, o, lanes], device=dev)
        if o.slots > 0:
            ns = self.n_pairs * o.slots
            lanes = min(self.lanes, self.capacity)
            wp.launch(early_clear, dim=ns, inputs=[o], device=dev)
            wp.launch(early_min, dim=lanes, inputs=[self.at, self.pairs, poses, o, lanes], device=dev)
            wp.launch(early_claim, dim=lanes, inputs=[self.at, self.pairs, poses, o, lanes], device=dev)
            wp.launch(early_compact, dim=ns, inputs=[o], device=dev)
            lanes = ns
        else:
            lanes = min(self.lanes, self.capacity)
        if o.use_points:
            lanes = min(self.lanes, 2 * o.pt_cap)
            wp.launch(points_carry, dim=lanes, inputs=[o, lanes], device=dev)
            lanes = min(self.lanes, o.pt_cap)
            wp.launch(points_finish, dim=lanes,
                      inputs=[self.at, self.pairs, poses, o, lanes, 1 if self.defer_depth else 0], device=dev)
            wp.launch(points_end, dim=self.n_pairs, inputs=[o], device=dev)
        else:
            wp.launch(finish_candidates, dim=lanes,
                      inputs=[self.at, self.pairs, poses, o, lanes, 1 if self.defer_depth else 0], device=dev)
        wp.launch(end_frame, dim=1, inputs=[o], device=dev)

    def correct_depth(self, poses: wp.array, count, pair, point, normal, gap, cap: int):
        """Apply the deferred true-depth correction to a contact list (device only)."""
        wp.launch(depth_contacts, dim=cap, inputs=[self.at, self.pairs, poses, self.out.depth_iters, count, cap,
                                                     pair, point, normal, gap, self.out.pair_min_gap],
                  device=self.atlas.device)

    def refine_selected(self, poses: wp.array, refine: int, depth: bool, count, pair, point, normal, gap, cap: int,
                        min_gap: float = -1.0e30, clamp_near: bool = False):
        """Refine and depth-correct a selected world-frame contact list (device only).

        Contacts with gap below ``min_gap`` were finished before selection and are left alone.
        """
        wp.launch(refine_selected, dim=cap, inputs=[self.at, self.pairs, poses, int(refine),
                                                      self.out.depth_iters if depth else 0, float(min_gap),
                                                      1 if clamp_near else 0, count, cap,
                                                      pair, point, normal, gap, self.out.pair_min_gap],
                  device=self.atlas.device)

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
        par = f % 2
        ac = int(o.active_count.numpy()[par]) if o.use_track else 0
        na = min(ac, o.active_cap)
        al = o.active_list.numpy()[par * o.active_cap: par * o.active_cap + na].copy()
        nbq = int(o.block_count.numpy()[0])
        return {
            "count": n,
            "overflow": (n > self.capacity or int(o.cand_count.numpy()[0]) > self.capacity
                         or (bool(o.use_points) and int(o.pt_count.numpy()[f % 2]) > o.pt_cap)),
            "pair": o.pair.numpy()[:m].copy(),
            "point": o.point.numpy()[:m].copy(),
            "normal": o.normal.numpy()[:m].copy(),
            "gap": o.gap.numpy()[:m].copy(),
            "pair_count": o.pair_count.numpy().copy(),
            "pair_min_gap": o.pair_min_gap.numpy().copy(),
            "active_blocks": al,                    # (pid, linear block) holding surface
            "blocks_refined": nbq,
            "block_overflow": nbq > o.block_cap,
            "subblocks_kept": int(o.sub_count.numpy()[0]) if self.subcull else -1,
            "track_overflow": ac > o.active_cap,
            "work": int(o.work.numpy()[0]),
            "frame": f,
            **self.point_stats(),
        }

    def point_stats(self) -> dict:
        """Totals since construction (points method): pair searches, points refined / skipped, frames."""
        o = self.out
        if not o.use_points:
            return {}
        st = o.pt_stats.numpy()
        f = int(o.frame.numpy()[0]) - 1
        n = int(o.pt_count.numpy()[f % 2]) if f >= 0 else 0
        return {"pair_searches": int(st[0]), "points_refined": int(st[1]), "points_skipped": int(st[2]),
                "frames": int(st[3]), "points": n, "point_overflow": n > o.pt_cap}

    def _blocks_to_cells(self, pid: int, blocks: np.ndarray) -> np.ndarray:
        nb, B = self.n_blocks, self.block
        ga = int(self.at.body_grid.numpy()[int(self.pairs.numpy()[pid][0])])
        res = self.atlas.grids[ga].res
        bi = blocks // (nb[1] * nb[2])
        bj = (blocks // nb[2]) % nb[1]
        bk = blocks % nb[2]
        off = np.stack(np.meshgrid(np.arange(B), np.arange(B), np.arange(B), indexing="ij"), -1).reshape(-1, 3)
        cells = (np.stack([bi, bj, bk], 1)[:, None, :] * B + off[None]).reshape(-1, 3)
        keep = np.all(cells < np.array(res) - 1, axis=1)
        return cells[keep]

    def visited_cells(self, pid: int = 0) -> np.ndarray:
        """Cells tested last frame for one pair (tracked method only), as (i, j, k)."""
        o = self.out
        if not o.use_track:
            raise ValueError("visited cells are only recorded by the tracked method")
        tag = int(o.frame.numpy()[0])  # == last frame + 1
        st = o.bstamp.numpy()[pid * o.nblk:(pid + 1) * o.nblk]
        return self._blocks_to_cells(pid, np.nonzero(st == tag)[0])

    def surface_cells(self, pid: int = 0) -> np.ndarray:
        """Cells of the blocks kept as tracked surface last frame (tracked method only)."""
        o = self.out
        if not o.use_track:
            raise ValueError("surface blocks are only recorded by the tracked method")
        tag = int(o.frame.numpy()[0])
        st = o.bmark.numpy()[pid * o.nblk:(pid + 1) * o.nblk]
        return self._blocks_to_cells(pid, np.nonzero(st == tag)[0])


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
