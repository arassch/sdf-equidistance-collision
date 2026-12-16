"""Patch-based contact selection: few contacts that keep each patch's shape and depth.

The early reduction keeps one contact per (pair, spatial bin, normal direction), which
on a resting face is still one contact per bin: 823 contacts for the brick scene
against Newton's 343, and the solver pays for every one. Cutting the bin count
instead drops contacts at random places (64 slots made the bricks slip apart).

A solver needs, per contact patch, the patch's outline (so it can resist tipping)
and its deepest point (so it can push the bodies apart). This pass keeps, for each
(pair, normal direction):

* the deepest contact (smallest gap),
* the extreme contacts along ``dirs`` directions in the patch's tangent plane
  (the corners of the patch's support polygon).

Contacts whose gap is more than ``band`` above their patch's deepest one only count
for the deepest slot, so far speculative contacts don't win corners over touching
ones. A contact that wins several slots is written once. Everything stays on the
device, with fixed launch sizes, so it can be captured in a CUDA graph.
"""
from __future__ import annotations

import warp as wp

BIG = 1.0e30
N_DIRS = 26  # quantised normal directions (3x3x3 minus the centre)
MAX_TANGENTS = 8


@wp.func
def normal_bucket(n: wp.vec3):
    """Quantise a unit normal into one of 26 directions (index 0..25)."""
    t = 0.3826834  # sin(22.5 deg)
    dx = 1
    if n[0] > t:
        dx = 2
    elif n[0] < -t:
        dx = 0
    dy = 1
    if n[1] > t:
        dy = 2
    elif n[1] < -t:
        dy = 0
    dz = 1
    if n[2] > t:
        dz = 2
    elif n[2] < -t:
        dz = 0
    if dx == 1 and dy == 1 and dz == 1:
        # Only reachable through rounding; pick the dominant axis.
        ax = wp.abs(n[0])
        ay = wp.abs(n[1])
        az = wp.abs(n[2])
        if ax >= ay and ax >= az:
            dx = 0
            if n[0] > 0.0:
                dx = 2
        elif ay >= az:
            dy = 0
            if n[1] > 0.0:
                dy = 2
        else:
            dz = 0
            if n[2] > 0.0:
                dz = 2
    c = dx * 9 + dy * 3 + dz
    if c > 13:
        c = c - 1
    return c


@wp.func
def bucket_axis(b: int):
    c = b
    if c >= 13:
        c = c + 1
    v = wp.vec3(float(c // 9 - 1), float((c // 3) % 3 - 1), float(c % 3 - 1))
    return wp.normalize(v)


@wp.func
def tangent_dir(b: int, k: int, dirs: int):
    a = bucket_axis(b)
    helper = wp.vec3(1.0, 0.0, 0.0)
    if wp.abs(a[0]) > 0.6:
        helper = wp.vec3(0.0, 1.0, 0.0)
    t1 = wp.normalize(wp.cross(a, helper))
    t2 = wp.cross(a, t1)
    ang = 6.283185307 * float(k) / float(dirs)
    return wp.cos(ang) * t1 + wp.sin(ang) * t2


@wp.func
def slot_base(pid: int, b: int, per: int):
    return (pid * N_DIRS + b) * per


@wp.kernel
def sel_clear(slot_val: wp.array(dtype=float), slot_idx: wp.array(dtype=int), patch_min: wp.array(dtype=float),
              flag: wp.array(dtype=int), count: wp.array(dtype=int)):
    t = wp.tid()
    if t < slot_val.shape[0]:
        slot_val[t] = BIG
        slot_idx[t] = -1
    if t < patch_min.shape[0]:
        patch_min[t] = BIG
    if t < flag.shape[0]:
        flag[t] = 0
    if t == 0:
        count[0] = 0


@wp.kernel
def sel_patch_min(count: wp.array(dtype=int), cap: int, pair: wp.array(dtype=int),
                  normal: wp.array(dtype=wp.vec3), gap: wp.array(dtype=float), patch_min: wp.array(dtype=float)):
    c = wp.tid()
    if c >= wp.min(count[0], cap):
        return
    b = normal_bucket(wp.normalize(normal[c]))
    wp.atomic_min(patch_min, pair[c] * N_DIRS + b, gap[c])


@wp.func
def slot_value(k: int, b: int, p: wp.vec3, g: float, dirs: int):
    # Slot 0: deepest (min gap). Slots 1..dirs: extreme along a tangent (min of -proj).
    if k == 0:
        return g
    return -wp.dot(p, tangent_dir(b, k - 1, dirs))


@wp.kernel
def sel_min(count: wp.array(dtype=int), cap: int, pair: wp.array(dtype=int), point: wp.array(dtype=wp.vec3),
            normal: wp.array(dtype=wp.vec3), gap: wp.array(dtype=float), patch_min: wp.array(dtype=float),
            dirs: int, band: float, slot_val: wp.array(dtype=float)):
    c, k = wp.tid()
    if c >= wp.min(count[0], cap):
        return
    b = normal_bucket(wp.normalize(normal[c]))
    pb = pair[c] * N_DIRS + b
    g = gap[c]
    if k > 0 and g > patch_min[pb] + band:
        return
    wp.atomic_min(slot_val, pb * (dirs + 1) + k, slot_value(k, b, point[c], g, dirs))


@wp.kernel
def sel_claim(count: wp.array(dtype=int), cap: int, pair: wp.array(dtype=int), point: wp.array(dtype=wp.vec3),
              normal: wp.array(dtype=wp.vec3), gap: wp.array(dtype=float), patch_min: wp.array(dtype=float),
              dirs: int, band: float, slot_val: wp.array(dtype=float), slot_idx: wp.array(dtype=int)):
    c, k = wp.tid()
    if c >= wp.min(count[0], cap):
        return
    b = normal_bucket(wp.normalize(normal[c]))
    pb = pair[c] * N_DIRS + b
    g = gap[c]
    if k > 0 and g > patch_min[pb] + band:
        return
    s = pb * (dirs + 1) + k
    if slot_value(k, b, point[c], g, dirs) == slot_val[s]:
        wp.atomic_max(slot_idx, s, c)  # ties: one deterministic winner


@wp.kernel
def sel_compact(slot_idx: wp.array(dtype=int), flag: wp.array(dtype=int), pair: wp.array(dtype=int),
                point: wp.array(dtype=wp.vec3), normal: wp.array(dtype=wp.vec3), gap: wp.array(dtype=float),
                count: wp.array(dtype=int), r_pair: wp.array(dtype=int), r_point: wp.array(dtype=wp.vec3),
                r_normal: wp.array(dtype=wp.vec3), r_gap: wp.array(dtype=float), r_cap: int):
    s = wp.tid()
    c = slot_idx[s]
    if c < 0:
        return
    if wp.atomic_add(flag, c, 1) != 0:
        return  # already written by another of its slots
    k = wp.atomic_add(count, 0, 1)
    if k >= r_cap:
        return
    r_pair[k] = pair[c]
    r_point[k] = point[c]
    r_normal[k] = normal[c]
    r_gap[k] = gap[c]


class PatchSelector:
    """Keeps the deepest contact and the patch outline per (pair, normal direction).

    Reads a contact list (count, pair, world point, normal, gap) on the device and
    writes the selection to its own arrays with the same layout, so it drops in
    where ``ContactReducer`` is used. At most ``n_pairs * 26 * (dirs + 1)`` slots,
    but a flat face uses one direction, so typically ``dirs + 1`` per patch.
    """

    def __init__(self, src: dict, *, dirs: int = 6, band: float = 2.0e-4, max_out: int | None = None):
        if not 2 <= dirs <= MAX_TANGENTS:
            raise ValueError(f"dirs must be in 2..{MAX_TANGENTS}")
        self.src = src
        self.dirs = int(dirs)
        self.band = float(band)
        dev = src["count"].device
        self.device = dev
        n_pairs = src["n_pairs"]
        self.n_slots = n_pairs * N_DIRS * (self.dirs + 1)
        self.cap = int(src["capacity"])
        self.r_cap = int(max_out) if max_out else min(self.n_slots, self.cap)
        self.slot_val = wp.zeros(self.n_slots, dtype=float, device=dev)
        self.slot_idx = wp.zeros(self.n_slots, dtype=int, device=dev)
        self.patch_min = wp.zeros(n_pairs * N_DIRS, dtype=float, device=dev)
        self.flag = wp.zeros(self.cap, dtype=int, device=dev)
        self.count = wp.zeros(1, dtype=int, device=dev)
        self.pair = wp.zeros(self.r_cap, dtype=int, device=dev)
        self.point = wp.zeros(self.r_cap, dtype=wp.vec3, device=dev)
        self.normal = wp.zeros(self.r_cap, dtype=wp.vec3, device=dev)
        self.gap = wp.zeros(self.r_cap, dtype=float, device=dev)

    def run(self):
        s, dev = self.src, self.device
        n_clear = max(self.n_slots, self.cap, self.patch_min.shape[0])
        wp.launch(sel_clear, dim=n_clear, inputs=[self.slot_val, self.slot_idx, self.patch_min, self.flag,
                                                  self.count], device=dev)
        wp.launch(sel_patch_min, dim=self.cap, inputs=[s["count"], self.cap, s["pair"], s["normal"], s["gap"],
                                                       self.patch_min], device=dev)
        args = [s["count"], self.cap, s["pair"], s["point"], s["normal"], s["gap"], self.patch_min, self.dirs,
                self.band, self.slot_val]
        wp.launch(sel_min, dim=(self.cap, self.dirs + 1), inputs=args, device=dev)
        wp.launch(sel_claim, dim=(self.cap, self.dirs + 1), inputs=args + [self.slot_idx], device=dev)
        wp.launch(sel_compact, dim=self.n_slots,
                  inputs=[self.slot_idx, self.flag, s["pair"], s["point"], s["normal"], s["gap"], self.count,
                          self.pair, self.point, self.normal, self.gap, self.r_cap], device=dev)

    def results(self) -> dict:
        m = min(int(self.count.numpy()[0]), self.r_cap)
        return {"count": m, "pair": self.pair.numpy()[:m].copy(), "point": self.point.numpy()[:m].copy(),
                "normal": self.normal.numpy()[:m].copy(), "gap": self.gap.numpy()[:m].copy()}


def max_contacts(n_pairs: int, dirs: int) -> int:
    return n_pairs * N_DIRS * (dirs + 1)


__all__ = ["PatchSelector", "max_contacts", "normal_bucket", "N_DIRS"]


# ---------------------------------------------------------------------------
# Newton's own rule (mesh-mesh SDF contacts), applied to our candidates
# ---------------------------------------------------------------------------
# Newton keeps, per shape pair (newton/_src/geometry/contact_reduction*.py):
#   * per normal bin (12 dodecahedron faces): the extreme contact along 6 directions
#     in the face plane ("inner" contacts, gap < margin sum, outrank the rest), and
#     the deepest inner contact;
#   * the deepest inner contact in each of 100 voxels of the shape's local box.
# We reuse Newton's binning functions so the bins and directions are identical.
try:
    from newton._src.geometry import contact_reduction as _ncr

    NB = wp.constant(int(_ncr.NUM_NORMAL_BINS))
    ND = wp.constant(int(_ncr.NUM_SPATIAL_DIRECTIONS))
    NV = wp.constant(int(_ncr.NUM_VOXEL_DEPTH_SLOTS))
    _get_slot = _ncr.get_slot
    _project = _ncr.project_point_to_plane
    _dir2d = _ncr.get_spatial_direction_2d
    _voxel_index = _ncr.compute_voxel_index
    HAVE_NEWTON = True
except Exception:  # noqa: BLE001  (Newton is optional)
    HAVE_NEWTON = False

if HAVE_NEWTON:
    PER_PAIR = wp.constant(int(_ncr.NUM_NORMAL_BINS * (_ncr.NUM_SPATIAL_DIRECTIONS + 1)
                                + _ncr.NUM_VOXEL_DEPTH_SLOTS))
    OUTER = wp.constant(1.0e4)  # added to outer contacts' direction keys: inner ones always win

    @wp.func
    def _nw_key(k: int, p: wp.vec3, g: float, inner: int, xs: wp.transform, lo: wp.vec3, hi: wp.vec3,
                res: wp.vec3i, nrm: wp.vec3):
        """(slot within the pair, key to minimise); slot -1: does not compete."""
        b = _get_slot(nrm)
        if k < ND:
            sc = wp.dot(_project(b, p), _dir2d(k))
            key = -sc
            if inner == 0:
                key = key + OUTER
            return b * (ND + 1) + k, key
        if inner == 0:
            return -1, 0.0
        if k == ND:
            return b * (ND + 1) + ND, g
        v = wp.clamp(_voxel_index(wp.transform_point(wp.transform_inverse(xs), p), lo, hi, res), 0, NV - 1)
        return NB * (ND + 1) + v, g

    @wp.func
    def _nw_ctx(c: int, pair: wp.array(dtype=int), gap: wp.array(dtype=float),
                pair_frame: wp.array(dtype=int), pair_tf: wp.array(dtype=wp.transform),
                poses: wp.array(dtype=wp.transform), inner_gap: wp.array(dtype=float)):
        pid = pair[c]
        xs = wp.transform_multiply(poses[pair_frame[pid]], pair_tf[pid])
        inner = 0
        if gap[c] < inner_gap[pid]:
            inner = 1
        return pid, xs, inner

    @wp.kernel
    def nw_min(count: wp.array(dtype=int), cap: int, pair: wp.array(dtype=int), point: wp.array(dtype=wp.vec3),
               normal: wp.array(dtype=wp.vec3), gap: wp.array(dtype=float), pair_frame: wp.array(dtype=int),
               pair_tf: wp.array(dtype=wp.transform), poses: wp.array(dtype=wp.transform),
               inner_gap: wp.array(dtype=float), lo: wp.array(dtype=wp.vec3), hi: wp.array(dtype=wp.vec3),
               res: wp.array(dtype=wp.vec3i), slot_val: wp.array(dtype=float)):
        c, k = wp.tid()
        if c >= wp.min(count[0], cap):
            return
        pid, xs, inner = _nw_ctx(c, pair, gap, pair_frame, pair_tf, poses, inner_gap)
        s, key = _nw_key(k, point[c], gap[c], inner, xs, lo[pid], hi[pid], res[pid], wp.normalize(-normal[c]))
        if s >= 0:
            wp.atomic_min(slot_val, pid * PER_PAIR + s, key)

    @wp.kernel
    def nw_claim(count: wp.array(dtype=int), cap: int, pair: wp.array(dtype=int), point: wp.array(dtype=wp.vec3),
                 normal: wp.array(dtype=wp.vec3), gap: wp.array(dtype=float), pair_frame: wp.array(dtype=int),
                 pair_tf: wp.array(dtype=wp.transform), poses: wp.array(dtype=wp.transform),
                 inner_gap: wp.array(dtype=float), lo: wp.array(dtype=wp.vec3), hi: wp.array(dtype=wp.vec3),
                 res: wp.array(dtype=wp.vec3i), slot_val: wp.array(dtype=float), slot_idx: wp.array(dtype=int)):
        c, k = wp.tid()
        if c >= wp.min(count[0], cap):
            return
        pid, xs, inner = _nw_ctx(c, pair, gap, pair_frame, pair_tf, poses, inner_gap)
        s, key = _nw_key(k, point[c], gap[c], inner, xs, lo[pid], hi[pid], res[pid], wp.normalize(-normal[c]))
        if s >= 0 and key == slot_val[pid * PER_PAIR + s]:
            wp.atomic_max(slot_idx, pid * PER_PAIR + s, c)


class NewtonRuleSelector:
    """Selects our contacts with Newton's mesh-mesh reduction rule (same bins, same slots).

    ``pair_frame``/``pair_tf``: per pair, the frame index of shape 0 and its local
    transform (shape 0's voxel box, as Newton uses the triangle shape's box).
    ``inner_gap``: per pair, the margin sum: contacts closer than this are "inner".
    ``lo``/``hi``/``res``: shape 0's local collision box and voxel resolution.
    """

    def __init__(self, src: dict, poses, pair_frame, pair_tf, inner_gap, lo, hi, res):
        if not HAVE_NEWTON:
            raise ImportError("Newton is needed for its reduction rule")
        self.src = src
        dev = src["count"].device
        self.device = dev
        n_pairs = src["n_pairs"]
        self.poses = poses
        self.pair_frame = wp.array(pair_frame, dtype=int, device=dev)
        self.pair_tf = wp.array(pair_tf, dtype=wp.transform, device=dev)
        self.inner_gap = wp.array(inner_gap, dtype=float, device=dev)
        self.lo = wp.array(lo, dtype=wp.vec3, device=dev)
        self.hi = wp.array(hi, dtype=wp.vec3, device=dev)
        self.res = wp.array(res, dtype=wp.vec3i, device=dev)
        self.n_slots = n_pairs * PER_PAIR
        self.cap = int(src["capacity"])
        self.r_cap = min(self.n_slots, self.cap)
        self.slot_val = wp.zeros(self.n_slots, dtype=float, device=dev)
        self.slot_idx = wp.zeros(self.n_slots, dtype=int, device=dev)
        self.patch_min = wp.zeros(1, dtype=float, device=dev)  # unused; keeps sel_clear's signature
        self.flag = wp.zeros(self.cap, dtype=int, device=dev)
        self.count = wp.zeros(1, dtype=int, device=dev)
        self.pair = wp.zeros(self.r_cap, dtype=int, device=dev)
        self.point = wp.zeros(self.r_cap, dtype=wp.vec3, device=dev)
        self.normal = wp.zeros(self.r_cap, dtype=wp.vec3, device=dev)
        self.gap = wp.zeros(self.r_cap, dtype=float, device=dev)

    def run(self):
        s, dev = self.src, self.device
        wp.launch(sel_clear, dim=max(self.n_slots, self.cap),
                  inputs=[self.slot_val, self.slot_idx, self.patch_min, self.flag, self.count], device=dev)
        args = [s["count"], self.cap, s["pair"], s["point"], s["normal"], s["gap"], self.pair_frame, self.pair_tf,
                self.poses, self.inner_gap, self.lo, self.hi, self.res, self.slot_val]
        dim = (self.cap, int(ND) + 2)  # 6 directions, max depth, voxel
        wp.launch(nw_min, dim=dim, inputs=args, device=dev)
        wp.launch(nw_claim, dim=dim, inputs=args + [self.slot_idx], device=dev)
        wp.launch(sel_compact, dim=self.n_slots,
                  inputs=[self.slot_idx, self.flag, s["pair"], s["point"], s["normal"], s["gap"], self.count,
                          self.pair, self.point, self.normal, self.gap, self.r_cap], device=dev)

    results = PatchSelector.results


# ---------------------------------------------------------------------------
# Hydroelastic-style stiffness for the selected contacts
# ---------------------------------------------------------------------------
# Hydroelastic contact (Elandt et al. 2019) with a linear pressure law gives a patch
# force F = sum(kh_eff * area * depth) over the patch. Newton spreads that force over
# the contacts it keeps per normal bin: each gets stiffness F / sum(kept depths), so
# the solver's springs together push with F (contact_reduction_hydroelastic.py).
# We do the same with our candidates, each standing for ``src_area`` of surface.
SPEC_AREA = wp.constant(1.0e-2)  # Newton's SPECULATIVE_CONTACT_AREA [m^2]

if HAVE_NEWTON:

    @wp.kernel
    def stiff_clear(force: wp.array(dtype=float), kdepth: wp.array(dtype=float)):
        t = wp.tid()
        force[t] = 0.0
        kdepth[t] = 0.0

    @wp.kernel
    def stiff_force(count: wp.array(dtype=int), cap: int, pair: wp.array(dtype=int),
                    normal: wp.array(dtype=wp.vec3), gap: wp.array(dtype=float), kh: wp.array(dtype=float),
                    src_area: float, force: wp.array(dtype=float)):
        c = wp.tid()
        if c >= wp.min(count[0], cap):
            return
        g = gap[c]
        if g >= 0.0:
            return
        pid = pair[c]
        b = _get_slot(wp.normalize(-normal[c]))
        wp.atomic_add(force, pid * NB + b, kh[pid] * src_area * (-g))

    @wp.kernel
    def stiff_kept_depth(count: wp.array(dtype=int), cap: int, pair: wp.array(dtype=int),
                         normal: wp.array(dtype=wp.vec3), gap: wp.array(dtype=float),
                         kdepth: wp.array(dtype=float)):
        k = wp.tid()
        if k >= wp.min(count[0], cap):
            return
        g = gap[k]
        if g >= 0.0:
            return
        b = _get_slot(wp.normalize(-normal[k]))
        wp.atomic_add(kdepth, pair[k] * NB + b, -g)

    @wp.kernel
    def stiff_write(count: wp.array(dtype=int), cap: int, pair: wp.array(dtype=int),
                    normal: wp.array(dtype=wp.vec3), gap: wp.array(dtype=float), kh: wp.array(dtype=float),
                    force: wp.array(dtype=float), kdepth: wp.array(dtype=float), stiff: wp.array(dtype=float)):
        k = wp.tid()
        if k >= wp.min(count[0], cap):
            return
        pid = pair[k]
        g = gap[k]
        if g < 0.0:
            s = pid * NB + _get_slot(wp.normalize(-normal[k]))
            stiff[k] = force[s] / wp.max(kdepth[s], 1.0e-9)
        else:
            stiff[k] = SPEC_AREA * kh[pid]


class HydroStiffness:
    """Per-contact stiffness [N/m] for a selector's output, from the pair's kh and the patch area."""

    def __init__(self, src: dict, selector, kh_eff, src_area: float):
        if not HAVE_NEWTON:
            raise ImportError("Newton is needed")
        dev = src["count"].device
        self.src, self.sel, self.device = src, selector, dev
        n = src["n_pairs"] * int(NB)
        self.kh = wp.array(kh_eff, dtype=float, device=dev)
        self.src_area = float(src_area)
        self.force = wp.zeros(n, dtype=float, device=dev)
        self.kdepth = wp.zeros(n, dtype=float, device=dev)
        self.stiff = wp.zeros(selector.r_cap, dtype=float, device=dev)

    def run(self):
        s, r, dev = self.src, self.sel, self.device
        wp.launch(stiff_clear, dim=self.force.shape[0], inputs=[self.force, self.kdepth], device=dev)
        wp.launch(stiff_force, dim=int(s["capacity"]), inputs=[s["count"], int(s["capacity"]), s["pair"], s["normal"],
                                                               s["gap"], self.kh, self.src_area, self.force],
                  device=dev)
        wp.launch(stiff_kept_depth, dim=r.r_cap, inputs=[r.count, r.r_cap, r.pair, r.normal, r.gap, self.kdepth],
                  device=dev)
        wp.launch(stiff_write, dim=r.r_cap, inputs=[r.count, r.r_cap, r.pair, r.normal, r.gap, self.kh, self.force,
                                                    self.kdepth, self.stiff], device=dev)
