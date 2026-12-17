"""Equal-distance narrow phase inside Newton.

Newton's ``CollisionPipeline`` fills a ``Contacts`` buffer that every Newton
solver reads. This module lets our method fill the same buffer for chosen
body pairs, so a scene can be simulated with the same solver, time step and
contact budget while only the collision method changes:

1. Bake one dense SDF grid per mesh shape, in its body's frame, on the device
   (winding-number sign, so open or non-manifold meshes still get a sign).
2. Tell Newton's pipeline to skip those pairs (``shape_collision_filter_pairs``),
   so it still handles everything else (ground, other shapes).
3. Each frame, after Newton's pipeline, ``EqualDistanceContacts.collide`` runs
   our detector on ``state.body_q`` directly, reduces the contacts per pair, and
   appends them to the same ``Contacts`` buffer. Nothing leaves the device, and
   the whole thing can be captured in a CUDA graph with the rest of the step.

Convention: our detector reports, per contact, a world point ``c`` midway
through the overlap, a normal from B to A and a signed gap. Newton wants the
normal from shape 0 to shape 1 and one witness point per shape in body frames,
with separation ``dot(n, p1 - p0) - margin0 - margin1``. With shape 0 = A and
shape 1 = B: ``n = -normal``, ``p0 = c - n * gap / 2``, ``p1 = c + n * gap / 2``.
"""
from __future__ import annotations

import hashlib

import numpy as np
import warp as wp

from .narrowphase import Detector, GridAtlas
from .reduce import ContactReducer
from .select import HydroStiffness, NewtonRuleSelector, PatchSelector
from .shapes import SdfGrid


# ---------------------------------------------------------------------------
# Baking a mesh into a dense grid
# ---------------------------------------------------------------------------
@wp.kernel
def _bake_mesh(
    mesh: wp.uint64, origin: wp.vec3, cell: float, ny: int, nz: int, max_dist: float,
    out: wp.array(dtype=float),
):
    t = wp.tid()
    i = t // (ny * nz)
    j = (t // nz) % ny
    k = t % nz
    p = origin + cell * wp.vec3(float(i), float(j), float(k))
    q = wp.mesh_query_point_sign_winding_number(mesh, p, max_dist, 2.0, 0.5)
    d = max_dist
    if q.result:
        d = wp.length(p - wp.mesh_eval_position(mesh, q.face, q.u, q.v)) * q.sign
    out[t] = d


def mesh_grid(vertices, faces, cell: float, padding: float, *, transform=None, scale=None,
              device=None) -> SdfGrid:
    """Dense SDF of a triangle mesh on a cubic-cell grid, in the frame the vertices are given in.

    ``transform`` (xyz + quat xyzw) and ``scale`` map mesh coordinates into
    that frame (Newton's ``shape_transform`` and ``shape_scale``).
    """
    v = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    if scale is not None:
        v = v * np.asarray(scale, dtype=np.float64)
    if transform is not None:
        tf = np.asarray(transform, dtype=np.float64)
        x, y, z, w = tf[3:7]
        rot = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
        v = v @ rot.T + tf[:3]
    f = np.asarray(faces, dtype=np.int32).reshape(-1)
    lo = v.min(0) - padding
    hi = v.max(0) + padding
    res = np.ceil((hi - lo) / cell).astype(int) + 1
    mesh = wp.Mesh(points=wp.array(v.astype(np.float32), dtype=wp.vec3, device=device),
                   indices=wp.array(f, dtype=int, device=device), support_winding_number=True)
    n = int(np.prod(res))
    out = wp.zeros(n, dtype=float, device=device)
    max_dist = float(np.linalg.norm(hi - lo))
    wp.launch(_bake_mesh, dim=n, inputs=[mesh.id, wp.vec3(*lo.astype(np.float32)), float(cell),
                                         int(res[1]), int(res[2]), max_dist, out], device=device)
    data = out.numpy().reshape(tuple(res)).copy()
    return SdfGrid(data=data, origin=lo.astype(np.float64), cell=float(cell))


# ---------------------------------------------------------------------------
# Writing into Newton's Contacts
# ---------------------------------------------------------------------------
@wp.kernel
def _gather_poses(frame_body: wp.array(dtype=int), body_q: wp.array(dtype=wp.transform),
                  poses: wp.array(dtype=wp.transform)):
    f = wp.tid()
    b = frame_body[f]
    if b >= 0:
        poses[f] = body_q[b]
    else:
        poses[f] = wp.transform_identity()


def _shape_geometry(model, s, scale):
    """Triangle mesh for a shape: its mesh, or a tessellated box or capsule. Returns (v, f, scale)."""
    import newton  # noqa: PLC0415

    src = model.shape_source[s]
    if src is not None and hasattr(src, "vertices"):
        return np.asarray(src.vertices), np.asarray(src.indices), scale
    t = int(model.shape_type.numpy()[s])
    if t == int(newton.GeoType.BOX):
        m = newton.Mesh.create_box(float(scale[0]), float(scale[1]), float(scale[2]), compute_normals=False,
                                   compute_uvs=False, compute_inertia=False)
    elif t == int(newton.GeoType.CAPSULE):
        m = newton.Mesh.create_capsule(float(scale[0]), float(scale[1]), up_axis=newton.Axis.Z, segments=64,
                                       compute_normals=False, compute_uvs=False, compute_inertia=False)
    else:
        raise ValueError(f"shape {s}: geometry type {t} not supported (mesh, box, capsule)")
    return np.asarray(m.vertices), np.asarray(m.indices), None


@wp.kernel
def _append_contacts(
    count: wp.array(dtype=int), cap: int,
    pair: wp.array(dtype=int), point: wp.array(dtype=wp.vec3), normal: wp.array(dtype=wp.vec3),
    gap: wp.array(dtype=float),
    pair_shapes: wp.array(dtype=wp.vec2i), pair_bodies: wp.array(dtype=wp.vec2i),
    body_q: wp.array(dtype=wp.transform), rigid_max: int,
    out_count: wp.array(dtype=int), out_shape0: wp.array(dtype=int), out_shape1: wp.array(dtype=int),
    out_point0: wp.array(dtype=wp.vec3), out_point1: wp.array(dtype=wp.vec3),
    out_offset0: wp.array(dtype=wp.vec3), out_offset1: wp.array(dtype=wp.vec3),
    out_normal: wp.array(dtype=wp.vec3), out_margin0: wp.array(dtype=float),
    out_margin1: wp.array(dtype=float), out_tids: wp.array(dtype=int),
    shape_margin: wp.array(dtype=float),
    stiff_src: wp.array(dtype=float), out_stiff: wp.array(dtype=float),
):
    t = wp.tid()
    if t >= wp.min(count[0], cap):
        return
    k = wp.atomic_add(out_count, 0, 1)
    if k >= rigid_max:
        return
    pid = pair[t]
    sh = pair_shapes[pid]
    bd = pair_bodies[pid]
    n = -wp.normalize(normal[t])          # A (shape 0) -> B (shape 1)
    c = point[t]
    g = gap[t]
    xa = body_q[bd[0]]
    xb = body_q[bd[1]]
    out_shape0[k] = sh[0]
    out_shape1[k] = sh[1]
    out_point0[k] = wp.transform_point(wp.transform_inverse(xa), c - (0.5 * g) * n)
    out_point1[k] = wp.transform_point(wp.transform_inverse(xb), c + (0.5 * g) * n)
    out_offset0[k] = wp.vec3(0.0, 0.0, 0.0)
    out_offset1[k] = wp.vec3(0.0, 0.0, 0.0)
    out_normal[k] = n
    # Keep each shape's contact margin (skin thickness), as Newton's own contacts do;
    # e.g. the brick example relies on it for the stud-tube clutch.
    out_margin0[k] = shape_margin[sh[0]]
    out_margin1[k] = shape_margin[sh[1]]
    out_tids[k] = 0
    if stiff_src.shape[0] > 0 and out_stiff.shape[0] > 0:
        out_stiff[k] = stiff_src[t]


class EqualDistanceContacts:
    """Our detector for selected Newton shape pairs, writing into Newton's ``Contacts``.

    ``shape_pairs`` are (shape A, shape B): meshes, boxes or capsules, on bodies or static
    (body -1), several per body allowed. Grids are baked once per distinct geometry
    (shapes sharing a mesh, scale and local transform share a grid), so replicated
    worlds cost no extra grid memory.
    """

    def __init__(self, model, shape_pairs, *, cell: float, eps: float = 1.0e-3, padding: float | None = None,
                 method: str = "hierarchical", slots: int = 128, bin_size: float | None = None,
                 capacity: int | None = None, cand_per_pair: int = 32768, blocks_per_pair: int = 16384, active_per_pair: int = 16384,
                 refine: int = 3, depth: str = "surface", reduce: str | bool = "early",
                 normal_bins: bool = True, grid_cache: dict | None = None,
                 subcull: bool = True, select: int | str = 0, select_band: float = 2.0e-4,
                 stiffness: str | None = None, fine_eps: float | None = None,
                 late_refine: bool | str = False, fine_scale: int = 1,
                 track_margin: float | None = None, point_tol: float | None = None,
                 point_refine: int | None = None, point_reseed: int = 0):
        dev = model.device
        self.device = dev
        shape_pairs = np.asarray(shape_pairs, dtype=np.int32).reshape(-1, 2)
        shape_body = model.shape_body.numpy()
        shape_tf = model.shape_transform.numpy()
        shape_scale = model.shape_scale.numpy()
        if capacity is None:
            # Candidate surface cells: a threaded pair at 0.25 mm gives over 13k, so
            # size per pair (a fixed 2^18 overflowed at 20 nut-bolt worlds).
            capacity = max(1 << 18, len(shape_pairs) * int(cand_per_pair))
        if padding is None:
            padding = 4.0 * cell + 2.0 * eps

        # One frame per paired shape, posed by its body (identity for static shapes),
        # and one grid per distinct (geometry, scale, local transform), baked in the
        # shape's body frame (the world frame for static shapes). Shapes on the same
        # body, and replicated worlds, then cost no extra grids.
        grids, key_to_grid = [], {}
        shapes = [int(s) for s in np.unique(shape_pairs)]
        frame_of = {s: k for k, s in enumerate(shapes)}
        n_frames = len(shapes)
        body_grid = np.full(n_frames, -1, dtype=np.int32)
        cache = grid_cache if grid_cache is not None else {}
        for s in shapes:
            verts, faces, scale = _shape_geometry(model, s, shape_scale[s])
            # Key by geometry content, not object identity: ids are reused once an
            # object is freed, which would hand a cached grid to the wrong mesh.
            h = hashlib.sha1(np.ascontiguousarray(verts, dtype=np.float32).tobytes())
            h.update(np.ascontiguousarray(faces, dtype=np.int32).tobytes())
            key = (h.hexdigest(), tuple(np.round(scale if scale is not None else (1.0, 1.0, 1.0), 9)), tuple(np.round(shape_tf[s], 9)),
                   float(cell), float(padding))
            if key not in key_to_grid:
                if key not in cache:
                    cache[key] = mesh_grid(verts, faces, cell, padding, transform=shape_tf[s], scale=scale,
                                           device=dev)
                key_to_grid[key] = len(grids)
                grids.append(cache[key])
            body_grid[frame_of[s]] = key_to_grid[key]
        self.grids = grids
        self.atlas = GridAtlas(grids, device=dev)
        body_pairs = np.array([frame_of[int(s)] for s in shape_pairs.reshape(-1)], dtype=np.int32).reshape(-1, 2)
        self.frame_body = wp.array(np.array([shape_body[s] for s in shapes], dtype=np.int32), dtype=int, device=dev)
        self.poses = wp.zeros(max(n_frames, 1), dtype=wp.transform, device=dev)
        self.n_frames = n_frames
        if bin_size is None:
            # 4 cells and 128 slots: on the T4 nut-bolt this sank 4x less than Newton's
            # mesh-SDF (8 cells / 64 slots sank 3x more) at about the same cost.
            bin_size = 4.0 * cell
        # reduce: "early" keeps one candidate per (pair, bin) before refinement and
        # depth (cheapest); "late" (or True) reduces finished contacts; False keeps all.
        early = reduce == "early"
        # late_refine (with select and reduce=False): select on raw candidates, then
        # refine and depth-correct only the selected contacts. "overlap" finishes the
        # overlapping (force-carrying) candidates before selection, so selection and
        # hydro stiffness see true depths, and late-refines only the near ones.
        if late_refine and (reduce or not select):
            raise ValueError("late_refine needs select and reduce=False")
        self.late_refine = (int(refine), depth == "surface") if late_refine else None
        refine_below = 1.0e30
        self.late_min_gap = -1.0e30
        if late_refine == "overlap":
            refine_below = 0.0
            self.late_min_gap = 0.0
        elif late_refine:
            refine = 0
        self.detector = Detector(self.atlas, body_grid, body_pairs, eps, method=method, capacity=capacity,
                                 blocks_per_pair=blocks_per_pair, active_per_pair=active_per_pair,
                                 refine=refine, depth=depth,
                                 defer_depth=(bool(reduce) and not early) or (bool(late_refine) and late_refine != "overlap"),
                                 slots=slots if early else 0, bin_size=bin_size, normal_bins=normal_bins,
                                 subcull=subcull, fine_eps=-1.0 if fine_eps is None else float(fine_eps),
                                 refine_below=refine_below, fine_scale=fine_scale,
                                 track_margin=track_margin, point_tol=point_tol, point_refine=point_refine,
                                 point_reseed=point_reseed)
        self.reducer = None
        if reduce and not early:
            self.reducer = ContactReducer(self.detector, slots=slots, bin_size=bin_size)
        self.out_cap = len(shape_pairs) * slots if early else self.detector.capacity
        # select > 0: keep per (pair, normal direction) the deepest contact and the
        # patch outline along `select` tangent directions (sdfcd/select.py).
        sm = getattr(model, "shape_margin", None)
        self.shape_margin = sm if sm is not None else wp.zeros(model.shape_count, dtype=float, device=dev)
        self._empty = wp.zeros(0, dtype=float, device=dev)
        self.selector = None
        if select:
            if self.reducer is not None:
                src = {"count": self.reducer.count, "pair": self.reducer.pair, "point": self.reducer.point,
                       "normal": self.reducer.normal, "gap": self.reducer.gap,
                       "capacity": self.reducer.pair.shape[0], "n_pairs": len(shape_pairs)}
            else:
                b = self.detector.buffers()
                src = dict(b, capacity=self.out_cap, n_pairs=len(shape_pairs))
            if select == "newton":
                # Newton's own mesh-mesh reduction rule (same normal bins, directions, voxels).
                # Like Newton (which widens its "inner" band by its SDF voxel's half
                # diagonal, capped by the gap), widen ours by our cell's half diagonal.
                inner_extra = min(0.8660254 * float(cell), float(eps))
                if stiffness:
                    # With force-carrying (hydroelastic-style) contacts the outline must
                    # come from contacts that actually overlap; near ones carry no force.
                    inner_extra = 0.0
                s0, s1 = shape_pairs[:, 0], shape_pairs[:, 1]
                margin = self.shape_margin.numpy()
                lo = model.shape_collision_aabb_lower.numpy()[s0]
                hi = model.shape_collision_aabb_upper.numpy()[s0]
                res = model._shape_voxel_resolution.numpy()[s0]
                self.selector = NewtonRuleSelector(src, self.poses, body_pairs[:, 0], shape_tf[s0],
                                                   margin[s0] + margin[s1] + inner_extra, lo, hi, res)
            else:
                self.selector = PatchSelector(src, dirs=int(select), band=select_band)
        # stiffness="hydro": per-contact stiffness like Newton's hydroelastic contacts
        # (patch force kh_eff * area * depth spread over the kept contacts).
        self.stiffness = None
        if stiffness:
            if stiffness != "hydro" or select != "newton":
                raise ValueError('stiffness="hydro" needs select="newton"')
            kh = model.shape_material_kh.numpy()
            ka, kb = kh[shape_pairs[:, 0]], kh[shape_pairs[:, 1]]
            kh_eff = np.where(ka + kb > 0, ka * kb / np.maximum(ka + kb, 1e-30), 0.0)
            # Each candidate stands for one surface cell, or one early bin.
            area = (bin_size if early else cell) ** 2
            self.stiffness = HydroStiffness(src, self.selector, kh_eff, area)
        self.pair_shapes = wp.array(shape_pairs, dtype=wp.vec2i, device=dev)
        self.pair_bodies = wp.array(body_pairs.astype(np.int32), dtype=wp.vec2i, device=dev)
        self.n_pairs = len(shape_pairs)

    def grid_bytes(self) -> int:
        return int(sum(g.data.size for g in self.grids) * 4)

    def _frame_poses(self, state):
        wp.launch(_gather_poses, dim=self.n_frames, inputs=[self.frame_body, state.body_q, self.poses],
                  device=self.device)
        return self.poses

    def detect(self, state):
        """Run detection (and reduction) for the current body poses; device only."""
        poses = self._frame_poses(state)
        self._last_poses = poses
        self.detector.run(poses)
        if self.reducer is not None:
            self.reducer.run()
            r = self.reducer
            # True-depth correction on the reduced contacts only.
            self.detector.correct_depth(poses, r.count, r.pair, r.point, r.normal, r.gap, r.pair.shape[0])
        if self.selector is not None:
            self.selector.run()
        if self.stiffness is not None:
            self.stiffness.run()
        if self.late_refine is not None:
            r = self.selector
            self.detector.refine_selected(poses, self.late_refine[0], self.late_refine[1],
                                          r.count, r.pair, r.point, r.normal, r.gap, r.r_cap,
                                          self.late_min_gap, clamp_near=self.stiffness is not None)

    def append(self, state, contacts):
        """Append the last detection's contacts to Newton's buffer; device only."""
        if self.selector is not None:
            r = self.selector
            src = (r.count, r.r_cap, r.pair, r.point, r.normal, r.gap)
        elif self.reducer is not None:
            r = self.reducer
            src = (r.count, r.pair.shape[0], r.pair, r.point, r.normal, r.gap)
        else:
            b = self.detector.buffers()
            src = (b["count"], self.out_cap, b["pair"], b["point"], b["normal"], b["gap"])
        c = contacts
        wp.launch(_append_contacts, dim=src[1], inputs=[
            *src, self.pair_shapes, self.pair_bodies, self._frame_poses(state), c.rigid_contact_max,
            c.rigid_contact_count, c.rigid_contact_shape0, c.rigid_contact_shape1,
            c.rigid_contact_point0, c.rigid_contact_point1, c.rigid_contact_offset0, c.rigid_contact_offset1,
            c.rigid_contact_normal, c.rigid_contact_margin0, c.rigid_contact_margin1, c.rigid_contact_tids,
            self.shape_margin,
            self.stiffness.stiff if self.stiffness is not None else self._empty,
            c.rigid_contact_stiffness if getattr(c, "rigid_contact_stiffness", None) is not None else self._empty,
        ], device=self.device)

    def collide(self, state, contacts):
        self.detect(state)
        self.append(state, contacts)


# ---------------------------------------------------------------------------
# Accuracy checks (outside timed loops)
# ---------------------------------------------------------------------------
@wp.kernel
def _vertex_depth(
    pts: wp.array(dtype=wp.vec3), mesh: wp.uint64, x_pts: wp.transform, x_mesh: wp.transform, max_dist: float,
    pid: int, out_min: wp.array(dtype=float),
):
    t = wp.tid()
    p = wp.transform_point(wp.transform_inverse(x_mesh), wp.transform_point(x_pts, pts[t]))
    q = wp.mesh_query_point_sign_winding_number(mesh, p, max_dist, 2.0, 0.5)
    if q.result:
        d = wp.length(p - wp.mesh_eval_position(mesh, q.face, q.u, q.v)) * q.sign
        wp.atomic_min(out_min, pid, d)


def surface_samples(v: np.ndarray, faces: np.ndarray, spacing: float, seed: int = 0) -> np.ndarray:
    """Mesh vertices plus area-weighted random surface points, about one per spacing^2."""
    f = np.asarray(faces).reshape(-1, 3)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = int(area.sum() / spacing**2)
    if n == 0:
        return v
    rng = np.random.default_rng(seed)
    tri = rng.choice(len(f), size=n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1)
    pts = (1 - s)[:, None] * a[tri] + (s * (1 - r2))[:, None] * b[tri] + (s * r2)[:, None] * c[tri]
    return np.concatenate([v, pts])


class MeshPairReference:
    """Exact-mesh reference: signed distance of each body's surface samples to the other mesh.

    Samples are the vertices plus random surface points about ``spacing``
    apart. The minimum over both directions is the deepest penetration
    (negative) or the closest approach (positive), exact up to the sampling.
    """

    def __init__(self, model, shape_pairs, max_dist: float = 0.01, spacing: float = 2.0e-4):
        dev = model.device
        self.device = dev
        self.max_dist = float(max_dist)
        self.shape_pairs = np.asarray(shape_pairs, dtype=np.int32).reshape(-1, 2)
        shape_tf = model.shape_transform.numpy()
        shape_scale = model.shape_scale.numpy()
        self.shape_body = model.shape_body.numpy()
        self._mesh, self._pts = {}, {}
        for s in np.unique(self.shape_pairs):
            gv, gf, gscale = _shape_geometry(model, s, shape_scale[s])
            v = np.asarray(gv, dtype=np.float64) * (gscale if gscale is not None else 1.0)
            tf = shape_tf[s]
            x, y, z, w = tf[3:7]
            rot = np.array([
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ])
            v = (v @ rot.T + tf[:3]).astype(np.float32)
            idx = np.asarray(gf, dtype=np.int32).reshape(-1)
            self._pts[s] = wp.array(surface_samples(v, idx, spacing).astype(np.float32), dtype=wp.vec3, device=dev)
            self._mesh[s] = wp.Mesh(points=wp.array(v, dtype=wp.vec3, device=dev), indices=wp.array(idx,
                                                                   dtype=int, device=dev),
                                    support_winding_number=True)
        self.out = wp.zeros(len(self.shape_pairs), dtype=float, device=dev)

    def min_distance(self, state) -> np.ndarray:
        """Per pair: smallest signed vertex-to-mesh distance (negative = penetration)."""
        self.out.fill_(self.max_dist)
        bq = _with_world(state.body_q.numpy())
        for pid, (sa, sb) in enumerate(self.shape_pairs):
            xa = wp.transform(*bq[self.shape_body[sa]])
            xb = wp.transform(*bq[self.shape_body[sb]])
            for s0, s1, x0, x1 in ((sa, sb, xa, xb), (sb, sa, xb, xa)):
                wp.launch(_vertex_depth, dim=self._pts[s0].shape[0],
                          inputs=[self._pts[s0], self._mesh[s1].id, x0, x1, self.max_dist, pid, self.out],
                          device=self.device)
        return self.out.numpy().copy()


def contact_min_separation(model, state, contacts, shape_pairs):
    """Per shape pair: (smallest separation, contact count) among Newton's contacts (host read-back)."""
    n = int(contacts.rigid_contact_count.numpy()[0])
    n = min(n, contacts.rigid_contact_max)
    s0 = contacts.rigid_contact_shape0.numpy()[:n]
    s1 = contacts.rigid_contact_shape1.numpy()[:n]
    p0 = contacts.rigid_contact_point0.numpy()[:n]
    p1 = contacts.rigid_contact_point1.numpy()[:n]
    nrm = contacts.rigid_contact_normal.numpy()[:n]
    m0 = contacts.rigid_contact_margin0.numpy()[:n]
    m1 = contacts.rigid_contact_margin1.numpy()[:n]
    return _separations(model.shape_body.numpy(), state, s0, s1, p0, p1, nrm, m0, m1, shape_pairs)


def _with_world(bq):
    """Body poses with an identity pose appended, so index -1 (static shapes) reads the world frame."""
    return np.concatenate([bq, np.array([[0, 0, 0, 0, 0, 0, 1]], dtype=bq.dtype)], axis=0)


def _quat_rot(q, v):
    u, w = q[:, :3], q[:, 3:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def _separations(body_of, state, s0, s1, p0, p1, nrm, m0, m1, shape_pairs):
    pairs = np.asarray(shape_pairs).reshape(-1, 2)
    out = np.full(len(pairs), np.nan)
    counts = np.zeros(len(pairs), dtype=int)
    if len(s0) == 0:
        return out, counts
    bq = _with_world(state.body_q.numpy())
    b0 = body_of[s0]
    b1 = body_of[s1]
    w0 = _quat_rot(bq[b0, 3:], p0) + bq[b0, :3]
    w1 = _quat_rot(bq[b1, 3:], p1) + bq[b1, :3]
    sep = np.einsum("ij,ij->i", nrm, w1 - w0) - m0 - m1
    for pid, (a, b) in enumerate(pairs):
        m = ((s0 == a) & (s1 == b)) | ((s0 == b) & (s1 == a))
        counts[pid] = int(m.sum())
        if m.any():
            out[pid] = sep[m].min()
    return out, counts
