"""Baselines to compare the equal-distance methods against.

* PointSampleDetector - the common SDF approach in current engines: points
  sampled on each body's surface are looked up in the other body's SDF, in
  both directions. GPU-resident, same output convention as `Detector`.
* FclReference - classic mesh/convex collision on the CPU with FCL
  (python-fcl): GJK/EPA on convex primitives, and BVH on triangle meshes.
  Optional dependency; used as a reference and for CPU timing.

Conventions match `Detector`: gap = signed separation (negative = depth),
normal points from B to A.
"""
from __future__ import annotations

import numpy as np
import warp as wp

from .narrowphase import BIG, GridAtlas, grid_sample
from .shapes import Shape


@wp.kernel
def point_vs_sdf(
    pairs: wp.array(dtype=wp.vec2i),
    body_grid: wp.array(dtype=int),
    poses: wp.array(dtype=wp.transform),
    data: wp.array(dtype=float),
    offsets: wp.array(dtype=int),
    resolutions: wp.array(dtype=wp.vec3i),
    origins: wp.array(dtype=wp.vec3),
    cells: wp.array(dtype=float),
    points: wp.array(dtype=wp.vec3),
    point_offset: wp.array(dtype=int),
    point_count: wp.array(dtype=int),
    eps: float,
    capacity: int,
    count: wp.array(dtype=int),
    out_pair: wp.array(dtype=int),
    out_point: wp.array(dtype=wp.vec3),
    out_normal: wp.array(dtype=wp.vec3),
    out_gap: wp.array(dtype=float),
    pair_count: wp.array(dtype=int),
    pair_min_gap: wp.array(dtype=float),
    work: wp.array(dtype=int),
    count_work: int,
):
    pid, side, n = wp.tid()
    pr = pairs[pid]
    src = pr[0]
    dst = pr[1]
    sign = 1.0
    if side == 1:
        src = pr[1]
        dst = pr[0]
        sign = -1.0
    gs = body_grid[src]
    gd = body_grid[dst]
    if n >= point_count[gs]:
        return
    if count_work != 0:
        wp.atomic_add(work, 0, 1)
    p_world = wp.transform_point(poses[src], points[point_offset[gs] + n])
    x_dst = poses[dst]
    p = wp.transform_point(wp.transform_inverse(x_dst), p_world)
    d = grid_sample(data, offsets[gd], resolutions[gd], origins[gd], cells[gd], p)
    if d > eps:
        return
    h = 0.5 * cells[gd]
    g = wp.vec3(0.0, 0.0, 0.0)
    for ax in range(3):
        e = wp.vec3(0.0, 0.0, 0.0)
        e[ax] = h
        g[ax] = (grid_sample(data, offsets[gd], resolutions[gd], origins[gd], cells[gd], p + e)
                 - grid_sample(data, offsets[gd], resolutions[gd], origins[gd], cells[gd], p - e)) / (2.0 * h)
    nrm = wp.transform_vector(x_dst, wp.normalize(g)) * sign
    slot = wp.atomic_add(count, 0, 1)
    if slot < capacity:
        out_pair[slot] = pid
        out_point[slot] = p_world
        out_normal[slot] = nrm
        out_gap[slot] = d
    wp.atomic_add(pair_count, pid, 1)
    wp.atomic_min(pair_min_gap, pid, d)


class PointSampleDetector:
    """Surface points of each body tested against the other body's SDF (both ways)."""

    method = "points"

    def __init__(self, atlas: GridAtlas, shapes: list[Shape], body_grid, pairs, eps: float,
                 capacity: int = 1 << 16, count_work: bool = False, surface: str = "exact"):
        """surface="exact": points on the analytic shape (only possible for primitives).
        surface="grid": the same points moved onto each SDF grid's own zero isosurface,
        as an SDF-only pipeline would have (sharp edges and corners come out rounded)."""
        dev = atlas.device
        self.atlas = atlas
        self.eps = float(eps)
        self.capacity = int(capacity)
        if surface not in ("exact", "grid"):
            raise ValueError("surface must be 'exact' or 'grid'")
        self.method = "points" if surface == "exact" else "points_grid"
        pts = [s.points if surface == "exact" else s.grid.project(s.points) for s in shapes]
        offs = np.cumsum([0] + [len(p) for p in pts[:-1]]).astype(np.int32)
        self.max_points = max(len(p) for p in pts)
        self.points = wp.array(np.concatenate(pts).astype(np.float32), dtype=wp.vec3, device=dev)
        self.point_offset = wp.array(offs, dtype=int, device=dev)
        self.point_count = wp.array(np.array([len(p) for p in pts], dtype=np.int32), dtype=int, device=dev)
        self.body_grid = wp.array(np.asarray(body_grid, dtype=np.int32), dtype=int, device=dev)
        pairs = np.asarray(pairs, dtype=np.int32).reshape(-1, 2)
        self.n_pairs = pairs.shape[0]
        self.pairs = wp.array(pairs, dtype=wp.vec2i, device=dev)
        self.count = wp.zeros(1, dtype=int, device=dev)
        self.out_pair = wp.zeros(self.capacity, dtype=int, device=dev)
        self.out_point = wp.zeros(self.capacity, dtype=wp.vec3, device=dev)
        self.out_normal = wp.zeros(self.capacity, dtype=wp.vec3, device=dev)
        self.out_gap = wp.zeros(self.capacity, dtype=float, device=dev)
        self.pair_count = wp.zeros(self.n_pairs, dtype=int, device=dev)
        self.pair_min_gap = wp.full(self.n_pairs, BIG, dtype=float, device=dev)
        self.work = wp.zeros(1, dtype=int, device=dev)
        self.count_work = 1 if count_work else 0

    def run(self, poses: wp.array):
        a = self.atlas
        self.count.zero_()
        self.work.zero_()
        self.pair_count.zero_()
        self.pair_min_gap.fill_(BIG)
        wp.launch(
            point_vs_sdf, dim=(self.n_pairs, 2, self.max_points),
            inputs=[self.pairs, self.body_grid, poses, a.data, a.offsets, a.resolutions, a.origins, a.cells,
                    self.points, self.point_offset, self.point_count, self.eps, self.capacity],
            outputs=[self.count, self.out_pair, self.out_point, self.out_normal, self.out_gap,
                     self.pair_count, self.pair_min_gap, self.work, self.count_work],
            device=a.device,
        )

    def buffers(self) -> dict:
        return {"count": self.count, "pair": self.out_pair, "point": self.out_point, "normal": self.out_normal,
                "gap": self.out_gap, "capacity": self.capacity, "n_pairs": self.n_pairs}

    def results(self) -> dict:
        n = int(self.count.numpy()[0])
        m = min(n, self.capacity)
        return {
            "count": n, "overflow": n > self.capacity,
            "pair": self.out_pair.numpy()[:m].copy(), "point": self.out_point.numpy()[:m].copy(),
            "normal": self.out_normal.numpy()[:m].copy(), "gap": self.out_gap.numpy()[:m].copy(),
            "pair_count": self.pair_count.numpy().copy(), "pair_min_gap": self.pair_min_gap.numpy().copy(),
            "work": int(self.work.numpy()[0]),
        }


class FclReference:
    """CPU collision with FCL: `mode="gjk"` on convex primitives, `mode="bvh"` on triangle meshes."""

    def __init__(self, shapes: list[Shape], mode: str = "gjk", mesh_subdivisions: int = 3):
        import fcl  # optional dependency

        self.fcl = fcl
        self.mode = mode
        self.geoms = []
        for s in shapes:
            if mode == "gjk":
                g = fcl.Sphere(s.size[0]) if s.kind == "sphere" else fcl.Box(*[2 * x for x in s.size])
            else:
                import trimesh

                if s.kind == "sphere":
                    m = trimesh.creation.icosphere(subdivisions=mesh_subdivisions, radius=s.size[0])
                else:
                    m = trimesh.creation.box(extents=[2 * x for x in s.size])
                g = fcl.BVHModel()
                g.beginModel(len(m.vertices), len(m.faces))
                g.addSubModel(np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int32))
                g.endModel()
            self.geoms.append(g)

    def gap(self, grid_a: int, grid_b: int, pose_a: np.ndarray, pose_b: np.ndarray) -> float:
        """Signed gap between two bodies. Poses are (x, y, z, qx, qy, qz, qw)."""
        fcl = self.fcl

        def obj(g, pose):
            q = pose[3:]
            return fcl.CollisionObject(self.geoms[g], fcl.Transform([q[3], q[0], q[1], q[2]], pose[:3]))

        oa, ob = obj(grid_a, pose_a), obj(grid_b, pose_b)
        creq = fcl.CollisionRequest(enable_contact=True, num_max_contacts=16)
        cres = fcl.CollisionResult()
        if fcl.collide(oa, ob, creq, cres) > 0:
            depth = max((c.penetration_depth for c in cres.contacts), default=0.0)
            return -float(depth)
        dres = fcl.DistanceResult()
        return float(fcl.distance(oa, ob, fcl.DistanceRequest(), dres))
