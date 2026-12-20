"""Scene 2: Newton's brick-stacking example (Franka stacks three 2x4 bricks), three ways.

The example builds every brick (and the 8 fixed grey floor bricks) as a mesh
with a 256^3 SDF, and also adds invisible box and cylinder "proxies" (walls,
slab, studs) to each brick, because the mesh-SDF contacts alone can let bricks
sink into each other. Variants:

* ``newton``      -- the example as shipped: mesh-SDF plus the hidden proxies
* ``newton_mesh`` -- Newton mesh-SDF only, proxies removed
* ``ours``        -- proxies removed; brick-brick and brick-floor contacts come
  from our equal-distance method (Newton's pipeline skips those pairs and
  still handles gripper, table and ground)

Reported per variant:

* ms/frame (whole step, CUDA graph, includes the example's IK) and ms/collide
* contacts on the brick pairs
* penetration against the exact meshes, every ``--check-every`` frames, over
  all brick-brick and brick-floor pairs: deepest, and mean of the per-check
  deepest while some pair touches
* the example's own success check (``test_final``: stack aligned within 1 cm,
  heights within 15 % of a brick) and the final height gaps

    python bench/newton_bricks.py --variants newton newton_mesh ours
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time

import numpy as np
import warp as wp


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench import rates  # noqa: E402
from bench.newton_equidistance import _solver_niter  # noqa: E402

MOD = "newton.examples.contacts.example_brick_stacking"


def _init(mod, device):
    import newton.examples  # noqa: PLC0415

    make = getattr(mod.Example, "create_parser", None) or newton.examples.create_parser
    parser = make()
    argv = ["bricks", "--viewer", "null", "--quiet"]
    if device:
        argv += ["--device", device]
    old = sys.argv
    sys.argv = argv
    try:
        return newton.examples.init(parser)
    finally:
        sys.argv = old


def make_class(base, variant, *, cell, eps, slots, method, grid_cache, select=0, fine_scale=1,
               substeps=None, collide_every=None):
    """Subclass the example: optionally drop the proxies, optionally plug in our contacts."""
    drop_proxies = variant in ("newton_mesh", "ours")
    ours = variant == "ours"

    class Bricks(base):
        def add_bricks(self, scene):
            self.mesh_shapes = []  # (shape, body)
            add_box, add_cyl, add_mesh = scene.add_shape_box, scene.add_shape_cylinder, scene.add_shape_mesh
            self.proxies_dropped = 0

            def skip_proxy(fn):
                def wrapped(*a, **k):
                    cfg = k.get("cfg")
                    if drop_proxies and cfg is not None and not cfg.is_visible:
                        self.proxies_dropped += 1
                        return -1
                    return fn(*a, **k)
                return wrapped

            def record_mesh(*a, **k):
                s = scene.shape_count
                body = k.get("body", a[0] if a else -1)
                out = add_mesh(*a, **k)
                self.mesh_shapes.append((s, int(body)))
                return out

            scene.add_shape_box = skip_proxy(add_box)
            scene.add_shape_cylinder = skip_proxy(add_cyl)
            scene.add_shape_mesh = record_mesh
            try:
                super().add_bricks(scene)
            finally:
                del scene.add_shape_box, scene.add_shape_cylinder, scene.add_shape_mesh
            # Brick-brick and brick-floor pairs (floor-floor never collide: both static).
            dyn = [s for s, b in self.mesh_shapes if b >= 0]
            static = [s for s, b in self.mesh_shapes if b < 0]
            pairs = [(a, b) for i, a in enumerate(dyn) for b in dyn[i + 1:]] + [(a, b) for a in dyn for b in static]
            self.brick_pairs = np.array(pairs, dtype=np.int32)
            if ours:
                scene.shape_collision_filter_pairs.extend((int(a), int(b)) for a, b in pairs)

        def capture(self):
            # The example collides once per frame (16 substeps).
            rates.apply(self, substeps, collide_every or (substeps or self.sim_substeps))
            if ours:
                from sdfcd.newton_adapter import EqualDistanceContacts  # noqa: PLC0415

                self.eq = EqualDistanceContacts(self.model, self.brick_pairs, cell=cell, eps=eps, method=method,
                                                slots=slots, grid_cache=grid_cache, select=select,
                                                fine_scale=fine_scale)
                self.collision_pipeline.collide(self.state_0, self.contacts)
                self.eq.collide(self.state_0, self.contacts)
                wp.synchronize()
            super().capture()

        def collide(self, state):
            self.collision_pipeline.collide(state, self.contacts)
            if ours:
                self.eq.collide(state, self.contacts)

        def simulate(self):
            rates.keep_state_buffer(self, self._substeps)

        def _substeps(self):
            for i in range(self.sim_substeps):
                if i % self.collide_every == 0:
                    self.collide(self.state_0)
                self.state_0.clear_forces()
                self.viewer.apply_forces(self.state_0)
                self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
                self.state_0, self.state_1 = self.state_1, self.state_0

    return Bricks


def run_variant(name, args, grid_cache):
    from sdfcd.newton_adapter import MeshPairReference, contact_min_separation  # noqa: PLC0415

    mod = importlib.import_module(MOD)
    cls = make_class(mod.Example, name, cell=args.cell * 1e-3, eps=args.eps, slots=args.slots,
                     method=args.method, grid_cache=grid_cache, select=args.select,
                     fine_scale=args.fine_scale, substeps=args.substeps, collide_every=args.collide_every)
    viewer, a = _init(mod, args.device)
    t0 = time.perf_counter()
    ex = cls(viewer, a)
    build_s = time.perf_counter() - t0
    model = ex.model
    pairs = ex.brick_pairs
    ref = MeshPairReference(model, pairs, max_dist=0.005)

    step_s, depths, counts, worst = 0.0, [], [], (0.0, None, -1)

    niters = []
    for f in range(args.frames):
        t0 = time.perf_counter()
        ex.step()
        wp.synchronize()
        step_s += time.perf_counter() - t0
        _it = _solver_niter(ex)
        if _it is not None:
            niters.append(float(_it.mean()))
        if args.check_every and f % args.check_every == 0:
            exact = ref.min_distance(ex.state_0)
            if (exact < 0).any():
                d = float(-exact.min())
                depths.append(d)
                if d > worst[0]:
                    worst = (d, tuple(int(x) for x in pairs[int(np.argmin(exact))]), f)
            _, cnt = contact_min_separation(model, ex.state_0, ex.contacts, pairs)
            counts.append(int(cnt.sum()))

    success, why = True, ""
    try:
        ex.test_final()
    except Exception as e:  # noqa: BLE001
        success, why = False, str(e).replace("\n", " ")
    bq = ex.state_0.body_q.numpy()
    red, green, blue = ex.brick_bodies
    bh = ex.brick_height_scaled

    reps = 50
    if wp.get_device(model.device).is_cuda:
        with wp.ScopedCapture() as cap:
            ex.collide(ex.state_0)
        wp.capture_launch(cap.graph)
        wp.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            wp.capture_launch(cap.graph)
        wp.synchronize()
        ms_collide = (time.perf_counter() - t0) * 1e3 / reps
    else:
        t0 = time.perf_counter()
        for _ in range(reps):
            ex.collide(ex.state_0)
        wp.synchronize()
        ms_collide = (time.perf_counter() - t0) * 1e3 / reps

    row = {
        "variant": name,
        "build_s": build_s,
        "proxies_dropped": int(getattr(ex, "proxies_dropped", 0)),
        "brick_pairs": int(len(pairs)),
        "ms_frame": step_s * 1e3 / args.frames,
        "solver_iters_mean": float(np.mean(niters)) if niters else float("nan"),
        "ms_collide_graph": ms_collide,
        "substeps": int(ex.sim_substeps),
        "collides_per_frame": rates.collides_per_frame(ex),
        "brick_contacts_mean": float(np.mean(counts)) if counts else float("nan"),
        "depth_mm_max": 1e3 * worst[0],
        "depth_mm_mean": 1e3 * float(np.mean(depths)) if depths else 0.0,
        "worst_pair": worst[1],
        "worst_frame": worst[2],
        "success": success,
        "why": why,
        "green_minus_blue_mm": 1e3 * float(bq[green][2] - bq[blue][2]),
        "red_minus_blue_mm": 1e3 * float(bq[red][2] - bq[blue][2]),
        "brick_height_mm": 1e3 * float(bh),
        "xy_offset_mm": [1e3 * float(np.linalg.norm(bq[green][:2] - bq[blue][:2])),
                         1e3 * float(np.linalg.norm(bq[red][:2] - bq[blue][:2]))],
    }
    if hasattr(ex, "eq"):
        res = ex.eq.detector.results()
        row["overflow"] = bool(res["overflow"] or res["block_overflow"] or res["track_overflow"])
        row["overflow_detail"] = {k: bool(res[k]) for k in ("overflow", "block_overflow", "track_overflow")}
        row["grid_mb"] = ex.eq.grid_bytes() / 2**20
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=["newton", "newton_mesh", "ours"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--frames", type=int, default=1020, help="the task schedule takes 16.5 s = 990 frames")
    ap.add_argument("--check-every", type=int, default=10)
    ap.add_argument("--cell", type=float, default=0.2, help="our grid cell [mm]")
    ap.add_argument("--eps", type=float, default=1.0e-3, help="our near-contact range [m]")
    ap.add_argument("--slots", type=int, default=128, help="our contacts per pair")
    ap.add_argument("--select", type=lambda v: v if v == "newton" else int(v), default=0,
                    help="contact selection: \"newton\" = Newton's own rule, N = our patch rule with N directions, 0 = off")
    ap.add_argument("--method", default="hierarchical")
    ap.add_argument("--fine-scale", type=int, default=1, choices=(1, 2),
                    help="2: test each surviving 2x2x2 sub-block as one cell")
    rates.add_args(ap)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    wp.init()
    grid_cache, rows = {}, []
    for v in args.variants:
        row = run_variant(v, args, grid_cache)
        rows.append(row)
        print(json.dumps(row), flush=True)

    cols = ["variant", "ms_frame", "ms_collide_graph", "solver_iters_mean", "brick_contacts_mean", "depth_mm_max", "depth_mm_mean",
            "success", "green_minus_blue_mm", "red_minus_blue_mm"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    for r in rows:
        if not r["success"]:
            print(f"{r['variant']} failed: {r['why']}")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
