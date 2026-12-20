"""Scene 3: Newton's Franka Panda pick-and-place with hydroelastic contacts, against ours.

Newton's ``robot_panda_hydro`` example picks a pen (capsule) or a cube from a
table and drops it into a cup. Hand, fingers, finger pads, table, object and cup
all use hydroelastic contacts (compliant, kh = 1e11 Pa/m, 64^3 SDFs). Variants:

* ``newton_hydro`` -- the example as shipped
* ``ours``         -- every pair that involves the object or the cup (with the
  hand, fingers, pads, table, cup, object) comes from our equal-distance method
  as rigid contacts; Newton's pipeline skips those pairs and keeps the rest
  (robot vs table, ground)

Reported per variant: ms/frame (CUDA graph, includes IK), one collision pass,
contacts on our pairs, penetration against the exact geometry on those pairs
(every ``--check-every`` frames), the example's own checks (pen kept level
while carried, object lifted 15 cm, object ends in the upright cup).

    python bench/newton_panda.py --scene pen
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
from bench.newton_equidistance import _solver_niter, add_point_args, point_kwargs, point_row  # noqa: E402
from bench.replay import PoseRecorder  # noqa: E402

MOD = "newton.examples.robot.example_robot_panda_hydro"


def _init(mod, args):
    import newton.examples  # noqa: PLC0415

    parser = mod.Example.create_parser()
    argv = ["panda", "--viewer", "null", "--quiet", "--test", "--scene", args.scene,
            "--world-count", str(args.world_count)]
    if args.device:
        argv += ["--device", args.device]
    old = sys.argv
    sys.argv = argv
    try:
        return newton.examples.init(parser)
    finally:
        sys.argv = old


def make_class(base, variant, args, grid_cache):
    import newton  # noqa: PLC0415

    ours = variant == "ours"

    class Panda(base):
        def __init__(self, viewer, a):
            import newton.solvers as ns  # noqa: PLC0415

            orig_rep = newton.ModelBuilder.replicate
            orig_solver = ns.SolverMuJoCo
            ex = self
            ex.pair_list = []

            def replicate(scene, builder, world_count, *r, **k):
                # Pairs inside one world: object or cup against every other hydroelastic shape.
                hydro = int(newton.ShapeFlags.HYDROELASTIC)
                coll = int(newton.ShapeFlags.COLLIDE_SHAPES)
                hs = [s for s in range(builder.shape_count)
                      if int(builder.shape_flags[s]) & hydro and int(builder.shape_flags[s]) & coll]
                movers = {b for b in (ex.object_body_local, ex.cup_body_local) if b is not None}
                local = []
                for i, s0 in enumerate(hs):
                    for s1 in hs[i + 1:]:
                        b0, b1 = builder.shape_body[s0], builder.shape_body[s1]
                        if b0 != b1 and (b0 in movers or b1 in movers):
                            # The mover first, so contacts read "object on X".
                            local.append((s0, s1) if b0 in movers else (s1, s0))
                if ours:
                    builder.shape_collision_filter_pairs.extend(local)
                base_shape = scene.shape_count
                ex.pair_list = [(base_shape + w * builder.shape_count + a_, base_shape + w * builder.shape_count + b_)
                                for w in range(world_count) for a_, b_ in local]
                return orig_rep(scene, builder, world_count, *r, **k)

            n_pairs_world = [0]

            class Sized(orig_solver):
                def __init__(s, model, **k):
                    if ours:
                        need = n_pairs_world[0] * args.slots + 200
                        k["nconmax"] = max(k.get("nconmax") or 0, need)
                        k["njmax"] = max(k.get("njmax") or 0, 3 * need)
                    super().__init__(model, **k)

            orig_finalize = newton.ModelBuilder.finalize

            def finalize(scene, *r, **k):
                m = orig_finalize(scene, *r, **k)
                n_pairs_world[0] = len(ex.pair_list) // max(1, a.world_count)
                return m

            newton.ModelBuilder.replicate = replicate
            newton.ModelBuilder.finalize = finalize
            ns.SolverMuJoCo = Sized
            try:
                super().__init__(viewer, a)
            finally:
                newton.ModelBuilder.replicate = orig_rep
                newton.ModelBuilder.finalize = orig_finalize
                ns.SolverMuJoCo = orig_solver

        def capture(self):
            # The example: 10 substeps, collision every 2nd.
            rates.apply(self, args.substeps, args.collide_every, attr="collide_substeps")
            self.eq_pairs = np.array(self.pair_list, dtype=np.int32).reshape(-1, 2)
            if ours:
                from sdfcd.newton_adapter import EqualDistanceContacts  # noqa: PLC0415

                self.eq = EqualDistanceContacts(self.model, self.eq_pairs, cell=args.cell * 1e-3, eps=args.eps,
                                                slots=args.slots, method=args.method, grid_cache=grid_cache,
                                                select=args.select, fine_eps=getattr(args, "fine_eps", None), stiffness=args.stiffness,
                                                reduce=False if args.reduce == "none" else "early",
                                                late_refine=getattr(args, "late_refine", False), fine_scale=getattr(args, "fine_scale", 1),
                                                **point_kwargs(args))
                self.collide(self.state_0)
                wp.synchronize()
            super().capture()

        def collide(self, state):
            self.collision_pipeline.collide(state, self.contacts)
            if ours:
                self.eq.collide(state, self.contacts)

        def simulate(self):
            rates.keep_state_buffer(self, self._substeps)

        def _substeps(self):
            self.state_0.clear_forces()
            self.state_1.clear_forces()
            for i in range(self.sim_substeps):
                if i % self.collide_substeps == 0:
                    self.collide(self.state_0)
                self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
                self.state_0, self.state_1 = self.state_1, self.state_0

    return Panda


def run_variant(name, args, grid_cache):
    from sdfcd.newton_adapter import MeshPairReference, contact_min_separation  # noqa: PLC0415

    mod = importlib.import_module(MOD)
    cls = make_class(mod.Example, name, args, grid_cache)
    viewer, a = _init(mod, args)
    t0 = time.perf_counter()
    ex = cls(viewer, a)
    build_s = time.perf_counter() - t0
    model = ex.model
    pairs = ex.eq_pairs
    ref = MeshPairReference(model, pairs, max_dist=0.005, spacing=args.ref_spacing * 1e-3)
    labels = []
    sb = model.shape_body.numpy()
    for s0, s1 in pairs[: len(pairs) // max(1, ex.world_count)]:
        lab = [model.body_label[b].split("/")[-1] if b >= 0 else "static" for b in (sb[s0], sb[s1])]
        labels.append(f"{lab[0]}-{lab[1]}")

    # Grip force: per frame, for contacts between the object and each finger side
    # (finger or pad bodies of world 0), sum of stiffness * penetration [N] (the
    # spring force the solver is asked to apply), contact count, and deepest overlap.
    blab = [str(lb).split("/")[-1].lower() for lb in model.body_label]
    bpw = getattr(ex, "bodies_per_world", len(blab))
    side = {}
    for b in range(min(bpw, len(blab))):
        if "left" in blab[b] and ("finger" in blab[b] or "pad" in blab[b]):
            side[b] = 0
        elif "right" in blab[b] and ("finger" in blab[b] or "pad" in blab[b]):
            side[b] = 1
    obj = ex.object_body_local
    grip_trace = []  # (t, F_left, F_right, n_left, n_right, depth_mm_max)
    act_trace = []  # (t, actuator forces of world 0): what the gripper really squeezes with

    def act_sample():
        d = getattr(getattr(ex, "solver", None), "mjw_data", None)
        if d is None or not hasattr(d, "actuator_force"):
            return
        a = d.actuator_force.numpy()
        a = a[0] if a.ndim == 2 else a
        act_trace.append([float(ex.sim_time)] + [float(x) for x in a])

    def grip_sample():
        c = ex.contacts
        if getattr(c, "rigid_contact_stiffness", None) is None:
            return
        n = min(int(c.rigid_contact_count.numpy()[0]), c.rigid_contact_max)
        if n == 0:
            grip_trace.append((float(ex.sim_time), 0.0, 0.0, 0, 0, 0.0))
            act_sample()
            return
        s0 = c.rigid_contact_shape0.numpy()[:n]
        s1 = c.rigid_contact_shape1.numpy()[:n]
        b0, b1 = sb[s0], sb[s1]
        sel0 = (b0 == obj) & np.isin(b1, list(side))
        sel1 = (b1 == obj) & np.isin(b0, list(side))
        sel = sel0 | sel1
        F, N, dmax = [0.0, 0.0], [0, 0], 0.0
        if sel.any():
            bq = ex.state_0.body_q.numpy()

            def world(b, pt):
                out = np.empty_like(pt)
                for i in range(len(b)):
                    if b[i] < 0:
                        out[i] = pt[i]
                    else:
                        q = bq[b[i]]
                        out[i] = np.asarray(wp.transform_point(wp.transform(q[:3], q[3:]), wp.vec3(*pt[i])))
                return out

            idx = np.nonzero(sel)[0]
            p0 = world(b0[idx], c.rigid_contact_point0.numpy()[idx])
            p1 = world(b1[idx], c.rigid_contact_point1.numpy()[idx])
            nrm = c.rigid_contact_normal.numpy()[idx]
            sep = np.einsum("ij,ij->i", nrm, p1 - p0) - c.rigid_contact_margin0.numpy()[idx] - c.rigid_contact_margin1.numpy()[idx]
            k = c.rigid_contact_stiffness.numpy()[idx]
            pen = np.maximum(-sep, 0.0)
            fing = np.where(sel0[idx], b1[idx], b0[idx])
            for j in range(len(idx)):
                sd = side[int(fing[j])]
                F[sd] += float(k[j] * pen[j])
                N[sd] += int(pen[j] > 0)
            dmax = 1e3 * float(pen.max())
        grip_trace.append((float(ex.sim_time), F[0], F[1], N[0], N[1], dmax))
        act_sample()

    step_s, depths, counts, worst, post_err = 0.0, [], [], (0.0, "", -1), ""

    niters = []
    tilt_trace = []  # (time, pen axis angle from horizontal [deg]) in world 0
    rec = PoseRecorder(model.body_count, args.frames, model.device)
    for f in range(args.frames):
        t0 = time.perf_counter()
        ex.step()
        wp.synchronize()
        step_s += time.perf_counter() - t0
        rec.add(ex.state_0.body_q)
        _it = _solver_niter(ex)
        if _it is not None:
            niters.append(float(_it.mean()))
        q0 = ex.state_0.body_q.numpy()[ex.object_body_local]
        az = abs(1.0 - 2.0 * (q0[3] ** 2 + q0[4] ** 2))
        tilt_trace.append((float(ex.sim_time), float(np.degrees(np.arcsin(min(1.0, az))))))
        if args.grip:
            grip_sample()
        try:
            ex.test_post_step()
        except AssertionError as e:
            post_err = post_err or f"frame {f}: {e}"
        if args.check_every and f % args.check_every == 0:
            exact = ref.min_distance(ex.state_0)
            if (exact < 0).any():
                d = float(-exact.min())
                depths.append(d)
                if d > worst[0]:
                    worst = (d, labels[int(np.argmin(exact)) % len(labels)], f)
            _, cnt = contact_min_separation(model, ex.state_0, ex.contacts, pairs)
            counts.append(int(cnt.sum()))

    success, why = not post_err, post_err
    try:
        ex.test_final()
    except AssertionError as e:
        success, why = False, (why + " | " if why else "") + str(e)

    reps = 50
    with wp.ScopedCapture() as cap:
        ex.collide(ex.state_0)
    wp.capture_launch(cap.graph)
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        wp.capture_launch(cap.graph)
    wp.synchronize()
    ms_collide = (time.perf_counter() - t0) * 1e3 / reps
    points = point_row(ex, args.frames)
    # Replay the run's poses in order (fair to methods that reuse last frame's work).
    ms_collide_replay = rec.replay_ms(ex.state_0.body_q, lambda: ex.collide(ex.state_0))

    row = {
        "variant": name,
        "scene": args.scene,
        "worlds": int(ex.world_count),
        "build_s": build_s,
        "pairs_per_world": labels,
        "ms_frame": step_s * 1e3 / args.frames,
        "solver_iters_mean": float(np.mean(niters)) if niters else float("nan"),
        "ms_collide_graph": ms_collide,
        "ms_collide_replay": ms_collide_replay,
        **points,
        "substeps": int(ex.sim_substeps),
        "collides_per_frame": rates.collides_per_frame(ex, "collide_substeps"),
        "contacts_mean": float(np.mean(counts)) if counts else float("nan"),
        "depth_mm_max": 1e3 * worst[0],
        "depth_mm_mean": 1e3 * float(np.mean(depths)) if depths else 0.0,
        "worst_pair": worst[1],
        "worst_frame": worst[2],
        "max_lift_mm": 1e3 * float(max(ex.object_max_z) - ex.object_pos[2]),
        "success": success,
        "why": why,
        "tilt_trace": tilt_trace,
        "grip_trace": grip_trace,
        "act_trace": act_trace,
        "grip_sides": {str(b): v for b, v in side.items()},
        "lift_start_s": float(getattr(ex, "first_lift_start", float("nan"))),
        "release_start_s": float(getattr(ex, "first_release_start", float("nan"))),
    }
    if hasattr(ex, "eq"):
        res = ex.eq.detector.results()
        row["overflow"] = bool(res["overflow"] or res["block_overflow"] or res["track_overflow"])
        row["overflow_detail"] = {k: bool(res[k]) for k in ("overflow", "block_overflow", "track_overflow")}
        row["grid_mb"] = ex.eq.grid_bytes() / 2**20
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=["newton_hydro", "ours"])
    ap.add_argument("--scene", default="pen", choices=["pen", "cube"])
    ap.add_argument("--world-count", type=int, default=1)
    ap.add_argument("--device", default=None)
    ap.add_argument("--frames", type=int, default=720)
    ap.add_argument("--check-every", type=int, default=10)
    ap.add_argument("--cell", type=float, default=1.0, help="our grid cell [mm] (Newton's SDFs here: 64^3)")
    ap.add_argument("--fine-scale", type=int, default=1, choices=(1, 2),
                    help="2: test each surviving 2x2x2 sub-block as one cell")
    ap.add_argument("--eps", type=float, default=2.0e-3, help="our near-contact range [m]")
    ap.add_argument("--slots", type=int, default=32, help="our contacts per pair")
    ap.add_argument("--select", type=lambda v: v if v == "newton" else int(v), default=0,
                    help="contact selection: \"newton\" = Newton's own rule, N = our patch rule with N directions, 0 = off")
    ap.add_argument("--method", default="hierarchical")
    ap.add_argument("--fine-eps", type=float, default=None, help="[m] full resolution only where gap < this")
    ap.add_argument("--reduce", default="early", choices=["early", "none"], help="none: no binning before --select")
    ap.add_argument("--late-refine", nargs="?", const=True, default=False, choices=[True, "overlap"],
                    help="select raw candidates, refine only the kept ones (overlap: finish overlapping ones first)")
    ap.add_argument("--stiffness", default=None, choices=["hydro"],
                    help="hydro: per-contact stiffness from kh and patch area, like Newton's hydroelastic contacts")
    ap.add_argument("--ref-spacing", type=float, default=1.0, help="exact-geometry sample spacing [mm]")
    rates.add_args(ap)
    ap.add_argument("--grip", action="store_true", help="record per-frame finger-object spring force (stiffness x overlap)")
    add_point_args(ap)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    wp.init()
    grid_cache, rows = {}, []
    for v in args.variants:
        row = run_variant(v, args, grid_cache)
        rows.append(row)
        print(json.dumps(row), flush=True)
    cols = ["variant", "ms_frame", "ms_collide_graph", "ms_collide_replay", "solver_iters_mean", "contacts_mean", "depth_mm_max", "depth_mm_mean",
            "max_lift_mm", "success"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(f"{r.get(c, float('nan')):.3f}" if isinstance(r.get(c), float) else str(r.get(c, "")) for c in cols) + " |")
    for r in rows:
        if not r["success"]:
            print(f"{r['variant']} failed: {r['why']}")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
