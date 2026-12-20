"""Scene 4: Newton's RJ45 plug-into-socket example (VBD solver), with a scripted insertion.

The example is interactive (a gizmo drags the plug). Here the gizmo target is
scripted along the insertion axis: push in by ``--push`` mm over ``--t-in`` s,
hold, then pull back to the start. If the latch catches, the plug stays seated
when pulled. Variants:

* ``newton`` -- the example's collision as shipped (mesh SDF 128^3, gap 2 mm)
* ``newton_hydro`` -- the same with hydroelastic contact on the connector shapes
* ``ours``   -- plug-socket and latch-socket contacts from our equal-distance
  method (Newton's pipeline skips those pairs and still handles the cable and
  ground)

Reported: ms/frame (CUDA graph), one collision pass (the example collides every
substep), contacts on the connector pairs, penetration against the exact meshes,
deepest insertion, latch deflection, and whether the plug stayed latched.

    python bench/newton_rj45.py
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

MOD = "newton.examples.contacts.example_contacts_rj45_plug"


def _init(mod, device):
    import newton.examples  # noqa: PLC0415

    parser = newton.examples.create_parser()
    argv = ["rj45", "--viewer", "null", "--quiet"]
    if device:
        argv += ["--device", device]
    old = sys.argv
    sys.argv = argv
    try:
        return newton.examples.init(parser)
    finally:
        sys.argv = old


def make_class(base, variant, args, grid_cache):
    import newton  # noqa: PLC0415

    ours = variant == "ours"

    class RJ45(base):
        def __init__(self, viewer, a):
            orig_finalize = newton.ModelBuilder.finalize
            ex = self

            def finalize(builder, *r, **k):
                lab = list(builder.shape_label)
                sock = lab.index("socket")
                plug = builder.body_shapes[ex._plug_body][0]
                latch = builder.body_shapes[ex._latch_body][0]
                ex.conn_pairs = np.array([(plug, sock), (latch, sock)], dtype=np.int32)
                if ours:
                    for s0, s1 in ex.conn_pairs:
                        builder.add_shape_collision_filter_pair(int(s0), int(s1))
                return orig_finalize(builder, *r, **k)

            newton.ModelBuilder.finalize = finalize
            try:
                super().__init__(viewer, a)
            finally:
                newton.ModelBuilder.finalize = orig_finalize

        def capture(self):
            # The example collides every substep (6 per frame). With --collide-every K
            # the pipeline call inside the example's substep loop only runs every K-th time.
            rates.apply(self, args.substeps, args.collide_every)
            run = self.collision_pipeline.collide
            ex = self

            def every_k(state, contacts, *r, **k):
                if ex._substep_i % ex.collide_every == 0:
                    run(state, contacts, *r, **k)
                ex._substep_i += 1

            self._collide_once = run
            self.collision_pipeline.collide = every_k
            self._substep_i = 0
            if ours:
                from sdfcd.newton_adapter import EqualDistanceContacts  # noqa: PLC0415

                self.eq = EqualDistanceContacts(self.model, self.conn_pairs, cell=args.cell * 1e-3, eps=args.eps,
                                                slots=args.slots, method=args.method, grid_cache=grid_cache,
                                                select=args.select, fine_eps=getattr(args, "fine_eps", None), fine_scale=getattr(args, "fine_scale", 1),
                                                **point_kwargs(args))
                orig = run
                eq = self.eq

                def collide(state, contacts, *r, **k):
                    orig(state, contacts, *r, **k)
                    eq.collide(state, contacts)

                self._collide_once = collide
                run = collide
                collide(self.state_0, self.contacts)
                wp.synchronize()
            super().capture()

        def collide(self, state):
            self._collide_once(state, self.contacts)

        def simulate(self):
            self._substep_i = 0
            rates.keep_state_buffer(self, super().simulate)

        def scripted_step(self, t):
            """The example's step() with the gizmo target scripted instead of snapped to the plug."""
            push = args.push * 1e-3
            t_in, t_hold, t_out = args.t_in, args.t_hold, args.t_out
            if t < t_in:
                d = push * t / t_in
            elif t < t_in + t_hold:
                d = push
            elif t < t_in + t_hold + t_out:
                d = push * (1.0 - (t - t_in - t_hold) / t_out)
            else:
                d = 0.0
            r = self._rest_pos
            self._pick_body.assign([-1])
            self._pick_target.assign([wp.vec3(r[0], r[1] + d, r[2])])
            if self.graph:
                wp.capture_launch(self.graph)
            else:
                self.simulate()
            self.sim_time += self.frame_dt
            return d

    return RJ45


def task_check(stable, max_in_mm, final_in_mm, max_latch_deg):
    """Task success: the plug seats, the latch flexes and catches, and nothing goes through.

    Plug starts 25 mm out; seated is about 25 mm in. A latched plug stays about
    24.4 mm in after the pull-back; an unlatched one comes back out with the gizmo.
    """
    why = []
    if not stable:
        why.append("example's test_final failed")
    if max_in_mm < 24.0:
        why.append(f"did not seat (max {max_in_mm:.1f} mm)")
    if max_in_mm > 27.0:
        why.append(f"pushed through the socket (max {max_in_mm:.1f} mm)")
    if max_latch_deg < 4.0:
        why.append(f"latch did not flex ({max_latch_deg:.1f} deg)")
    if final_in_mm < 20.0:
        why.append(f"not latched after pull-back ({final_in_mm:.1f} mm)")
    return not why, "; ".join(why)


def _hinge_angle(q_plug, q_latch):
    """Latch rotation relative to the plug, signed about -x."""
    x0, y0, z0, w0 = q_plug
    x1, y1, z1, w1 = q_latch
    # q_rel = conj(q_plug) * q_latch
    w = w0 * w1 + x0 * x1 + y0 * y1 + z0 * z1
    x = w0 * x1 - x0 * w1 - y0 * z1 + z0 * y1
    return float(-2.0 * np.arctan2(x, w))


def run_variant(name, args, grid_cache):
    from sdfcd.newton_adapter import MeshPairReference, contact_min_separation  # noqa: PLC0415

    import dataclasses  # noqa: PLC0415

    mod = importlib.import_module(MOD)
    if not hasattr(mod, "_ORIG_CFG"):
        mod._ORIG_CFG = (mod.SHAPE_CFG, mod.LATCH_SHAPE_CFG)
    mod.SHAPE_CFG, mod.LATCH_SHAPE_CFG = mod._ORIG_CFG
    if name == "newton_hydro":
        # Hydroelastic contact on every shape that uses the example's configs.
        # Note: the example's VBD solver uses the shapes' ke, not hydro's
        # per-contact stiffness, so only contact generation changes.
        mod.SHAPE_CFG = dataclasses.replace(mod.SHAPE_CFG, is_hydroelastic=True, kh=args.kh)
        mod.LATCH_SHAPE_CFG = dataclasses.replace(mod.LATCH_SHAPE_CFG, is_hydroelastic=True, kh=args.kh)
    cls = make_class(mod.Example, name, args, grid_cache)
    viewer, a = _init(mod, args.device)
    t0 = time.perf_counter()
    ex = cls(viewer, a)
    build_s = time.perf_counter() - t0
    model = ex.model
    pairs = ex.conn_pairs
    ref = MeshPairReference(model, pairs, max_dist=0.003, spacing=args.ref_spacing * 1e-3)
    y_rest = float(ex._rest_pos[1])

    frames = int(round((args.t_in + args.t_hold + args.t_out + args.t_after) * ex.fps))
    step_s, depths, counts, worst = 0.0, [], [], (0.0, "", -1)
    niters = []
    max_in, max_latch, track = 0.0, 0.0, []
    rec = PoseRecorder(model.body_count, frames, model.device)
    for f in range(frames):
        t = f * ex.frame_dt
        t0 = time.perf_counter()
        target = ex.scripted_step(t)
        wp.synchronize()
        step_s += time.perf_counter() - t0
        rec.add(ex.state_0.body_q)
        _it = _solver_niter(ex)
        if _it is not None:
            niters.append(float(_it.mean()))
        bq = ex.state_0.body_q.numpy()
        ins = float(bq[ex._plug_body][1] - y_rest)
        ang = _hinge_angle(bq[ex._plug_body][3:], bq[ex._latch_body][3:])
        max_in = max(max_in, ins)
        max_latch = max(max_latch, abs(ang))
        if f % args.check_every == 0:
            exact = ref.min_distance(ex.state_0)
            if (exact < 0).any():
                d = float(-exact.min())
                depths.append(d)
                if d > worst[0]:
                    worst = (d, ["plug-socket", "latch-socket"][int(np.argmin(exact))], f)
            _, cnt = contact_min_separation(model, ex.state_0, ex.contacts, pairs)
            counts.append(int(cnt.sum()))
            track.append((round(t, 3), round(1e3 * target, 2), round(1e3 * ins, 2), round(np.degrees(ang), 1)))
    bq = ex.state_0.body_q.numpy()
    final_in = float(bq[ex._plug_body][1] - y_rest)
    ok = True
    try:
        ex.test_final()
    except AssertionError:
        ok = False
    success, why = task_check(ok, 1e3 * max_in, 1e3 * final_in, float(np.degrees(max_latch)))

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
    points = point_row(ex, frames)
    # Replay the run's poses in order (fair to methods that reuse last frame's work).
    ms_collide_replay = rec.replay_ms(ex.state_0.body_q, lambda: ex.collide(ex.state_0))

    row = {
        "variant": name,
        "build_s": build_s,
        "ms_frame": step_s * 1e3 / frames,
        "solver_iters_mean": float(np.mean(niters)) if niters else float("nan"),
        "ms_collide_graph": ms_collide,
        "ms_collide_replay": ms_collide_replay,
        **points,
        "substeps": int(ex.sim_substeps),
        "collides_per_frame": rates.collides_per_frame(ex),
        "contacts_mean": float(np.mean(counts)) if counts else float("nan"),
        "depth_mm_max": 1e3 * worst[0],
        "depth_mm_mean": 1e3 * float(np.mean(depths)) if depths else 0.0,
        "worst_pair": worst[1],
        "worst_frame": worst[2],
        "max_insertion_mm": 1e3 * max_in,
        "final_insertion_mm": 1e3 * final_in,
        "max_latch_deg": float(np.degrees(max_latch)),
        "stable": ok,
        "success": success,
        "why": why,
        "track_t_target_ins_latch": track,
    }
    if hasattr(ex, "eq"):
        res = ex.eq.detector.results()
        row["overflow"] = bool(res["overflow"] or res["block_overflow"] or res["track_overflow"])
        row["overflow_detail"] = {k: bool(res[k]) for k in ("overflow", "block_overflow", "track_overflow")}
        row["grid_mb"] = ex.eq.grid_bytes() / 2**20
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=["newton", "ours"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--push", type=float, default=30.0, help="gizmo travel into the socket [mm] (plug starts 25 mm out)")
    ap.add_argument("--t-in", type=float, default=1.5)
    ap.add_argument("--t-hold", type=float, default=0.5)
    ap.add_argument("--t-out", type=float, default=1.0)
    ap.add_argument("--t-after", type=float, default=0.5)
    ap.add_argument("--check-every", type=int, default=5)
    ap.add_argument("--cell", type=float, default=0.1, help="our grid cell [mm]")
    ap.add_argument("--fine-scale", type=int, default=1, choices=(1, 2),
                    help="2: test each surviving 2x2x2 sub-block as one cell")
    ap.add_argument("--eps", type=float, default=1.0e-3)
    ap.add_argument("--slots", type=int, default=64)
    ap.add_argument("--select", type=lambda v: v if v == "newton" else int(v), default=0,
                    help="contact selection: \"newton\" = Newton's own rule, N = our patch rule with N directions, 0 = off")
    ap.add_argument("--method", default="hierarchical")
    ap.add_argument("--fine-eps", type=float, default=None, help="[m] full resolution only where gap < this")
    ap.add_argument("--ref-spacing", type=float, default=0.1, help="exact-mesh sample spacing [mm]")
    rates.add_args(ap)
    ap.add_argument("--kh", type=float, default=1.0e10, help="hydroelastic kh for newton_hydro [N/m^3]")
    add_point_args(ap)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    wp.init()
    grid_cache, rows = {}, []
    for v in args.variants:
        row = run_variant(v, args, grid_cache)
        rows.append(row)
        print(json.dumps({k: v_ for k, v_ in row.items() if k != "track_t_target_ins_latch"}), flush=True)
        print("t, target mm, insertion mm, latch deg:", row["track_t_target_ins_latch"][::4], flush=True)
    cols = ["variant", "ms_frame", "ms_collide_graph", "ms_collide_replay", "solver_iters_mean", "contacts_mean", "depth_mm_max", "depth_mm_mean",
            "max_insertion_mm", "final_insertion_mm", "max_latch_deg", "success"]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(f"{r.get(c, float('nan')):.3f}" if isinstance(r.get(c), float) else str(r.get(c, "")) for c in cols) + " |")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
