"""Phase 1, step 2: our equal-distance method inside Newton, against Newton's own SDF collision.

The scene is Newton's nut-and-bolt example (IsaacGymEnvs M20 loose assets).
Every variant uses the same solver (MuJoCo-Warp, Newton's default for this
example), the same frame rate and substeps, and the same ground handling
(Newton's pipeline). Only the nut-bolt collision changes:

* ``newton_sdf``   -- Newton's mesh-vs-SDF contacts (example as shipped, 512^3 sparse SDF)
* ``newton_hydro`` -- Newton's hydroelastic contacts (its own example, 128^3 SDF, 4 substeps)
* ``ours_<method>_<cell>`` -- our equal-distance search on a dense grid of that cell
  size, reduced to ``--slots`` contacts per pair and appended to Newton's
  contact buffer. Newton's pipeline skips the nut-bolt pair in these runs.

Reported per variant:

* ms/frame: whole step (collision + all substeps), CUDA graph as in the example
* ms/collide: one collision pass (Newton pipeline, plus ours where used)
* ms/ours: our narrow phase alone (detection + reduction + append)
* contacts per nut-bolt pair
* accuracy, sampled every ``--check-every`` frames at the current pose:
  - ref depth: deepest vertex penetration against the exact meshes (how far the
    solver let the parts sink into each other with this collision method)
  - |err|: |reported min separation - exact-mesh min distance| while touching
  - missed: samples where the exact meshes overlap but no contact is reported
* nut rotation and descent after the run (the example's own success check:
  the nut should turn and move down the thread)

    python bench/newton_equidistance.py --world-count 1 --frames 240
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

SDF_MOD = "newton.examples.contacts.example_nut_bolt_sdf"
HYDRO_MOD = "newton.examples.contacts.example_nut_bolt_hydro"


def _init(mod, world_count, device, solver="mujoco"):
    import newton.examples  # noqa: PLC0415

    parser = mod.Example.create_parser()
    known = {o for a in parser._actions for o in a.option_strings}
    argv = ["nut_bolt", "--viewer", "null", "--quiet"]
    if device:
        argv += ["--device", device]
    if world_count:
        argv += ["--world-count", str(world_count)]
    if solver and "--solver" in known:
        argv += ["--solver", solver]
    old = sys.argv
    sys.argv = argv
    try:
        return newton.examples.init(parser)
    finally:
        sys.argv = old


def nut_bolt_shape_pairs(model):
    """(nut shape, bolt shape) per assembly, from body labels."""
    labels = list(model.body_label)
    shape_body = model.shape_body.numpy()
    first_shape = {}
    for s, b in enumerate(shape_body):
        if b >= 0 and b not in first_shape:
            first_shape[int(b)] = s
    pairs = []
    for b, lab in enumerate(labels):
        tail = lab.rsplit("/", 1)[-1]
        if tail.startswith("nut_"):
            # bolt with the same suffix in the same world: the body just before the nut
            bolt = b - 1
            assert labels[bolt].rsplit("/", 1)[-1].startswith("bolt_"), (labels[bolt], lab)
            pairs.append((first_shape[b], first_shape[bolt]))
    return np.array(pairs, dtype=np.int32)


def make_ours_class(base, *, method, cell, eps, slots, grid_cache, bin_size=None, normal_bins=True,
                    reduce="early", subcull=True, select=0, fine_eps=None, fine_scale=1, points=None):
    from sdfcd.newton_adapter import EqualDistanceContacts  # noqa: PLC0415

    # MuJoCo-Warp needs constraint rows for every contact (3 per elliptic-cone
    # contact). The example sizes them for Newton's ~80 contacts per pair
    # (njmax 500 per world); with more slots rows would be dropped silently
    # ("nefc overflow"), so raise the budget for our variant only.
    rows_needed = 3 * slots + 200

    class Ours(base):
        def __init__(self, *a, **kw):
            import newton.solvers as ns  # noqa: PLC0415

            orig = ns.SolverMuJoCo

            class Sized(orig):
                def __init__(s, model, **k):
                    if k.get("njmax") is not None:
                        k["njmax"] = max(k["njmax"], rows_needed)
                    super().__init__(model, **k)

            ns.SolverMuJoCo = Sized
            try:
                super().__init__(*a, **kw)
            finally:
                ns.SolverMuJoCo = orig

        def _build_nut_bolt_scene(self):
            wb = super()._build_nut_bolt_scene()
            # Newton's pipeline must skip nut-bolt pairs; we provide those contacts.
            sb = list(wb.shape_body)
            labels = list(wb.body_label)
            shape_of = {}
            for s, b in enumerate(sb):
                shape_of.setdefault(b, s)
            for b, lab in enumerate(labels):
                if lab.startswith("nut_"):
                    wb.shape_collision_filter_pairs.append((shape_of[b - 1], shape_of[b]))
            return wb

        def capture(self):
            self.eq_pairs = nut_bolt_shape_pairs(self.model)
            self.eq = EqualDistanceContacts(self.model, self.eq_pairs, cell=cell, eps=eps, method=method,
                                            slots=slots, grid_cache=grid_cache, bin_size=bin_size,
                                            normal_bins=normal_bins, reduce=reduce, subcull=subcull,
                                            select=select, fine_eps=fine_eps, fine_scale=fine_scale,
                                            **(points or {}))
            # Load all kernels before graph capture.
            self.collision_pipeline.collide(self.state_0, self.contacts)
            self.eq.collide(self.state_0, self.contacts)
            wp.synchronize()
            if wp.get_device(self.model.device).is_cuda:
                super().capture()
            else:
                self.graph = None
                self.use_graph = False

        def collide(self, state):
            self.collision_pipeline.collide(state, self.contacts)
            self.eq.collide(state, self.contacts)

        def simulate(self):
            need_state_copy = self.use_graph and self.sim_substeps % 2 == 1
            self.collide(self.state_0)
            for i in range(self.sim_substeps):
                self.state_0.clear_forces()
                self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
                if need_state_copy and i == self.sim_substeps - 1:
                    self.state_0.assign(self.state_1)
                else:
                    self.state_0, self.state_1 = self.state_1, self.state_0

    return Ours


def make_uniform_class(base, substeps, collide_every):
    """Run any variant with the same substep count and collision rate.

    Newton's examples differ (SDF: 5 substeps, collide once per frame; hydro:
    4 substeps, collide every 2), so per-frame times are not like for like.
    """

    class Uniform(base):
        def capture(self):
            if substeps:
                self.sim_substeps = substeps
                self.sim_dt = self.frame_dt / substeps
            self.collide_every = collide_every or self.sim_substeps
            super().capture()

        def _collide_all(self, state):
            if hasattr(self, "eq"):
                self.collide(state)
            else:
                self.collision_pipeline.collide(state, self.contacts)

        def simulate(self):
            n = self.sim_substeps
            need_state_copy = getattr(self, "use_graph", True) and n % 2 == 1
            for i in range(n):
                if i % self.collide_every == 0:
                    self._collide_all(self.state_0)
                self.state_0.clear_forces()
                self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
                if need_state_copy and i == n - 1:
                    self.state_0.assign(self.state_1)
                else:
                    self.state_0, self.state_1 = self.state_1, self.state_0

    return Uniform


def _solver_niter(ex):
    """MuJoCo solver iterations of the last substep, per world (None for other solvers)."""
    d = getattr(getattr(ex, "solver", None), "mjw_data", None)
    if d is None or not hasattr(d, "solver_niter"):
        return None
    return d.solver_niter.numpy()


def _quat_angle(q0, q1):
    d = np.abs(np.sum(q0 * q1, axis=-1)).clip(0, 1)
    return 2 * np.arccos(d)


def point_kwargs(args) -> dict:
    """Options of the points method (contact-point tracking), in metres."""
    kw = {}
    if getattr(args, "track_margin", None) is not None:
        kw["track_margin"] = args.track_margin * 1e-3
    if getattr(args, "point_tol", None) is not None:
        kw["point_tol"] = args.point_tol * 1e-3
    if getattr(args, "point_refine", None) is not None:
        kw["point_refine"] = args.point_refine
    return kw


def add_point_args(ap):
    ap.add_argument("--track-margin", type=float, default=None,
                    help="points method: re-search a pair after this much relative motion [mm] (default 2 cells)")
    ap.add_argument("--point-tol", type=float, default=None,
                    help="points method: re-refine a point after B moved this far past it [mm] (default 0.1 cell)")
    ap.add_argument("--point-refine", type=int, default=None, help="points method: refinement iterations on re-refine")


def point_row(ex, frames: int) -> dict:
    """How much work the points method skipped (totals over the run)."""
    st = ex.eq.detector.point_stats() if hasattr(ex, "eq") else {}
    if not st:
        return {}
    n_pairs = ex.eq.detector.n_pairs
    done = st["points_refined"] + st["points_skipped"]
    return {"point_stats": st,
            "searched_pair_frac": st["pair_searches"] / max(1, st["frames"] * n_pairs),
            "refined_point_frac": st["points_refined"] / max(1, done)}


def scale_density(mod, k):
    """Make the parts k times denser (k times the load on the threads); returns an undo function."""
    import dataclasses  # noqa: PLC0415

    orig = mod.SHAPE_CFG
    if k and k != 1.0:
        mod.SHAPE_CFG = dataclasses.replace(orig, density=orig.density * k)

    def undo():
        mod.SHAPE_CFG = orig

    return undo


def run_variant(name, args, grid_cache):
    import newton.examples  # noqa: F401, PLC0415

    from sdfcd.newton_adapter import MeshPairReference, contact_min_separation  # noqa: PLC0415

    if name == "newton_hydro":
        mod = importlib.import_module(HYDRO_MOD)
        cls = mod.Example
    else:
        mod = importlib.import_module(SDF_MOD)
        cls = mod.Example
        if name.startswith("ours_"):
            _, method, cell_mm = name.split("_")
            cls = make_ours_class(mod.Example, method=method, cell=float(cell_mm) * 1e-3, eps=args.eps,
                                  slots=args.slots, grid_cache=grid_cache, bin_size=args.bin,
                                  normal_bins=not args.no_normal_bins, reduce=False if args.reduce == "none" else args.reduce,
                                  subcull=not args.no_subcull, select=args.select,
                                  fine_eps=args.fine_eps, fine_scale=args.fine_scale, points=point_kwargs(args))
    if args.substeps or args.collide_every:
        cls = make_uniform_class(cls, args.substeps, args.collide_every)
    viewer, a = _init(mod, args.world_count, args.device)
    undo = scale_density(mod, args.density_scale)
    t0 = time.perf_counter()
    try:
        ex = cls(viewer, a)
    finally:
        undo()
    build_s = time.perf_counter() - t0
    model = ex.model
    pairs = nut_bolt_shape_pairs(model)
    ref = MeshPairReference(model, pairs)
    shape_body = model.shape_body.numpy()
    nut_bodies = shape_body[pairs[:, 0]]

    def collide_now():
        if hasattr(ex, "eq"):
            ex.collide(ex.state_0)
        else:
            ex.collision_pipeline.collide(ex.state_0, ex.contacts)

    for _ in range(args.warmup):
        ex.step()
    wp.synchronize()
    from bench.replay import PoseRecorder  # noqa: PLC0415

    rec = PoseRecorder(model.body_count, args.frames, model.device)
    q_start = ex.state_0.body_q.numpy()[nut_bodies].copy()

    step_s = 0.0
    depths, errs, missed, touching, counts, niters = [], [], 0, 0, [], []
    for f in range(args.frames):
        t0 = time.perf_counter()
        ex.step()
        wp.synchronize()
        step_s += time.perf_counter() - t0
        rec.add(ex.state_0.body_q)
        it = _solver_niter(ex)
        if it is not None:
            niters.append(float(it.mean()))
        if args.check_every and f % args.check_every == 0:
            collide_now()
            exact = ref.min_distance(ex.state_0)
            rep, cnt = contact_min_separation(model, ex.state_0, ex.contacts, pairs)
            counts.append(cnt.mean())
            depths.append(max(0.0, -exact.min()))
            for e, r in zip(exact, rep):
                if e < -args.miss_tol:
                    touching += 1
                    if np.isnan(r) or r > 0:
                        missed += 1
                    else:
                        errs.append(abs(r - e))
    q_end = ex.state_0.body_q.numpy()[nut_bodies]
    points = point_row(ex, args.frames)

    reps = max(10, args.frames // 4)
    collide_now()
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        collide_now()
    wp.synchronize()
    ms_collide = (time.perf_counter() - t0) * 1e3 / reps
    # The frame loop runs as a CUDA graph; time collision the same way, so
    # Python launch overhead (large for Newton's many small kernels) is excluded.
    ms_collide_graph = float("nan")
    ms_ours_graph = float("nan")
    if wp.get_device(model.device).is_cuda:
        def graph_ms(fn):
            with wp.ScopedCapture() as cap:
                fn()
            wp.capture_launch(cap.graph)
            wp.synchronize()
            t0 = time.perf_counter()
            for _ in range(reps):
                wp.capture_launch(cap.graph)
            wp.synchronize()
            return (time.perf_counter() - t0) * 1e3 / reps

        ms_collide_graph = graph_ms(collide_now)
        if hasattr(ex, "eq"):
            ms_ours_graph = graph_ms(lambda: ex.eq.collide(ex.state_0, ex.contacts))
    ms_ours = float("nan")
    if hasattr(ex, "eq"):
        t0 = time.perf_counter()
        for _ in range(reps):
            ex.eq.collide(ex.state_0, ex.contacts)
        wp.synchronize()
        ms_ours = (time.perf_counter() - t0) * 1e3 / reps

    # Replay the run's poses in order (fair to methods that reuse last frame's work).
    ms_collide_replay = rec.replay_ms(ex.state_0.body_q, collide_now)
    ms_ours_replay = (rec.replay_ms(ex.state_0.body_q, lambda: ex.eq.collide(ex.state_0, ex.contacts))
                      if hasattr(ex, "eq") else float("nan"))

    row = {
        "variant": name,
        "worlds": int(getattr(ex, "world_count", 1)),
        "substeps": int(ex.sim_substeps),
        "collides_per_frame": int(-(-ex.sim_substeps // getattr(ex, "collide_every", ex.sim_substeps)))
        if args.substeps or args.collide_every else None,
        "solver_iters_mean": float(np.mean(niters)) if niters else float("nan"),
        "solver_iters_max": float(np.max(niters)) if niters else float("nan"),
        "build_s": build_s,
        "ms_frame": step_s * 1e3 / args.frames,
        "ms_collide": ms_collide,
        "ms_ours": ms_ours,
        "ms_collide_graph": ms_collide_graph,
        "ms_ours_graph": ms_ours_graph,
        "ms_collide_replay": ms_collide_replay,
        "ms_ours_replay": ms_ours_replay,
        **points,
        "contacts_per_pair": float(np.mean(counts)) if counts else float("nan"),
        "ref_depth_mm_max": 1e3 * float(np.max(depths)) if depths else float("nan"),
        "ref_depth_mm_mean": 1e3 * float(np.mean(depths)) if depths else float("nan"),
        "err_mm": 1e3 * float(np.mean(errs)) if errs else float("nan"),
        "missed": f"{missed}/{touching}",
        "nut_turn_deg": float(np.degrees(_quat_angle(q_start[:, 3:], q_end[:, 3:])).mean()),
        "nut_drop_mm": 1e3 * float((q_start[:, 2] - q_end[:, 2]).mean()),
        "nut_turn_deg_per_world": [round(float(x), 1) for x in np.degrees(_quat_angle(q_start[:, 3:], q_end[:, 3:]))],
        "nut_drop_mm_per_world": [round(1e3 * float(x), 2) for x in (q_start[:, 2] - q_end[:, 2])],
        # A nut that stays on the thread settles a few mm (5-10 mm here, depending on the
        # method); one that drops more than --fail-drop has slid down off the thread.
        "density_scale": args.density_scale,
        "worlds_failed": int(np.sum((q_start[:, 2] - q_end[:, 2]) > args.fail_drop)),
    }
    if hasattr(ex, "eq"):
        row["grid_mb"] = ex.eq.grid_bytes() / 2**20
        res = ex.eq.detector.results()
        row["overflow"] = bool(res["overflow"] or res["block_overflow"] or res["track_overflow"])
        row["overflow_detail"] = {k: bool(res[k]) for k in ("overflow", "block_overflow", "track_overflow")}
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+",
                    default=["newton_sdf", "newton_hydro", "ours_hierarchical_0.5", "ours_hierarchical_0.25",
                             "ours_tracked_0.25"],
                    help="newton_sdf, newton_hydro, ours_<brute|hierarchical|tracked>_<cell in mm>")
    ap.add_argument("--world-count", type=int, default=1)
    ap.add_argument("--device", default=None)
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--check-every", type=int, default=10)
    ap.add_argument("--eps", type=float, default=1.0e-3, help="report contacts with gap <= eps [m]")
    ap.add_argument("--slots", type=int, default=128, help="contacts kept per pair after reduction")
    ap.add_argument("--select", type=lambda v: v if v == "newton" else int(v), default=0,
                    help="contact selection: \"newton\" = Newton's own rule, N = our patch rule with N directions, 0 = off")
    ap.add_argument("--bin", type=float, default=None, help="reduction bin size [m] (default 4 cells)")
    ap.add_argument("--no-normal-bins", action="store_true", help="bin contacts by position only")
    ap.add_argument("--no-subcull", action="store_true", help="test every cell of a queued block (no 2x2x2 cull)")
    ap.add_argument("--reduce", default="early", choices=["early", "late", "none"],
                    help="none: no binning before --select (selection sees every candidate)")
    ap.add_argument("--miss-tol", type=float, default=1.0e-5,
                    help="count a sample as touching only if the exact meshes overlap by more than this [m]")
    ap.add_argument("--fine-scale", type=int, default=1, choices=(1, 2),
                    help="2: test each surviving 2x2x2 sub-block as one cell (4x fewer candidates)")
    ap.add_argument("--fine-eps", type=float, default=None, help="[m] full resolution only where gap < this")
    ap.add_argument("--substeps", type=int, default=None,
                    help="same substep count for every variant (default: each example's own)")
    ap.add_argument("--collide-every", type=int, default=None,
                    help="collide every K substeps for every variant (default: once per frame when --substeps is set)")
    add_point_args(ap)
    ap.add_argument("--density-scale", type=float, default=1.0,
                    help="make nut and bolt this many times denser (more load on the threads)")
    ap.add_argument("--fail-drop", type=float, default=0.030,
                    help="[m] a world fails if its nut drops more than this (slid off the thread)")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    wp.config.quiet = True

    rows, cache = [], {}
    for v in args.variants:
        try:
            r = run_variant(v, args, cache)
        except (Exception, SystemExit) as e:  # keep going; report the failure in the table
            import traceback  # noqa: PLC0415

            traceback.print_exc()
            r = {"variant": v, "error": f"{type(e).__name__}: {e}"}
        rows.append(r)
        print(json.dumps(r), flush=True)

    print()
    print("| variant | worlds | ms/frame | ms/collide (graph) | ms ours (graph) | ms/collide (replay) | ms ours (replay) "
          "| contacts/pair | ref depth max (mm) "
          "| ref depth mean (mm) | err (mm) | missed | nut turn (deg) | nut drop (mm) | substeps | collides/frame "
          "| solver iters | worlds failed | searched pairs |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if "error" in r:
            print(f"| {r['variant']} | error: {r['error'][:80]} ||||||||||||||||")
            continue
        print(f"| {r['variant']} | {r['worlds']} | {r['ms_frame']:.2f} | {r['ms_collide_graph']:.3f} | {r['ms_ours_graph']:.3f} "
              f"| {r['ms_collide_replay']:.3f} | {r['ms_ours_replay']:.3f} "
              f"| {r['contacts_per_pair']:.0f} | {r['ref_depth_mm_max']:.3f} | {r['ref_depth_mm_mean']:.3f} "
              f"| {r['err_mm']:.3f} | {r['missed']} | {r['nut_turn_deg']:.1f} | {r['nut_drop_mm']:.2f} "
              f"| {r['substeps']} | {r['collides_per_frame']} | {r['solver_iters_mean']:.1f} | {r['worlds_failed']}/{r['worlds']} "
              f"| {r.get('searched_pair_frac', float('nan')):.2f} |")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
