"""Compare the equal-distance methods with other collision algorithms.

Methods
-------
* ``brute``, ``hierarchical``, ``tracked`` - this repo: the equal-distance
  surface between two SDFs, found by testing every cell, coarse-to-fine, or by
  following last frame's surface. GPU-resident.
* ``points`` - the usual SDF approach in current engines: points sampled on
  each body's surface are looked up in the other body's SDF, both ways.
  GPU-resident, same grids.
* ``points_grid`` - the same, with the points moved onto each SDF grid's own
  zero isosurface: what a pipeline that only has SDFs would sample. ``points``
  uses exact analytic surface points, which only primitives provide.
* ``fcl_gjk`` - FCL on the CPU with exact convex primitives (GJK + EPA). This
  is also what produces box-box ground truth, so its accuracy row is a
  reference, not a contender.
* ``fcl_bvh`` - FCL on the CPU with triangle meshes and bounding-volume
  hierarchies, as for general non-convex shapes.

Every GPU method is timed the same way: all frames' poses are uploaded once
before timing, a kernel selects the current frame from a counter kept on the
device, and nothing is copied to or from the host inside the timed loop (CUDA
graph replay on GPU). Accuracy and work are measured in a second, untimed pass.
Each GPU method is also timed with contact reduction (``+reduce``: at most
``--slots`` contacts per pair, on the device).

Accuracy (per pair and frame, against ground truth; tol = half a cell):
* ``recall``  share of pair-frames with true gap <= eps - tol that were reported.
* ``false``   share of pair-frames with true gap > eps + tol that were reported.
* ``sign``    share of reported pair-frames with |true gap| > tol whose min gap
              has the wrong sign (contact reported as near miss or vice versa).
* ``err``     mean |min gap - true gap| over reported pair-frames.

    python bench/compare.py --scene sweep
    python bench/compare.py --scene row --bodies 64 --cell 0.02 --frames 120 --json out.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import warp as wp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import sdfcd  # noqa: E402
from sdfcd import scenarios  # noqa: E402
from sdfcd.baselines import FclReference, PointSampleDetector  # noqa: E402

GPU_METHODS = ("brute", "hierarchical", "tracked", "points", "points_grid")
CPU_METHODS = ("fcl_gjk", "fcl_bvh")
BIG = 1.0e29


@wp.kernel
def select_frame(all_poses: wp.array(dtype=wp.transform), frame: wp.array(dtype=int), n_frames: int,
                 n_bodies: int, poses: wp.array(dtype=wp.transform)):
    b = wp.tid()
    f = frame[0] % n_frames
    poses[b] = all_poses[f * n_bodies + b]


@wp.kernel
def next_frame(frame: wp.array(dtype=int)):
    frame[0] = frame[0] + 1


def make_detector(method, scene, atlas, args, count_work=False):
    if method in ("points", "points_grid"):
        return PointSampleDetector(atlas, scene.shapes, scene.body_grid, scene.pairs, scene.eps,
                                   capacity=args.capacity, count_work=count_work,
                                   surface="exact" if method == "points" else "grid")
    return sdfcd.Detector(atlas, scene.body_grid, scene.pairs, scene.eps, method=method,
                          capacity=args.capacity, track_radius=args.track_radius,
                          reseed_every=args.reseed_every, count_work=count_work)


class Driver:
    """Device-resident frame source: all poses on the device, frame counter on the device."""

    def __init__(self, scene, device):
        F, N, _ = scene.poses.shape
        self.F, self.N, self.device = F, N, device
        self.all = wp.array(scene.poses.reshape(-1, 7), dtype=wp.transform, device=device)
        self.poses = wp.zeros(N, dtype=wp.transform, device=device)
        self.frame = wp.zeros(1, dtype=int, device=device)

    def select(self):
        wp.launch(select_frame, dim=self.N, inputs=[self.all, self.frame, self.F, self.N, self.poses],
                  device=self.device)

    def advance(self):
        wp.launch(next_frame, dim=1, inputs=[self.frame], device=self.device)


def time_gpu(method, scene, atlas, args, device, reduce):
    drv = Driver(scene, device)

    def setup():
        det = make_detector(method, scene, atlas, args)
        red = sdfcd.ContactReducer(det, slots=args.slots, bin_size=args.bin) if reduce else None

        def frame():
            drv.select()
            det.run(drv.poses)
            if red is not None:
                red.run()
            drv.advance()
        return frame

    setup()()  # warm-up: compiles kernels; its state is thrown away
    frame = setup()  # fresh state so tracking starts at frame 0 like every other method
    drv.frame.zero_()
    graph = None
    if device.is_cuda:
        with wp.ScopedCapture(device=device) as cap:  # records only; nothing runs yet
            frame()
        graph = cap.graph
    wp.synchronize_device(device)
    t0 = time.perf_counter()
    for _ in range(scene.poses.shape[0]):
        if graph is not None:
            wp.capture_launch(graph)
        else:
            frame()
    wp.synchronize_device(device)
    return (time.perf_counter() - t0) * 1e3 / scene.poses.shape[0]


def measure_gpu(method, scene, atlas, args, device):
    """Untimed pass: per-frame min gap per pair, work and contact counts (reads back every frame)."""
    drv = Driver(scene, device)
    det = make_detector(method, scene, atlas, args, count_work=True)
    red = sdfcd.ContactReducer(det, slots=args.slots, bin_size=args.bin)
    F, P = scene.truth.shape
    gaps = np.full((F, P), np.inf)
    work = np.zeros(F)
    raw = np.zeros(F)
    reduced = np.zeros(F)
    frames = []
    for f in range(F):
        drv.select()
        det.run(drv.poses)
        red.run()
        drv.advance()
        r = det.results()
        g = r["pair_min_gap"].astype(np.float64)
        g[g > BIG] = np.inf
        gaps[f] = g
        work[f] = r["work"]
        raw[f] = r["count"]
        rr = red.results()
        reduced[f] = rr["count"]
        if args.keep_frames:
            fr = {"contacts": r, "reduced": rr}
            if method == "tracked":
                fr["visited"] = det.visited_cells(0)
            frames.append(fr)
    return gaps, work, raw, reduced, frames


def run_fcl(mode, scene):
    try:
        ref = FclReference(scene.shapes, "gjk" if mode == "fcl_gjk" else "bvh")
    except ImportError:
        return None
    F, P = scene.truth.shape
    gaps = np.zeros((F, P))
    t0 = time.perf_counter()
    for f in range(F):
        for p, (a, b) in enumerate(scene.pairs):
            gaps[f, p] = ref.gap(scene.body_grid[a], scene.body_grid[b], scene.poses[f, a], scene.poses[f, b])
    ms = (time.perf_counter() - t0) * 1e3 / F
    gaps[gaps > scene.eps] = np.inf  # same reporting rule as the SDF methods
    return ms, gaps


def accuracy(gaps, truth, eps, tol):
    rep = np.isfinite(gaps)
    pos = truth <= eps - tol
    neg = truth > eps + tol
    signed = rep & (np.abs(truth) > tol)
    return {
        "recall": float(rep[pos].mean()) if pos.any() else float("nan"),
        "false": float(rep[neg].mean()) if neg.any() else float("nan"),
        "sign": float((np.sign(gaps[signed]) != np.sign(truth[signed])).mean()) if signed.any() else 0.0,
        "err": float(np.abs(gaps[rep] - truth[rep]).mean()) if rep.any() else float("nan"),
    }


def build_scene(args):
    if args.scene == "sweep":
        return scenarios.sweep(args.frames, args.cell, args.eps or 0.1)
    return scenarios.row(args.bodies, args.frames, args.cell, args.eps or 0.05, spacing=args.spacing)


def run(args):
    wp.config.quiet = True
    wp.init()
    device = wp.get_device(args.device)
    scene = build_scene(args)
    atlas = sdfcd.GridAtlas([s.grid for s in scene.shapes], device=device)
    F, P = scene.truth.shape
    tol = 0.5 * scene.cell
    truth = scene.truth
    print(f"scene={scene.name} device={device} bodies={scene.poses.shape[1]} pairs={P} frames={F}"
          f" cell={scene.cell} eps={scene.eps}")
    print(f"truth: {np.mean(truth <= 0):.0%} of pair-frames in contact, "
          f"{np.mean((truth > 0) & (truth <= scene.eps)):.0%} near misses, "
          f"{np.mean(truth > scene.eps):.0%} clear")

    rows, per_frame = [], {"truth": truth.tolist()}
    for m in args.methods:
        if m in GPU_METHODS:
            ms = time_gpu(m, scene, atlas, args, device, reduce=False)
            ms_red = time_gpu(m, scene, atlas, args, device, reduce=True)
            gaps, work, raw, reduced, frames = measure_gpu(m, scene, atlas, args, device)
            row = dict(method=m, where=str(device), ms=ms, ms_reduce=ms_red, work=float(work.mean()),
                       contacts=float(raw.mean()), reduced=float(reduced.mean()))
            per_frame[m] = {"gap": np.where(np.isfinite(gaps), gaps, None).tolist(), "work": work.tolist(),
                            "contacts": raw.tolist(), "reduced": reduced.tolist()}
            if args.keep_frames:
                run.frames = getattr(run, "frames", {})
                run.frames[m] = frames
        else:
            out = run_fcl(m, scene)
            if out is None:
                print(f"{m}: skipped (pip install python-fcl trimesh)")
                continue
            ms, gaps = out
            row = dict(method=m, where="cpu", ms=ms, ms_reduce=None, work=None, contacts=None, reduced=None)
            per_frame[m] = {"gap": np.where(np.isfinite(gaps), gaps, None).tolist()}
        row.update(accuracy(gaps, truth, scene.eps, tol))
        rows.append(row)

    def f(v, fmt):
        return "-" if v is None else format(v, fmt)

    print()
    print("| method | runs on | ms/frame | ms/frame +reduce | recall | false | sign | gap err | cells or points tested/frame | contacts/frame | after reduce |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['method']} | {r['where']} | {r['ms']:.3f} | {f(r['ms_reduce'], '.3f')} | {r['recall']:.0%} |"
              f" {r['false']:.0%} | {r['sign']:.0%} | {r['err']:.4f} | {f(r['work'], ',.0f')} |"
              f" {f(r['contacts'], ',.0f')} | {f(r['reduced'], ',.0f')} |")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"scene": scene.name, "eps": scene.eps, "cell": scene.cell, "device": str(device),
                       "rows": rows, "per_frame": per_frame}, fh)
        print(f"\nwrote {args.json}")
    return scene, rows, per_frame


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:0" if wp.is_cuda_available() else "cpu")
    ap.add_argument("--scene", choices=("sweep", "row"), default="sweep")
    ap.add_argument("--bodies", type=int, default=16)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--spacing", type=float, default=1.05, help="row scene: distance between body centres")
    ap.add_argument("--cell", type=float, default=0.04)
    ap.add_argument("--eps", type=float, default=None, help="near-miss distance (default 0.1 sweep, 0.05 row)")
    ap.add_argument("--methods", nargs="+", default=list(GPU_METHODS + CPU_METHODS))
    ap.add_argument("--capacity", type=int, default=1 << 18)
    ap.add_argument("--track-radius", type=int, default=2)
    ap.add_argument("--reseed-every", type=int, default=8)
    ap.add_argument("--slots", type=int, default=8, help="contacts kept per pair by the reducer")
    ap.add_argument("--bin", type=float, default=0.1, help="reducer bin size")
    ap.add_argument("--json", default=None)
    ap.add_argument("--keep-frames", action="store_true", help=argparse.SUPPRESS)
    return ap


def main(argv=None):
    run(parser().parse_args(argv))


if __name__ == "__main__":
    main()
