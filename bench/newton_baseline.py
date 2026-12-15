"""Phase 1, step 1: Newton's own contact-rich examples as shipped, timed headless.

Runs Newton examples with the null viewer and reports, per example:
* ms per frame for the whole step (collision + all substeps of the solver),
* ms per call of the collision pipeline alone,
* rigid contacts per frame (after Newton's contact reduction),
* how far the moving parts travelled (a sanity check that the scene behaves).

Timing synchronises the device around each timed block; the frame loop
itself is Newton's (CUDA graph capture when the example uses it).

    python bench/newton_baseline.py                       # all default examples
    python bench/newton_baseline.py --examples nut_bolt_sdf --world-count 16 --frames 200
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time

import numpy as np
import warp as wp

EXAMPLES = {
    # name: (module, extra CLI args)
    "nut_bolt_sdf": ("newton.examples.contacts.example_nut_bolt_sdf", []),
    "nut_bolt_hydro": ("newton.examples.contacts.example_nut_bolt_hydro", []),
    "rj45_plug": ("newton.examples.contacts.example_contacts_rj45_plug", []),
}


def build(name, world_count, solver, device):
    import newton.examples  # noqa: PLC0415

    mod = importlib.import_module(EXAMPLES[name][0])
    parser = mod.Example.create_parser() if hasattr(mod.Example, "create_parser") else newton.examples.create_parser()
    known = {o for a in parser._actions for o in a.option_strings}
    argv = [name, "--viewer", "null", "--quiet"] + EXAMPLES[name][1]
    if device:
        argv += ["--device", device]
    if world_count and "--world-count" in known:
        argv += ["--world-count", str(world_count)]
    if solver and "--solver" in known:
        argv += ["--solver", solver]
    old = sys.argv
    sys.argv = argv
    try:
        viewer, args = newton.examples.init(parser)
    finally:
        sys.argv = old
    return mod.Example(viewer, args)


def contact_count(ex):
    c = getattr(ex, "contacts", None)
    if c is None or not hasattr(c, "rigid_contact_count"):
        return -1
    return int(c.rigid_contact_count.numpy()[0])


def body_positions(ex):
    return ex.state_0.body_q.numpy()[:, :3].copy()


def run_one(name, args):
    t0 = time.perf_counter()
    ex = build(name, args.world_count, args.solver, args.device)
    build_s = time.perf_counter() - t0
    for _ in range(args.warmup):
        ex.step()
    wp.synchronize()
    p0 = body_positions(ex)

    t0 = time.perf_counter()
    for _ in range(args.frames):
        ex.step()
    wp.synchronize()
    ms_frame = (time.perf_counter() - t0) * 1e3 / args.frames
    p1 = body_positions(ex)

    ms_collide = float("nan")
    if hasattr(ex, "collision_pipeline") and hasattr(ex, "contacts"):
        reps = max(10, args.frames // 2)
        ex.collision_pipeline.collide(ex.state_0, ex.contacts)
        wp.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            ex.collision_pipeline.collide(ex.state_0, ex.contacts)
        wp.synchronize()
        ms_collide = (time.perf_counter() - t0) * 1e3 / reps

    moved = np.linalg.norm(p1 - p0, axis=1)
    return {
        "example": name,
        "worlds": getattr(ex, "world_count", None),
        "solver": getattr(ex, "solver_type", type(getattr(ex, "solver", None)).__name__),
        "substeps": getattr(ex, "sim_substeps", None),
        "bodies": int(p0.shape[0]),
        "build_s": build_s,
        "ms_frame": ms_frame,
        "ms_collide": ms_collide,
        "contacts": contact_count(ex),
        "max_travel": float(moved.max()),
        "mean_travel": float(moved.mean()),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--examples", nargs="+", default=list(EXAMPLES), choices=list(EXAMPLES))
    ap.add_argument("--world-count", type=int, default=None, help="default: each example's own")
    ap.add_argument("--solver", default=None, help="default: each example's own")
    ap.add_argument("--device", default=None)
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    wp.config.quiet = True

    rows = []
    for name in args.examples:
        try:
            rows.append(run_one(name, args))
        except (Exception, SystemExit) as e:  # keep going so one broken example doesn't hide the others
            print(f"{name}: FAILED: {type(e).__name__}: {e}")
            rows.append({"example": name, "error": f"{type(e).__name__}: {e}"})

    print()
    print("| example | solver | worlds | bodies | substeps | ms/frame | ms/collide | contacts | max travel |")
    print("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if "error" in r:
            print(f"| {r['example']} | error: {r['error'][:60]} |||||||")
            continue
        print(f"| {r['example']} | {r['solver']} | {r['worlds']} | {r['bodies']} | {r['substeps']} |"
              f" {r['ms_frame']:.2f} | {r['ms_collide']:.3f} | {r['contacts']} | {r['max_travel']:.4f} |")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
