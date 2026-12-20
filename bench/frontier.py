"""Task success against speed: every scene, every collision method, a sweep of solver settings.

Question: does sinking matter for the task, or is a faster method that sinks
more fine as long as the task still succeeds? For each scene this runs every
method at several substep counts (``S``) and collision rates (a collision
pass every ``K`` substeps), records whole-frame time, collision-query time,
solver iterations, sinking and the task's pass/fail check, and writes one row
per (method, setting) to ``results/frontier_<scene>.json``.

Task checks (each scene's own):

* nut-bolt (20 worlds): the nut stays on the thread in every world
  (fails if it drops more than 30 mm)
* bricks: the example's ``test_final`` (stack of three built, aligned within 1 cm)
* Panda pen / cube: the example's checks (pen kept within 20 deg of level while
  carried, object lifted 15 cm, object ends upright in the cup)
* RJ45: plug seats (>= 24 mm in), latch flexes (>= 4 deg) and holds the plug
  after the pull-back (>= 20 mm in), nothing pushed through, example's test_final

Each setting runs in its own process (one Newton example build per process).

    python bench/frontier.py --scenes nutbolt bricks pen cube rj45
    python bench/frontier.py --scenes rj45 --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Our settings per scene: the setup that passed each scene before (README).
OURS_NUTBOLT = ["--select", "newton", "--fine-scale", "2"]
OURS_BRICKS = ["--select", "newton"]
OURS_PEN = ["--select", "newton", "--stiffness", "hydro", "--reduce", "none", "--cell", "0.5", "--fine-scale", "2"]
OURS_CUBE = ["--select", "newton"]
OURS_RJ45 = ["--select", "newton"]

# scene -> (script, fixed args, [(method label, bench variant, extra args)], [(S, K)])
SCENES = {
    "nutbolt": ("bench/newton_equidistance.py", ["--world-count", "20", "--frames", "120", "--check-every", "20"],
                [("Newton SDF", "newton_sdf", []),
                 ("Newton hydro", "newton_hydro", []),
                 ("ours", "ours_hierarchical_0.25", OURS_NUTBOLT)],
                [(2, 2), (3, 3), (4, 4), (5, 5), (4, 2), (5, 1), (8, 8)]),
    "bricks": ("bench/newton_bricks.py", [],
               [("Newton SDF + proxies", "newton", []),
                ("Newton SDF", "newton_mesh", []),
                ("ours", "ours", OURS_BRICKS)],
               [(4, 4), (8, 8), (12, 12), (16, 16), (16, 8)]),
    "pen": ("bench/newton_panda.py", ["--scene", "pen"],
            [("Newton hydro", "newton_hydro", []),
             ("ours", "ours", OURS_PEN)],
            [(10, 2), (10, 5), (10, 10), (6, 2), (6, 3), (6, 6), (4, 2), (4, 4)]),
    "cube": ("bench/newton_panda.py", ["--scene", "cube"],
             [("Newton hydro", "newton_hydro", []),
              ("ours", "ours", OURS_CUBE)],
             [(10, 2), (10, 5), (10, 10), (6, 2), (6, 3), (6, 6), (4, 2), (4, 4)]),
    "rj45": ("bench/newton_rj45.py", [],
             [("Newton SDF", "newton", []),
              ("Newton hydro", "newton_hydro", []),
              ("ours", "ours", OURS_RJ45)],
             [(6, 1), (6, 2), (6, 3), (4, 1), (3, 1), (2, 1)]),
}


def normalize(scene, method, s, k, r):
    """One flat row with the same keys in every scene."""
    if scene == "nutbolt":
        ok = r.get("worlds_failed", 1) == 0 and "error" not in r
        why = "" if ok else (r.get("error") or f"nut fell off in {r.get('worlds_failed')}/{r.get('worlds')} worlds")
        sink = (r.get("ref_depth_mm_max"), r.get("ref_depth_mm_mean"))
        contacts = r.get("contacts_per_pair")
    else:
        ok, why = bool(r.get("success")), r.get("why", "")
        sink = (r.get("depth_mm_max"), r.get("depth_mm_mean"))
        contacts = r.get("contacts_mean", r.get("brick_contacts_mean"))
    return {
        "scene": scene, "method": method, "variant": r.get("variant"),
        "substeps": s, "collide_every": k, "collides_per_frame": -(-s // k),
        "ms_frame": r.get("ms_frame"), "ms_collide": r.get("ms_collide_graph"),
        "solver_iters": r.get("solver_iters_mean"), "contacts": contacts,
        "sink_max_mm": sink[0], "sink_mean_mm": sink[1],
        "success": ok, "why": why,
        "extra": {k_: v for k_, v in r.items() if k_ in (
            "nut_drop_mm", "nut_turn_deg", "max_lift_mm", "max_insertion_mm", "final_insertion_mm",
            "max_latch_deg", "overflow", "green_minus_blue_mm", "red_minus_blue_mm")},
    }


def run_setting(scene, s, k, methods, dry=False, timeout=1800):
    script, fixed, all_methods = SCENES[scene][0], SCENES[scene][1], SCENES[scene][2]
    rows = []
    # Methods that share the bench's extra args run in one process (Newton's
    # variants take no extra args); ours runs on its own with its flags.
    groups = {}
    for label, variant, extra in all_methods:
        if label in methods:
            groups.setdefault(tuple(extra), []).append((label, variant))
    for extra, items in groups.items():
        fd, out = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        cmd = [sys.executable, script, *fixed, *extra, "--substeps", str(s), "--collide-every", str(k),
               "--variants", *[v for _, v in items], "--json", out]
        print("$", " ".join(cmd), flush=True)
        if dry:
            continue
        t0 = time.time()
        try:
            p = subprocess.run(cmd, cwd=ROOT, timeout=timeout, capture_output=True, text=True)
            err = p.stderr[-800:] if p.returncode else ""
            print(p.stdout[-1500:], flush=True)
            if err:
                print(err, flush=True)
        except subprocess.TimeoutExpired:
            err = f"timeout after {timeout} s"
        got = []
        if os.path.getsize(out):
            with open(out) as fh:
                got = json.load(fh)
        os.remove(out)
        by_variant = {r.get("variant"): r for r in got}
        for label, variant in items:
            r = by_variant.get(variant) or {"variant": variant, "error": err or "no result", "success": False,
                                            "why": err or "no result"}
            rows.append(normalize(scene, label, s, k, r))
        print(f"  {scene} S{s} K{k} {', '.join(l for l, _ in items)}: {time.time() - t0:.0f} s", flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", nargs="+", default=list(SCENES), choices=list(SCENES))
    ap.add_argument("--methods", nargs="+", default=None, help="method labels to run (default: all)")
    ap.add_argument("--settings", nargs="+", default=None, help="S:K pairs (default: the scene's sweep)")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results"))
    ap.add_argument("--tag", default="", help="suffix for the output file")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    for scene in args.scenes:
        methods = args.methods or [m[0] for m in SCENES[scene][2]]
        settings = ([tuple(int(x) for x in v.split(":")) for v in args.settings] if args.settings
                    else SCENES[scene][3])
        path = os.path.join(args.out_dir, f"frontier_{scene}{args.tag}.json")
        rows = []
        if os.path.exists(path) and not args.dry_run:
            with open(path) as fh:
                rows = json.load(fh)
        for s, k in settings:
            new = run_setting(scene, s, k, methods, dry=args.dry_run)
            keys = {(r["method"], r["substeps"], r["collide_every"]) for r in new}
            rows = [r for r in rows if (r["method"], r["substeps"], r["collide_every"]) not in keys] + new
            if not args.dry_run:
                with open(path, "w") as fh:
                    json.dump(rows, fh, indent=1)
        if not args.dry_run:
            print(f"wrote {path}: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
