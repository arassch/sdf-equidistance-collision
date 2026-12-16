"""Where our collision time goes, kernel by kernel, in the Panda, RJ45 and nut-bolt scenes.

Runs the scene with our contacts to a representative moment (pen carried, plug
half inserted, nut settled), then:

* times one collision pass of ours as a CUDA graph (what the frame loop pays),
* times each kernel with a device sync around it (adds up to more than the graph,
  but shows the split),
* prints the work counts that drive the kernels (blocks, sub-blocks, candidates).

    python bench/profile_scene.py panda rj45 nutbolt
"""
from __future__ import annotations

import argparse
import collections
import importlib
import os
import sys
import time
import types

import warp as wp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def build(scene, a):
    if scene == "panda":
        npd = importlib.import_module("bench.newton_panda")
        mod = importlib.import_module(npd.MOD)
        ns = types.SimpleNamespace(scene="pen", world_count=1, device=a.device, cell=0.5, eps=2e-3, slots=128,
                                   method="hierarchical", select="newton", stiffness="hydro", reduce="none",
                                   fine_eps=a.fine_eps, late_refine=a.late_refine)
        ex = npd.make_class(mod.Example, "ours", ns, {})(*npd._init(mod, ns))
        return ex, ex.step, 150
    if scene == "rj45":
        nr = importlib.import_module("bench.newton_rj45")
        mod = importlib.import_module(nr.MOD)
        ns = types.SimpleNamespace(cell=0.1, eps=1e-3, slots=512, method="hierarchical", push=30.0, t_in=1.5,
                                   t_hold=0.5, t_out=1.0, t_after=0.5, select="newton",
                                   fine_eps=a.fine_eps)
        ex = nr.make_class(mod.Example, "ours", ns, {})(*nr._init(mod, a.device))
        k = [0]

        def step():
            ex.scripted_step(k[0] * ex.frame_dt)
            k[0] += 1
        return ex, step, 60
    if scene == "nutbolt":
        ne = importlib.import_module("bench.newton_equidistance")
        mod = importlib.import_module(ne.SDF_MOD)
        cls = ne.make_ours_class(mod.Example, method="hierarchical", cell=0.25e-3, eps=1e-3, slots=512,
                                 grid_cache={}, select="newton", fine_eps=a.fine_eps)
        ex = cls(*ne._init(mod, a.world_count, a.device))
        return ex, ex.step, 120
    raise ValueError(scene)


def graph_ms(fn, reps=50):
    with wp.ScopedCapture() as cap:
        fn()
    wp.capture_launch(cap.graph)
    wp.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        wp.capture_launch(cap.graph)
    wp.synchronize()
    return (time.perf_counter() - t0) * 1e3 / reps


def profile(scene, a):
    ex, step, settle = build(scene, a)
    for _ in range(a.settle or settle):
        step()
    wp.synchronize()
    eq = ex.eq
    st = ex.state_0
    det_ms = graph_ms(lambda: eq.detect(st))
    total = graph_ms(lambda: eq.collide(st, ex.contacts))
    whole = graph_ms(lambda: ex.collide(st))  # Newton's pipeline + ours, as the frame pays

    acc, orig = collections.defaultdict(float), wp.launch

    def timed(kernel, *k, **kw):
        wp.synchronize()
        t0 = time.perf_counter()
        orig(kernel, *k, **kw)
        wp.synchronize()
        acc[kernel.key] += (time.perf_counter() - t0) * 1e3

    reps = 20
    wp.launch = timed
    try:
        for _ in range(reps):
            eq.detect(st)
    finally:
        wp.launch = orig

    d = eq.detector
    r, o = d.results(), d.out
    print(f"\n## {scene} (fine_eps {a.fine_eps}, late_refine {a.late_refine}): whole collide {whole:.3f} ms, ours {total:.3f} ms per pass (graph), "
          f"detect+select {det_ms:.3f} ms")
    print(f"pairs {d.n_pairs}; A grid {d.max_cells_a} cells, {d.n_blocks} blocks/pair "
          f"({d.n_blocks[0] * d.n_blocks[1] * d.n_blocks[2] * d.n_pairs} coarse block tests)")
    print(f"blocks queued {r['blocks_refined']}, sub-blocks kept {r['subblocks_kept']}, "
          f"candidates {int(o.cand_count.numpy()[0])}, contacts {r['count']}, "
          f"selected {int(eq.selector.count.numpy()[0]) if eq.selector is not None else -1}")
    print("| kernel | ms (synced) |")
    print("|---|---|")
    for k, v in sorted(acc.items(), key=lambda kv: -kv[1]):
        print(f"| {k} | {v / reps:.3f} |")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scenes", nargs="+", choices=["panda", "rj45", "nutbolt"])
    ap.add_argument("--world-count", type=int, default=20, help="nut-bolt worlds")
    ap.add_argument("--settle", type=int, default=0, help="frames before profiling (0 = per-scene default)")
    ap.add_argument("--fine-eps", type=float, default=None, help="[m] full resolution only where gap < this")
    ap.add_argument("--late-refine", nargs="?", const=True, default=False, choices=[True, "overlap"],
                    help="panda: select raw candidates, refine only kept (overlap: finish overlapping first)")
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    wp.config.quiet = True
    wp.init()
    for s in a.scenes:
        profile(s, a)


if __name__ == "__main__":
    main()
