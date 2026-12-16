"""Where our nut-bolt collision time goes, stage by stage (T4).

Settles the nut on the bolt with our method inside Newton, then times each
kernel of one collision pass with a device sync around it (so the numbers add
up to more than a CUDA-graph pass, but show the split), and prints the work
counts that drive them.

    python bench/newton_profile.py --world-count 1 --cells 0.5 0.25
"""
from __future__ import annotations

import argparse
import collections
import importlib
import os
import sys
import time

import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench import newton_equidistance as ne  # noqa: E402


def profile(method, cell_mm, args, subcull=True):
    mod = importlib.import_module(ne.SDF_MOD)
    cls = ne.make_ours_class(mod.Example, method=method, cell=cell_mm * 1e-3, eps=args.eps, slots=args.slots,
                             grid_cache={}, subcull=subcull)
    viewer, a = ne._init(mod, args.world_count, args.device)
    ex = cls(viewer, a)
    for _ in range(args.settle):
        ex.step()
    wp.synchronize()

    def graph_ms(fn, reps=50):
        if not wp.get_device(ex.model.device).is_cuda:
            t0 = time.perf_counter()
            for _ in range(5):
                fn()
            return (time.perf_counter() - t0) * 1e3 / 5
        with wp.ScopedCapture() as cap:
            fn()
        wp.capture_launch(cap.graph)
        wp.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            wp.capture_launch(cap.graph)
        wp.synchronize()
        return (time.perf_counter() - t0) * 1e3 / reps

    total = graph_ms(lambda: ex.eq.collide(ex.state_0, ex.contacts))

    acc = collections.defaultdict(float)
    calls = collections.Counter()
    orig = wp.launch

    def timed(kernel, *k, **kw):
        wp.synchronize()
        t0 = time.perf_counter()
        orig(kernel, *k, **kw)
        wp.synchronize()
        acc[kernel.key] += (time.perf_counter() - t0) * 1e3
        calls[kernel.key] += 1

    reps = 20
    wp.launch = timed
    try:
        for _ in range(reps):
            ex.eq.collide(ex.state_0, ex.contacts)
    finally:
        wp.launch = orig

    d = ex.eq.detector
    r = d.results()
    o = d.out
    tag = "sub-block cull" if subcull else "no cull"
    print(f"\n## {method}, {tag}, cell {cell_mm} mm, {args.world_count} world(s): {total:.3f} ms per pass (CUDA graph)")
    print(f"A grid {d.max_cells_a} cells, {d.n_blocks} blocks; pairs {d.n_pairs}")
    print(f"blocks queued {r['blocks_refined']} (cap {o.block_cap}), candidates {int(o.cand_count.numpy()[0])}"
          f" (cap {d.capacity}), contacts {r['count']}, tracked blocks {len(r['active_blocks'])},"
          f" kept {int(o.kept_count.numpy()[0]) if o.slots else -1}, sub-blocks kept {r['subblocks_kept']}")
    print("| kernel | ms (synced) |")
    print("|---|---|")
    for k, v in sorted(acc.items(), key=lambda kv: -kv[1]):
        print(f"| {k} | {v / reps:.3f} |")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--world-count", type=int, default=1)
    ap.add_argument("--cells", type=float, nargs="+", default=[0.5, 0.25])
    ap.add_argument("--methods", nargs="+", default=["hierarchical", "tracked"])
    ap.add_argument("--settle", type=int, default=120)
    ap.add_argument("--eps", type=float, default=1.0e-3)
    ap.add_argument("--slots", type=int, default=256)
    ap.add_argument("--device", default=None)
    ap.add_argument("--subcull", choices=["on", "off", "both"], default="both")
    args = ap.parse_args(argv)
    wp.config.quiet = True
    for c in args.cells:
        for m in args.methods:
            for sc in ([True, False] if args.subcull == "both" else [args.subcull == "on"]):
                profile(m, c, args, subcull=sc)


if __name__ == "__main__":
    main()
