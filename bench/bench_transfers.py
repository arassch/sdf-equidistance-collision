"""Frame-loop benchmark: device-resident pipeline vs a 2013-style CPU round trip.

Both modes run the same detection kernel on the same animated scene:

* resident  - poses are animated by a kernel from a frame counter kept on the
              device; result buffers are reset on the device; nothing is copied
              to or from the host inside the loop. On CUDA the frame is also
              captured once into a CUDA graph and replayed.
* roundtrip - poses are computed on the host and uploaded every frame, and the
              contact count and contact buffers are read back every frame, as
              the 2013 Havok integration did.

Reports wall time per frame (with device synchronisation) and bytes copied
between host and device per frame. On the CPU backend a "copy" is a memcpy, so
the gap between modes is small there; run on an NVIDIA GPU (see the Colab
notebook) for meaningful numbers.

    python bench/bench_transfers.py --bodies 8 --frames 200
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import warp as wp

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import sdfcd  # noqa: E402

DT = 1.0 / 60.0


@wp.kernel
def animate(
    base: wp.array(dtype=wp.vec3),
    frame: wp.array(dtype=int),
    amplitude: float,
    spin: float,
    poses: wp.array(dtype=wp.transform),
):
    b = wp.tid()
    t = float(frame[0]) * 0.016666668
    ph = float(b)
    p = base[b] + wp.vec3(amplitude * wp.sin(2.0 * t + ph), 0.0, 0.0)
    q = wp.quat_from_axis_angle(wp.normalize(wp.vec3(0.3, 1.0, 0.2 * ph)), spin * t + ph)
    poses[b] = wp.transform(p, q)


@wp.kernel
def advance(frame: wp.array(dtype=int)):
    frame[0] = frame[0] + 1


def host_poses(base: np.ndarray, frame: int, amplitude: float, spin: float) -> np.ndarray:
    """Same motion as `animate`, computed on the host (round-trip mode)."""
    t = frame * DT
    out = np.zeros((base.shape[0], 7), dtype=np.float32)
    for b in range(base.shape[0]):
        ph = float(b)
        out[b, :3] = base[b] + np.array([amplitude * math.sin(2.0 * t + ph), 0.0, 0.0])
        axis = np.array([0.3, 1.0, 0.2 * ph])
        out[b, 3:] = sdfcd.quat_axis_angle(axis, spin * t + ph)
    return out


def build_scene(n_bodies: int, cell: float, eps: float, device, method: str = "brute", **det_kw):
    """A row of alternating spheres and boxes that bump into their neighbours."""
    pad = eps + 4 * cell
    grids = [sdfcd.sphere_grid(0.5, cell, pad), sdfcd.box_grid([0.4, 0.4, 0.4], cell, pad)]
    atlas = sdfcd.GridAtlas(grids, device=device)
    body_grid = [b % 2 for b in range(n_bodies)]
    spacing = 0.95
    base = np.array([[b * spacing, 0.0, 0.0] for b in range(n_bodies)], dtype=np.float32)
    pairs = [[b, b + 1] for b in range(n_bodies - 1)]
    det = sdfcd.Detector(atlas, body_grid, pairs, eps, method=method, **det_kw)
    return atlas, det, base


def run(args):
    wp.config.quiet = True
    wp.init()
    device = wp.get_device(args.device)
    atlas, det, base = build_scene(args.bodies, args.cell, args.eps, device, args.method,
                                   track_radius=args.track_radius)
    red = sdfcd.ContactReducer(det, slots=args.reduce, bin_size=args.bin) if args.reduce > 0 else None
    # what the caller reads back each frame in round-trip mode
    buf = det.buffers()
    n = base.shape[0]
    base_d = wp.array(base, dtype=wp.vec3, device=device)
    poses = wp.zeros(n, dtype=wp.transform, device=device)
    frame = wp.zeros(1, dtype=int, device=device)
    amp, spin = 0.08, 0.7

    def resident_frame():
        wp.launch(animate, dim=n, inputs=[base_d, frame, amp, spin], outputs=[poses], device=device)
        det.run(poses)
        if red is not None:
            red.run()
        wp.launch(advance, dim=1, inputs=[frame], device=device)

    # Warm-up (compiles kernels) outside the timed region.
    resident_frame()
    wp.synchronize_device(device)

    results = {}

    # --- resident ------------------------------------------------------------
    graph = None
    if device.is_cuda and not args.no_graph:
        with wp.ScopedCapture(device=device) as cap:
            resident_frame()
        graph = cap.graph
    frame.zero_()
    wp.synchronize_device(device)
    t0 = time.perf_counter()
    for _ in range(args.frames):
        if graph is not None:
            wp.capture_launch(graph)
        else:
            resident_frame()
    wp.synchronize_device(device)
    t1 = time.perf_counter()
    contacts_last = int((red.count if red else buf["count"]).numpy()[0])  # read once, after timing
    results["resident"] = dict(ms=(t1 - t0) * 1e3 / args.frames, bytes=0, contacts=contacts_last)

    # --- roundtrip (2013-style) ----------------------------------------------
    pose_bytes = n * 7 * 4
    bytes_per_frame = 0
    wp.synchronize_device(device)
    t0 = time.perf_counter()
    for f in range(args.frames):
        poses.assign(host_poses(base, f, amp, spin))               # upload poses
        det.run(poses)
        if red is not None:
            red.run()
        src = {"count": red.count, "point": red.point, "normal": red.normal, "gap": red.gap,
               "capacity": red.point.shape[0]} if red is not None else buf
        count = int(src["count"].numpy()[0])                        # read back count
        m = min(count, src["capacity"])
        pts = src["point"].numpy()[:m]                              # read back contacts
        nrm = src["normal"].numpy()[:m]
        gap = src["gap"].numpy()[:m]
        bytes_per_frame = pose_bytes + 4 + m * (12 + 12 + 4)
        _ = (pts, nrm, gap)
    wp.synchronize_device(device)
    t1 = time.perf_counter()
    results["roundtrip"] = dict(ms=(t1 - t0) * 1e3 / args.frames, bytes=bytes_per_frame, contacts=count)

    print(f"device={device} bodies={n} pairs={n - 1} cell={args.cell} eps={args.eps} frames={args.frames}"
          f" grid_nodes={atlas.data.shape[0]} method={args.method} reduce={args.reduce}"
          f" cuda_graph={graph is not None}")
    print(f"{'mode':<10} {'ms/frame':>10} {'bytes/frame':>12} {'contacts(last)':>15}")
    for k, v in results.items():
        print(f"{k:<10} {v['ms']:>10.3f} {v['bytes']:>12d} {v['contacts']:>15d}")
    return results


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda:0" if wp.is_cuda_available() else "cpu")
    ap.add_argument("--bodies", type=int, default=8)
    ap.add_argument("--cell", type=float, default=0.04)
    ap.add_argument("--eps", type=float, default=0.05)
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--method", default="brute", choices=sdfcd.METHODS)
    ap.add_argument("--track-radius", type=int, default=1, help="tracking window radius in cells")
    ap.add_argument("--reduce", type=int, default=0, help="keep at most N contacts per pair (0 = off)")
    ap.add_argument("--bin", type=float, default=0.1, help="contact reduction bin size")
    ap.add_argument("--no-graph", action="store_true", help="disable CUDA graph capture")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
