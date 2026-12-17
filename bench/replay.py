"""Collision-query timing over the poses a run actually went through.

Timing a collision query by calling it many times at one frozen state is
fine for methods that start from scratch every call. It is not for the
``points`` method, which reuses last call's work when nothing moved: at a
frozen state every call after the first is the cheap no-motion case. So we
record every frame's body poses during the run and replay them in order:
each replayed call sees one frame's real motion.

Both timings run as CUDA graphs: (load poses of frame i, collide, i += 1)
minus (load poses, i += 1), so only the collision work is counted.
"""
from __future__ import annotations

import time

import warp as wp


@wp.kernel
def _load(snaps: wp.array(dtype=wp.transform), idx: wp.array(dtype=int), n_frames: int, n_bodies: int,
          body_q: wp.array(dtype=wp.transform)):
    b = wp.tid()
    body_q[b] = snaps[(idx[0] % n_frames) * n_bodies + b]


@wp.kernel
def _advance(idx: wp.array(dtype=int)):
    idx[0] = idx[0] + 1


class PoseRecorder:
    def __init__(self, n_bodies: int, max_frames: int, device):
        self.nb = int(n_bodies)
        self.cap = int(max_frames)
        self.device = device
        self.snaps = wp.zeros(max(1, self.nb * self.cap), dtype=wp.transform, device=device)
        self.n = 0

    def add(self, body_q: wp.array):
        """Record one frame's body poses (device copy, no host sync)."""
        if self.n >= self.cap or self.nb == 0:
            return
        wp.copy(self.snaps, body_q, dest_offset=self.n * self.nb, count=self.nb)
        self.n += 1

    def replay_ms(self, body_q: wp.array, collide, rounds: int = 1) -> float:
        """Mean ms per collide() over the recorded frames, in order. Overwrites body_q."""
        if self.n == 0:
            return float("nan")
        dev = self.device
        idx = wp.zeros(1, dtype=int, device=dev)
        args = [self.snaps, idx, self.n, self.nb, body_q]

        def with_collide():
            wp.launch(_load, dim=self.nb, inputs=args, device=dev)
            collide()
            wp.launch(_advance, dim=1, inputs=[idx], device=dev)

        def load_only():
            wp.launch(_load, dim=self.nb, inputs=args, device=dev)
            wp.launch(_advance, dim=1, inputs=[idx], device=dev)

        def run(fn):
            n = self.n * rounds
            if wp.get_device(dev).is_cuda:
                with wp.ScopedCapture(device=dev) as cap:
                    fn()
                idx.zero_()
                wp.synchronize()
                t0 = time.perf_counter()
                for _ in range(n):
                    wp.capture_launch(cap.graph)
                wp.synchronize()
            else:
                idx.zero_()
                t0 = time.perf_counter()
                for _ in range(n):
                    fn()
                wp.synchronize()
            return (time.perf_counter() - t0) * 1e3 / n

        # The recorded sequence starts with a jump from wherever the run ended:
        # one warm-up round so the tracked state starts from the sequence itself.
        run(with_collide)
        return max(0.0, run(with_collide) - run(load_only))
