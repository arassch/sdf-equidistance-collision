"""Contact reduction on the device.

Every surface cell within eps produces a contact, so a resting face can give
hundreds of contacts per pair (32k for 64 bodies in the first T4 run). A solver
needs only a few well-spread ones. This pass keeps at most ``slots`` contacts
per pair, entirely on the device:

1. Each contact is binned by its world position quantised to ``bin_size``
   (hashed into one of ``slots`` bins of its pair).
2. Per bin, the deepest contact (smallest gap) wins: ``atomic_min`` on the gap,
   then a second pass lets a contact holding that gap claim the bin.
3. Winners are compacted into the reduced output with an atomic counter.

The pair's deepest contact always survives, because it is the minimum of its
own bin. Hash collisions only merge bins (fewer, still valid contacts).
No host copies; capturable in a CUDA graph.
"""
from __future__ import annotations

import warp as wp

BIG = 1.0e30


@wp.func
def bin_of(p: wp.vec3, inv_bin: float, slots: int):
    q = wp.vec3i(int(wp.floor(p[0] * inv_bin)), int(wp.floor(p[1] * inv_bin)), int(wp.floor(p[2] * inv_bin)))
    h = q[0] * 73856093 ^ q[1] * 19349663 ^ q[2] * 83492791
    return ((h % slots) + slots) % slots


@wp.kernel
def reduce_clear(slot_gap: wp.array(dtype=float), slot_idx: wp.array(dtype=int), count: wp.array(dtype=int)):
    t = wp.tid()
    slot_gap[t] = BIG
    slot_idx[t] = -1
    if t == 0:
        count[0] = 0


@wp.kernel
def reduce_min(
    count: wp.array(dtype=int), capacity: int, pair: wp.array(dtype=int), point: wp.array(dtype=wp.vec3),
    gap: wp.array(dtype=float), inv_bin: float, slots: int, slot_gap: wp.array(dtype=float), lanes: int,
):
    lane = wp.tid()
    for c in range(lane, wp.min(count[0], capacity), lanes):
        s = pair[c] * slots + bin_of(point[c], inv_bin, slots)
        wp.atomic_min(slot_gap, s, gap[c])


@wp.kernel
def reduce_claim(
    count: wp.array(dtype=int), capacity: int, pair: wp.array(dtype=int), point: wp.array(dtype=wp.vec3),
    gap: wp.array(dtype=float), inv_bin: float, slots: int, slot_gap: wp.array(dtype=float),
    slot_idx: wp.array(dtype=int), lanes: int,
):
    lane = wp.tid()
    for c in range(lane, wp.min(count[0], capacity), lanes):
        s = pair[c] * slots + bin_of(point[c], inv_bin, slots)
        if gap[c] == slot_gap[s]:
            wp.atomic_max(slot_idx, s, c)  # ties: any one winner, deterministic


@wp.kernel
def reduce_compact(
    slot_idx: wp.array(dtype=int), pair: wp.array(dtype=int), point: wp.array(dtype=wp.vec3),
    normal: wp.array(dtype=wp.vec3), gap: wp.array(dtype=float), count: wp.array(dtype=int),
    r_pair: wp.array(dtype=int), r_point: wp.array(dtype=wp.vec3), r_normal: wp.array(dtype=wp.vec3),
    r_gap: wp.array(dtype=float),
):
    s = wp.tid()
    c = slot_idx[s]
    if c < 0:
        return
    k = wp.atomic_add(count, 0, 1)
    r_pair[k] = pair[c]
    r_point[k] = point[c]
    r_normal[k] = normal[c]
    r_gap[k] = gap[c]


class ContactReducer:
    """Keeps at most `slots` contacts per pair from a detector's output, on the device."""

    def __init__(self, detector, slots: int = 8, bin_size: float = 0.1, lanes: int = 1 << 16):
        b = detector.buffers()
        self.src = b
        self.slots = int(slots)
        self.inv_bin = 1.0 / float(bin_size)
        n = b["n_pairs"] * self.slots
        dev = b["count"].device
        self.slot_gap = wp.zeros(n, dtype=float, device=dev)
        self.slot_idx = wp.zeros(n, dtype=int, device=dev)
        self.count = wp.zeros(1, dtype=int, device=dev)
        self.pair = wp.zeros(n, dtype=int, device=dev)
        self.point = wp.zeros(n, dtype=wp.vec3, device=dev)
        self.normal = wp.zeros(n, dtype=wp.vec3, device=dev)
        self.gap = wp.zeros(n, dtype=float, device=dev)
        self.device = dev
        self.lanes = min(int(lanes), b["capacity"])

    def run(self):
        b, n, dev = self.src, self.slot_gap.shape[0], self.device
        cap = b["capacity"]
        wp.launch(reduce_clear, dim=n, inputs=[self.slot_gap, self.slot_idx, self.count], device=dev)
        args = [b["count"], cap, b["pair"], b["point"], b["gap"], self.inv_bin, self.slots, self.slot_gap]
        wp.launch(reduce_min, dim=self.lanes, inputs=args + [self.lanes], device=dev)
        wp.launch(reduce_claim, dim=self.lanes, inputs=args + [self.slot_idx, self.lanes], device=dev)
        wp.launch(reduce_compact, dim=n,
                  inputs=[self.slot_idx, b["pair"], b["point"], b["normal"], b["gap"], self.count,
                          self.pair, self.point, self.normal, self.gap], device=dev)

    def results(self) -> dict:
        m = int(self.count.numpy()[0])
        return {"count": m, "pair": self.pair.numpy()[:m].copy(), "point": self.point.numpy()[:m].copy(),
                "normal": self.normal.numpy()[:m].copy(), "gap": self.gap.numpy()[:m].copy()}
