"""Hierarchical and tracked search must find what brute force finds."""
import numpy as np
import pytest
import warp as wp

import sdfcd

wp.config.quiet = True
DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"
H = 0.05
EPS = 0.1
PAD = EPS + 6 * H


@pytest.fixture(scope="module")
def atlas():
    grids = [sdfcd.sphere_grid(0.6, H, PAD), sdfcd.box_grid([0.5, 0.3, 0.4], H, PAD)]
    return sdfcd.GridAtlas(grids, device=DEVICE)


def detectors(atlas, **kw):
    return {m: sdfcd.Detector(atlas, [1, 0], [[0, 1]], EPS, method=m, **kw) for m in sdfcd.narrowphase.METHODS}


def path(n):
    """Sphere sweeping past a rotating box: approach, near miss, contact, separation."""
    for f in range(n):
        t = f / max(1, n - 1)
        pos_box = np.array([0.0, 0.0, 0.0])
        q_box = sdfcd.quat_axis_angle([0.2, 1.0, 0.1], 1.5 * t)
        pos_ball = np.array([-1.6 + 3.2 * t, 0.95 - 0.35 * np.sin(np.pi * t), 0.05])
        yield [pos_box, pos_ball], [q_box, [0, 0, 0, 1]]


@pytest.mark.parametrize("subcull", [True, False])
def test_static_agreement(atlas, subcull):
    dets = detectors(atlas, subcull=subcull)
    pos, q = [[0, 0, 0], [0.2, 0.3 + 0.6 + 0.04, 0.0]], None
    poses = sdfcd.make_poses(pos, q, device=DEVICE)
    res = {}
    for m, d in dets.items():
        d.run(poses)
        res[m] = d.results()
    b = res["brute"]
    assert b["count"] > 0
    for m in ("hierarchical", "tracked"):
        assert res[m]["count"] == b["count"], m
        assert abs(res[m]["pair_min_gap"][0] - b["pair_min_gap"][0]) < 1e-6, m


def test_tracking_follows_slow_motion(atlas):
    """Pure tracking (no periodic re-seed) matches brute force every frame.

    The ball moves about 1.1 cells per frame, so the tracking window must reach
    2 cells: radius >= ceil(motion per frame / cell) + 1.
    """
    n = 60
    dets = detectors(atlas, reseed_every=0, track_radius=2)
    seen_contact = seen_near = False
    for pos, q in path(n):
        poses = sdfcd.make_poses(pos, q, device=DEVICE)
        for d in dets.values():
            d.run(poses)
        b = dets["brute"].results()
        for m in ("hierarchical", "tracked"):
            r = dets[m].results()
            assert r["count"] == b["count"], (m, b["frame"])
            assert abs(r["pair_min_gap"][0] - b["pair_min_gap"][0]) < 1e-6, (m, b["frame"])
        g = b["pair_min_gap"][0]
        seen_contact |= g < 0
        seen_near |= 0 <= g <= EPS
    assert seen_contact and seen_near


def test_reseed_recovers_after_teleport(atlas):
    """A contact appearing far from the tracked surface is found at the next re-seed."""
    d = sdfcd.Detector(atlas, [1, 0], [[0, 1]], EPS, method="tracked", reseed_every=4)
    touching_top = [[0, 0, 0], [0.0, 0.3 + 0.6 - 0.02, 0.0]]
    touching_side = [[0, 0, 0], [0.5 + 0.6 - 0.02, 0.0, 0.0]]
    d.run(sdfcd.make_poses(touching_top, device=DEVICE))
    assert d.results()["count"] > 0
    found_at = None
    for f in range(1, 9):
        d.run(sdfcd.make_poses(touching_side, device=DEVICE))
        if d.results()["count"] > 0:
            found_at = f
            break
    assert found_at is not None and found_at <= 4
