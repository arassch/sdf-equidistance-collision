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


@pytest.mark.parametrize("slots", [0, 64])
def test_points_tracking_matches_search(atlas, slots):
    """Contact-point tracking: same contacts as a full search every frame, within point_tol."""
    kw = dict(slots=slots, bin_size=4 * H) if slots else {}
    tol = 0.1 * H
    full = sdfcd.Detector(atlas, [1, 0], [[0, 1]], EPS, method="hierarchical", **kw)
    pts = sdfcd.Detector(atlas, [1, 0], [[0, 1]], EPS, method="points", point_tol=tol, **kw)
    n = 120
    for pos, q in path(n):
        poses = sdfcd.make_poses(pos, q, device=DEVICE)
        full.run(poses)
        pts.run(poses)
        a, b = full.results(), pts.results()
        assert not b["overflow"]
        assert (a["count"] > 0) == (b["count"] > 0), a["frame"]
        if a["count"]:
            assert abs(a["pair_min_gap"][0] - b["pair_min_gap"][0]) <= tol + 1e-4, a["frame"]
            # Same patch coverage: the full search's contacts have a tracked one
            # within a cell (a bin when binned). Counts differ a little: cells are
            # fixed at search time. A few points stray at deep overlaps (the ball
            # sinks up to the box's half height here). With bins, a hash slot's
            # point is chosen at search time, so a slot shared by several bins
            # can keep a different bin's point than a fresh search would.
            d = np.linalg.norm(a["point"][:, None, :] - b["point"][None, :, :], axis=2).min(axis=1)
            assert np.mean(d > (4 * H if slots else H)) <= (0.1 if slots else 0.02), a["frame"]
            assert abs(a["count"] - b["count"]) <= max(3, (0.3 if slots else 0.2) * a["count"]), a["frame"]
    st = pts.point_stats()
    assert st["frames"] == n
    assert st["pair_searches"] < n // 2  # most frames reuse the tracked points


def test_points_skip_when_resting(atlas):
    """No relative motion: no re-search and no re-refinement after the first frame."""
    d = sdfcd.Detector(atlas, [1, 0], [[0, 1]], EPS, method="points")
    poses = sdfcd.make_poses([[0, 0, 0], [0.2, 0.3 + 0.6 - 0.04, 0.0]], device=DEVICE)
    d.run(poses)
    first = d.results()
    for _ in range(5):
        d.run(poses)
    last = d.results()
    st = d.point_stats()
    assert st["pair_searches"] == 1
    assert st["points_refined"] == first["points"]  # only the first frame refined
    assert last["count"] == first["count"]
    assert abs(last["pair_min_gap"][0] - first["pair_min_gap"][0]) < 1e-7
