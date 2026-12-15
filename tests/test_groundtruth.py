"""Ground-truth tests on shapes with closed-form answers.

Runs on CUDA when available, otherwise on Warp's CPU backend. Each case checks
the pair's minimum gap (signed separation; negative = penetration depth), the
normal and contact point of the deepest contact, and that bodies farther apart
than the near-contact margin report nothing.
"""
import math

import numpy as np
import pytest
import warp as wp

import sdfcd

wp.config.quiet = True
DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"

H = 0.05          # grid cell size
EPS = 0.1         # near-contact margin
PAD = EPS + 4 * H
GAP_TOL = 0.5 * H
ANGLE_TOL_DEG = 8.0


def run_pair(grids, body_grid, positions, quats=None):
    atlas = sdfcd.GridAtlas(grids, device=DEVICE)
    det = sdfcd.Detector(atlas, body_grid, [[0, 1]], EPS)
    poses = sdfcd.make_poses(positions, quats, device=DEVICE)
    det.run(poses)
    return det.results()


def deepest(res):
    i = int(np.argmin(res["gap"]))
    return res["gap"][i], res["point"][i], res["normal"][i]


def angle_deg(u, v):
    u = np.asarray(u, float) / np.linalg.norm(u)
    v = np.asarray(v, float) / np.linalg.norm(v)
    return math.degrees(math.acos(np.clip(np.dot(u, v), -1.0, 1.0)))


@pytest.fixture(scope="module")
def spheres():
    return sdfcd.sphere_grid(1.0, H, PAD), sdfcd.sphere_grid(0.6, H, PAD)


# Off-axis direction and non-zero translations for both bodies: catches any
# frame mix-up (the 2013 code sampled B's SDF with world coordinates).
CA = np.array([0.7, -1.3, 2.1])
AXIS = np.array([1.0, 0.4, -0.3]) / np.linalg.norm([1.0, 0.4, -0.3])


@pytest.mark.parametrize("gap", [-0.12, -0.03, 0.0, 0.04, 0.09])
def test_sphere_sphere(spheres, gap):
    ga, gb = spheres
    ra, rb = 1.0, 0.6
    cb = CA + AXIS * (ra + rb + gap)
    qa = sdfcd.quat_axis_angle([0, 1, 1], 0.7)
    qb = sdfcd.quat_axis_angle([1, 0, 0], -1.1)
    res = run_pair([ga, gb], [0, 1], [CA, cb], [qa, qb])

    assert res["count"] > 0
    assert not res["overflow"]
    g, p, n = deepest(res)
    assert abs(g - gap) < GAP_TOL
    assert abs(res["pair_min_gap"][0] - g) < 1e-6
    # Normal points from B to A.
    assert angle_deg(n, -AXIS) < ANGLE_TOL_DEG
    # Contact point: middle of the gap (or of the overlap) on the centre line.
    expected_p = CA + AXIS * (ra + 0.5 * gap)
    assert np.linalg.norm(p - expected_p) < 2 * H


@pytest.mark.parametrize("gap", [EPS + 3 * H, 0.5, 2.0])
def test_sphere_sphere_far_reports_nothing(spheres, gap):
    ga, gb = spheres
    cb = CA + AXIS * (1.0 + 0.6 + gap)
    res = run_pair([ga, gb], [0, 1], [CA, cb])
    assert res["count"] == 0
    assert res["pair_min_gap"][0] > 1e29


@pytest.mark.parametrize("gap", [-0.08, 0.0, 0.06])
def test_sphere_on_slab(gap):
    """A sphere above a wide flat box (a floor). Exact gap = height - radius."""
    slab = sdfcd.box_grid([3.0, 0.25, 3.0], H, PAD)
    ball = sdfcd.sphere_grid(0.5, H, PAD)
    floor_pos = np.array([0.0, -0.25, 0.0])          # top face at y = 0
    ball_pos = np.array([0.4, 0.5 + gap, -0.3])
    res = run_pair([slab, ball], [0, 1], [floor_pos, ball_pos])
    assert res["count"] > 0
    g, p, n = deepest(res)
    assert abs(g - gap) < GAP_TOL
    assert angle_deg(n, [0, -1, 0]) < ANGLE_TOL_DEG    # from the ball (B) to the floor (A)


@pytest.mark.parametrize("gap", [-0.06, 0.05])
def test_rotated_box_stack(gap):
    """Box B rotated about y sits on box A; rotation about y keeps faces horizontal."""
    ha = [0.6, 0.3, 0.6]
    hb = [0.3, 0.2, 0.4]
    ga = sdfcd.box_grid(ha, H, PAD)
    gb = sdfcd.box_grid(hb, H, PAD)
    pa = np.array([1.0, 0.5, -2.0])
    pb = pa + np.array([0.05, ha[1] + hb[1] + gap, 0.1])
    qb = sdfcd.quat_axis_angle([0, 1, 0], math.radians(35))
    res = run_pair([ga, gb], [0, 1], [pa, pb], [[0, 0, 0, 1], qb])
    assert res["count"] > 0
    g, _, n = deepest(res)
    assert abs(g - gap) < GAP_TOL
    assert angle_deg(n, [0, -1, 0]) < ANGLE_TOL_DEG


def test_pair_order_is_symmetric(spheres):
    """Swapping A and B gives the same gap and the opposite normal."""
    ga, gb = spheres
    cb = CA + AXIS * (1.6 + 0.03)
    r1 = run_pair([ga, gb], [0, 1], [CA, cb])
    r2 = run_pair([gb, ga], [0, 1], [cb, CA])
    g1, _, n1 = deepest(r1)
    g2, _, n2 = deepest(r2)
    assert abs(g1 - g2) < GAP_TOL
    assert angle_deg(n1, -n2) < ANGLE_TOL_DEG
