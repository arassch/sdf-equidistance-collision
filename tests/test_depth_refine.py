"""Gap refinement along the surface and penetration depth at edges.

Near a box edge the trilinear grid itself is off by up to about a quarter of a
cell (interpolating a convex distance field overestimates it), so edge cases
use a tolerance of 0.35 cell; smooth cases are held tighter.
"""
import math

import numpy as np
import pytest
import warp as wp

import sdfcd
from sdfcd.scenarios import pair_gap

wp.config.quiet = True
DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"
H = 0.04
EPS = 0.1
PAD = EPS + 6 * H


@pytest.fixture(scope="module")
def scene():
    shapes = [sdfcd.make_box((0.5, 0.3, 0.4), H, PAD), sdfcd.make_sphere(0.45, H, PAD)]
    atlas = sdfcd.GridAtlas([s.grid for s in shapes], device=DEVICE)
    return shapes, atlas


def edge_pose(gap):
    """Ball facing the box's +x/+y edge (box rotated about z), at a given true gap."""
    q = sdfcd.quat_axis_angle([0, 0, 1], 0.3)
    d = np.array([math.cos(0.9), math.sin(0.9), 0.0])
    pos = np.array([[0.1, -0.2, 0.05], [0.0, 0.0, 0.0]])
    # walk the ball along d until the analytic gap matches
    lo, hi = 0.0, 3.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        pos[1] = pos[0] + mid * d
        g = pair_gap_np(q, pos)
        lo, hi = (mid, hi) if g < gap else (lo, mid)
    return pos, [q, [0, 0, 0, 1]]


def pair_gap_np(q, pos):
    shapes = [sdfcd.make_box((0.5, 0.3, 0.4), 1.0, 0.0, 1.0), None]
    pa = np.concatenate([pos[0], q])
    pb = np.concatenate([pos[1], [0, 0, 0, 1]])
    return pair_gap([shapes[0], type("S", (), {"kind": "sphere", "size": (0.45,)})()], 0, 1, pa, pb)


@pytest.mark.parametrize("method", sdfcd.METHODS)
@pytest.mark.parametrize("gap", [-0.08, -0.03, 0.02, 0.07])
def test_edge_gap_and_depth(scene, method, gap):
    shapes, atlas = scene
    pos, q = edge_pose(gap)
    det = sdfcd.Detector(atlas, [0, 1], [[0, 1]], EPS, method=method)
    det.run(sdfcd.make_poses(pos, q, device=DEVICE))
    r = det.results()
    assert r["count"] > 0
    assert abs(r["pair_min_gap"][0] - gap) < 0.35 * H, r["pair_min_gap"][0]


def test_equal_distance_depth_is_shallower_at_edges(scene):
    shapes, atlas = scene
    pos, q = edge_pose(-0.08)
    poses = sdfcd.make_poses(pos, q, device=DEVICE)
    out = {}
    for depth in ("surface", "equal_distance"):
        det = sdfcd.Detector(atlas, [0, 1], [[0, 1]], EPS, depth=depth)
        det.run(poses)
        out[depth] = det.results()["pair_min_gap"][0]
    assert abs(out["surface"] + 0.08) < 0.35 * H
    assert out["equal_distance"] > out["surface"] + 0.01


@pytest.mark.parametrize("gap", [0.013, 0.041, 0.077])
def test_refinement_improves_near_miss(gap):
    """Coarse grids, two spheres on a skew axis: refinement slides to the closest points."""
    h = 0.08
    shapes = [sdfcd.make_sphere(0.3, h, 0.5), sdfcd.make_sphere(0.25, h, 0.5)]
    atlas = sdfcd.GridAtlas([s.grid for s in shapes], device=DEVICE)
    d = np.array([0.3, 0.5, 0.81])
    d /= np.linalg.norm(d)
    p0 = np.array([0.011, 0.023, -0.017])
    poses = sdfcd.make_poses([p0, p0 + (0.55 + gap) * d], device=DEVICE)
    err = {}
    for refine in (0, 3):
        det = sdfcd.Detector(atlas, [0, 1], [[0, 1]], EPS, refine=refine)
        det.run(poses)
        err[refine] = abs(det.results()["pair_min_gap"][0] - gap)
    assert err[3] <= err[0]
    assert err[3] < 0.1 * h
