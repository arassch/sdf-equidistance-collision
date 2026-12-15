"""Point-sampling baseline, FCL reference and contact reduction."""
import numpy as np
import pytest
import warp as wp

import sdfcd
from sdfcd.baselines import FclReference, PointSampleDetector

wp.config.quiet = True
DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"
H = 0.05
EPS = 0.1
PAD = EPS + 6 * H
R = 0.5
HE = (0.4, 0.3, 0.35)


@pytest.fixture(scope="module")
def scene():
    shapes = [sdfcd.make_sphere(R, H, PAD), sdfcd.make_box(HE, H, PAD)]
    atlas = sdfcd.GridAtlas([s.grid for s in shapes], device=DEVICE)
    return shapes, atlas


def pose_for_gap(gap):
    """Sphere above the box's top face, offset sideways, box rotated about z."""
    q = sdfcd.quat_axis_angle([0, 0, 1], 0.4)
    return np.array([[0.3, -0.2, 0.1], [0.35, -0.15, 0.1 + HE[2] + R + gap]]), [q, [0, 0, 0, 1]]


@pytest.mark.parametrize("gap", [-0.06, 0.0, 0.05])
def test_points_baseline_gap(scene, gap):
    shapes, atlas = scene
    det = PointSampleDetector(atlas, shapes, [1, 0], [[0, 1]], EPS)
    pos, q = pose_for_gap(gap)
    det.run(sdfcd.make_poses(pos, q, device=DEVICE))
    r = det.results()
    assert r["count"] > 0
    assert abs(r["pair_min_gap"][0] - gap) < 0.5 * H
    # normal points from B (sphere, body 0) to A (box, body 1): downward
    assert np.all(r["normal"][:, 2] < -0.5)


def test_points_baseline_far(scene):
    shapes, atlas = scene
    det = PointSampleDetector(atlas, shapes, [1, 0], [[0, 1]], EPS)
    pos, q = pose_for_gap(0.3)
    det.run(sdfcd.make_poses(pos, q, device=DEVICE))
    assert det.results()["count"] == 0


@pytest.mark.parametrize("mode", ["gjk", "bvh"])
@pytest.mark.parametrize("gap", [0.02, 0.2])
def test_fcl_separated(scene, mode, gap):
    pytest.importorskip("fcl")
    if mode == "bvh":
        pytest.importorskip("trimesh")
    shapes, _ = scene
    ref = FclReference(shapes, mode)
    pos, q = pose_for_gap(gap)
    pa = np.concatenate([pos[1], [0, 0, 0, 1]])
    pb = np.concatenate([pos[0], q[0]])
    assert abs(ref.gap(0, 1, pa, pb) - gap) < 1e-3


def test_fcl_gjk_penetration(scene):
    pytest.importorskip("fcl")
    shapes, _ = scene
    ref = FclReference(shapes, "gjk")
    pos, q = pose_for_gap(-0.05)
    pa = np.concatenate([pos[1], [0, 0, 0, 1]])
    pb = np.concatenate([pos[0], q[0]])
    assert abs(ref.gap(0, 1, pa, pb) + 0.05) < 1e-3


@pytest.mark.parametrize("method", ["brute", "tracked"])
def test_reduction_keeps_deepest_and_bounds_count(scene, method):
    shapes, atlas = scene
    det = sdfcd.Detector(atlas, [1, 0], [[0, 1]], EPS, method=method)
    red = sdfcd.ContactReducer(det, slots=8, bin_size=0.1)
    pos, q = pose_for_gap(-0.03)
    det.run(sdfcd.make_poses(pos, q, device=DEVICE))
    red.run()
    full, r = det.results(), red.results()
    assert full["count"] > 8
    assert 1 <= r["count"] <= 8
    assert abs(r["gap"].min() - full["gap"].min()) < 1e-7
    # every kept contact is one of the original contacts
    for p, g in zip(r["point"], r["gap"]):
        d = np.linalg.norm(full["point"] - p, axis=1)
        k = np.argmin(d)
        assert d[k] < 1e-6 and full["gap"][k] == g
    # kept contacts are spread out: no two share a bin
    bins = {tuple(np.floor(p / 0.1).astype(int)) for p in r["point"]}
    assert len(bins) == r["count"]


def test_grid_surface_points_lie_on_grid_isosurface(scene):
    shapes, _ = scene
    for s in shapes:
        p = s.grid.project(s.points)
        assert np.abs(s.grid.sample(p)).max() < 1e-3
        # box corners get rounded off by the grid, so points move inward there
        assert np.linalg.norm(p - s.points, axis=1).max() < s.grid.cell


def test_points_grid_baseline_runs(scene):
    shapes, atlas = scene
    det = PointSampleDetector(atlas, shapes, [1, 0], [[0, 1]], EPS, surface="grid")
    pos, q = pose_for_gap(0.0)
    det.run(sdfcd.make_poses(pos, q, device=DEVICE))
    r = det.results()
    assert r["count"] > 0 and abs(r["pair_min_gap"][0]) < 0.5 * H
