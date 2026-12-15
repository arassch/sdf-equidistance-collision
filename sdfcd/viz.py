"""Animation of equal-distance tracking, contacts and near misses (matplotlib).

Runs the ``sweep`` scene (a ball sweeping past a spinning box) frame by frame
with the tracked detector, reads results back every frame (this is a
visualisation, not a timed loop), and draws the z = 0 slice:

* box and ball outlines (dA = 0, dB = 0);
* the equal-distance surface |dA| = |dB| where both bodies are within display
  range (dashed purple), restricted to same-sign regions as in the detector;
* cells the tracked method tested this frame (light grey) and the cells it
  keeps as the tracked surface (dark grey, whole 4x4x4 blocks), in the box's frame;
* contacts (red, gap <= 0) and near misses (orange, 0 < gap <= eps).

Side panels: minimum gap per frame (ground truth vs methods, eps band shaded)
and cells or points tested per frame for each method.

    from sdfcd.viz import sweep_animation
    anim = sweep_animation()
    from IPython.display import HTML; HTML(anim.to_jshtml())
"""
from __future__ import annotations

import numpy as np
import warp as wp

from . import scenarios
from .baselines import PointSampleDetector
from .narrowphase import Detector, GridAtlas, make_poses

COLORS = {"truth": "#222222", "brute": "#4c72b0", "hierarchical": "#55a868", "tracked": "#8172b2",
          "points": "#dd8452"}
CONTACT, NEAR = "#d62728", "#ff9f1c"


def capture(scene=None, device=None, track_radius: int = 2, reseed_every: int = 8):
    """Run every GPU method over the scene, keeping what the animation needs per frame."""
    scene = scene or scenarios.sweep()
    device = wp.get_device(device)
    atlas = GridAtlas([s.grid for s in scene.shapes], device=device)
    kw = dict(count_work=True)
    dets = {m: Detector(atlas, scene.body_grid, scene.pairs, scene.eps, method=m, track_radius=track_radius,
                        reseed_every=reseed_every, **kw) for m in ("brute", "hierarchical", "tracked")}
    dets["points"] = PointSampleDetector(atlas, scene.shapes, scene.body_grid, scene.pairs, scene.eps, **kw)
    F = scene.poses.shape[0]
    rec = {"gap": {m: np.full(F, np.nan) for m in dets}, "work": {m: np.zeros(F) for m in dets}, "frames": []}
    for f in range(F):
        poses = make_poses(scene.poses[f, :, :3], scene.poses[f, :, 3:], device=device)
        fr = {}
        for m, d in dets.items():
            d.run(poses)
            r = d.results()
            g = r["pair_min_gap"][0]
            rec["gap"][m][f] = g if g < 1e29 else np.nan
            rec["work"][m][f] = r["work"]
            if m == "tracked":
                fr["contacts"] = r
                fr["visited"] = d.visited_cells(0)
                fr["surface"] = d.surface_cells(0)
        rec["frames"].append(fr)
    return scene, rec


def _cell_quads(cells, grid, k_slice, rot_q, pos):
    """World-space squares (z = 0 slice) for grid cells (i, j, k) of body A."""
    if len(cells) == 0:
        return np.zeros((0, 4, 2))
    c = cells[cells[:, 2] == k_slice]
    if len(c) == 0:
        return np.zeros((0, 4, 2))
    h = grid.cell
    o = np.asarray(grid.origin)
    base = o[None, :2] + h * c[:, :2]
    corners = np.stack([base, base + [h, 0], base + [h, h], base + [0, h]], axis=1)  # (n, 4, 2)
    # rotation about z only in the sweep scene: apply the 2D part of the quaternion
    ang = 2 * np.arctan2(rot_q[2], rot_q[3])
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    return corners @ R.T + pos[None, None, :2]


def sweep_animation(scene=None, rec=None, device=None, interval: int = 80, display_range: float = 0.35,
                    resolution: int = 260, every: int = 1):
    """Build the FuncAnimation (call ``capture`` first to reuse results)."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from matplotlib.collections import PolyCollection

    if rec is None:
        scene, rec = capture(scene, device)
    F = scene.poses.shape[0]
    box, ball = scene.shapes[scene.body_grid[0]], scene.shapes[scene.body_grid[1]]
    grid = box.grid
    k_slice = int(np.floor((0.0 - grid.origin[2]) / grid.cell))

    x = np.linspace(-1.9, 1.9, resolution)
    y = np.linspace(-0.8, 1.6, int(resolution * 0.63))
    X, Y = np.meshgrid(x, y)
    P = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], axis=1)

    def fields(f):
        pa, pb = scene.poses[f, 0], scene.poses[f, 1]
        la = _inv_rot(P - pa[:3], pa[3:])
        lb = _inv_rot(P - pb[:3], pb[3:])
        da = box.sdf(la).reshape(X.shape)
        db = ball.sdf(lb).reshape(X.shape)
        return da, db

    fig = plt.figure(figsize=(12, 5.6))
    ax = fig.add_axes([0.04, 0.08, 0.5, 0.84])
    ag = fig.add_axes([0.61, 0.56, 0.37, 0.36])
    aw = fig.add_axes([0.61, 0.08, 0.37, 0.36])
    frames_idx = np.arange(F)
    truth = scene.truth[:, 0]

    ag.axhspan(0, scene.eps, color=NEAR, alpha=0.15, lw=0, label=f"near miss band (0 to {scene.eps})")
    ag.axhspan(min(truth.min(), -0.05) - 0.05, 0, color=CONTACT, alpha=0.08, lw=0, label="contact")
    ag.plot(frames_idx, truth, color=COLORS["truth"], lw=2, label="ground truth")
    for m in ("tracked", "points"):
        ag.plot(frames_idx, rec["gap"][m], "o", ms=3, color=COLORS[m], label=f"{m} (reported)")
    ag.set_ylim(min(truth.min(), -0.05) - 0.03, scene.eps * 2.5)
    ag.set_xlim(0, F - 1)
    ag.set_title("Minimum gap per frame (reported only within eps)", fontsize=10)
    ag.set_ylabel("gap")
    ag.legend(fontsize=7, loc="upper center", ncol=2, frameon=False)
    cur_g = ag.axvline(0, color="#999999", lw=1)

    for m in ("brute", "hierarchical", "tracked", "points"):
        aw.semilogy(frames_idx, np.maximum(rec["work"][m], 1), color=COLORS[m], lw=1.8,
                    label=m + (" (surface points)" if m == "points" else " (cells)"))
    aw.set_xlim(0, F - 1)
    aw.set_title("Work per frame: cells or points tested", fontsize=10)
    aw.set_xlabel("frame")
    aw.legend(fontsize=7, loc="lower right", frameon=False, ncol=2)
    cur_w = aw.axvline(0, color="#999999", lw=1)

    ax.set_aspect("equal")
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(y[0], y[-1])
    ax.set_xticks([])
    ax.set_yticks([])
    visited = PolyCollection([], facecolor="#d9d9d9", edgecolor="#bfbfbf", lw=0.3, zorder=1)
    surface = PolyCollection([], facecolor="#7f7f7f", edgecolor="#5f5f5f", lw=0.3, zorder=2)
    ax.add_collection(visited)
    ax.add_collection(surface)
    sc_c = ax.scatter([], [], s=18, color=CONTACT, zorder=5, label="contact (gap <= 0)")
    sc_n = ax.scatter([], [], s=18, color=NEAR, zorder=5, label="near miss (gap <= eps)")
    ax.plot([], [], color="#1f77b4", label="box (A)")
    ax.plot([], [], color="#2ca02c", label="ball (B)")
    ax.plot([], [], "--", color="#9467bd", label="equal-distance surface")
    ax.fill([], [], color="#d9d9d9", label="cells tested (tracked)")
    ax.fill([], [], color="#7f7f7f", label="tracked surface blocks")
    ax.legend(fontsize=7, loc="lower left", frameon=False, ncol=2)
    title = ax.set_title("", fontsize=11)
    contours = []

    def draw(f):
        for c in contours:
            c.remove()
        contours.clear()
        da, db = fields(f)
        contours.append(ax.contour(X, Y, da, [0], colors="#1f77b4", linewidths=1.6, zorder=3))
        contours.append(ax.contour(X, Y, db, [0], colors="#2ca02c", linewidths=1.6, zorder=3))
        fsurf = np.abs(da) - np.abs(db)
        mask = (da * db < 0) | (da + db > display_range)
        contours.append(ax.contour(X, Y, np.ma.array(fsurf, mask=mask), [0], colors="#9467bd",
                                   linewidths=1.4, linestyles="--", zorder=4))
        fr = rec["frames"][f]
        pa = scene.poses[f, 0]
        visited.set_verts(list(_cell_quads(fr["visited"], grid, k_slice, pa[3:], pa[:3])))
        surface.set_verts(list(_cell_quads(fr["surface"], grid, k_slice, pa[3:], pa[:3])))
        r = fr["contacts"]
        if r["count"] > 0:
            near_slice = np.abs(r["point"][:, 2]) < grid.cell
            pts, g = r["point"][near_slice], r["gap"][near_slice]
        else:
            pts, g = np.zeros((0, 3)), np.zeros(0)
        sc_c.set_offsets(pts[g <= 0, :2] if len(pts) else np.zeros((0, 2)))
        sc_n.set_offsets(pts[g > 0, :2] if len(pts) else np.zeros((0, 2)))
        t = truth[f]
        state = "CONTACT" if t <= 0 else ("NEAR MISS" if t <= scene.eps else "clear")
        title.set_text(f"frame {f:3d}   true gap {t:+.3f}   {state}   "
                       f"tracked tested {int(rec['work']['tracked'][f]):,} cells")
        cur_g.set_xdata([f, f])
        cur_w.set_xdata([f, f])
        return []

    return FuncAnimation(fig, draw, frames=range(0, F, every), interval=interval * every, blit=False)


def _inv_rot(v, q):
    """Rotate rows of v by the inverse of quaternion q (xyzw)."""
    u = -np.asarray(q[:3], dtype=np.float64)
    w = float(q[3])
    uv = v @ u
    return 2 * uv[:, None] * u + (w * w - u @ u) * v + 2 * w * np.cross(u, v)


def save_gif(path: str, scene=None, rec=None, device=None, fps: int = 12, dpi: int = 70, every: int = 1):
    """Render the animation to a GIF (Pillow writer)."""
    from matplotlib.animation import PillowWriter

    if rec is None:
        scene, rec = capture(scene, device)
    anim = sweep_animation(scene, rec, every=every)
    anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    return path
