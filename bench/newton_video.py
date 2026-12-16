"""Watch the nut-bolt runs: a slice through the bolt axis, as an animated GIF.

For each variant it simulates Newton's nut-and-bolt example (same setup as
``newton_equidistance.py``), and every ``--every`` frames draws, in the plane
through the bolt axis of one world:

* the bolt (blue) and the nut (orange), red where they overlap,
* the equal-distance surface dA = dB (green), drawn where both distances are
  below ``--band`` (the surface our method tracks),
* the contacts the solver received for that nut-bolt pair, within 1 mm of the
  plane: dots coloured by separation, with short normal ticks,
* a zoom on the thread flanks at the right of the bolt,
* a deep zoom (--deep mm wide) that follows the deepest overlap, with its depth.

It also prints how far each world's nut turned and dropped, to compare worlds.

    python bench/newton_video.py --variants newton_sdf ours_hierarchical_0.25 --frames 240 --every 4
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys

import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench import newton_equidistance as ne  # noqa: E402

NUT = (0.95, 0.68, 0.38)
BOLT = (0.58, 0.68, 0.84)
BOTH = (0.86, 0.18, 0.18)


def quat_matrix(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def to_local(x, p):
    """World points p (n, 3) into the frame of transform x (xyz + quat xyzw)."""
    return (p - x[:3]) @ quat_matrix(x[3:7])


def to_world(x, p):
    return p @ quat_matrix(x[3:7]).T + x[:3]


def build(name, args):
    if name == "newton_hydro":
        mod = importlib.import_module(ne.HYDRO_MOD)
        cls = mod.Example
    else:
        mod = importlib.import_module(ne.SDF_MOD)
        cls = mod.Example
        if name.startswith("ours_"):
            _, method, cell_mm = name.split("_")
            cls = ne.make_ours_class(mod.Example, method=method, cell=float(cell_mm) * 1e-3, eps=args.eps,
                                     slots=args.slots, grid_cache={})
    viewer, a = ne._init(mod, args.world_count, args.device)
    return cls(viewer, a)


def record(name, args):
    from sdfcd.newton_adapter import mesh_grid  # noqa: PLC0415

    ex = build(name, args)
    model = ex.model
    pairs = ne.nut_bolt_shape_pairs(model)
    shape_body = model.shape_body.numpy()
    nut_bodies = shape_body[pairs[:, 0]]
    s_nut, s_bolt = (int(s) for s in pairs[args.world])
    b_nut, b_bolt = int(shape_body[s_nut]), int(shape_body[s_bolt])
    tf = model.shape_transform.numpy()
    sc = model.shape_scale.numpy()
    cell = args.viz_cell
    grids = {}
    for s in (s_nut, s_bolt):
        src = model.shape_source[s]
        grids[s] = mesh_grid(src.vertices, src.indices, cell, 3e-3, transform=tf[s], scale=sc[s],
                             device=model.device)

    frames = []
    q0 = ex.state_0.body_q.numpy()[nut_bodies].copy()
    for f in range(args.frames):
        ex.step()
        if f % args.every:
            continue
        wp.synchronize()
        q = ex.state_0.body_q.numpy()
        n = int(ex.contacts.rigid_contact_count.numpy()[0])
        s0 = ex.contacts.rigid_contact_shape0.numpy()[:n]
        s1 = ex.contacts.rigid_contact_shape1.numpy()[:n]
        sel = ((s0 == s_nut) & (s1 == s_bolt)) | ((s0 == s_bolt) & (s1 == s_nut))
        idx = np.nonzero(sel)[0]
        cts = []
        if len(idx):
            p0 = ex.contacts.rigid_contact_point0.numpy()[idx]
            p1 = ex.contacts.rigid_contact_point1.numpy()[idx]
            nn = ex.contacts.rigid_contact_normal.numpy()[idx]
            m0 = ex.contacts.rigid_contact_margin0.numpy()[idx]
            m1 = ex.contacts.rigid_contact_margin1.numpy()[idx]
            for k, i in enumerate(idx):
                xa = q[shape_body[s0[i]]]
                xb = q[shape_body[s1[i]]]
                w0 = to_world(xa, p0[k][None])[0]
                w1 = to_world(xb, p1[k][None])[0]
                sep = float(np.dot(nn[k], w1 - w0) - m0[k] - m1[k])
                cts.append((0.5 * (w0 + w1), nn[k] if s0[i] == s_nut else -nn[k], sep))
        frames.append({"f": f, "nut": q[b_nut].copy(), "bolt": q[b_bolt].copy(), "contacts": cts,
                       "ncontacts": len(idx)})
    q1 = ex.state_0.body_q.numpy()[nut_bodies]
    turn = np.degrees(ne._quat_angle(q0[:, 3:], q1[:, 3:]))
    drop = 1e3 * (q0[:, 2] - q1[:, 2])
    return {"frames": frames, "grids": grids, "s_nut": s_nut, "s_bolt": s_bolt, "turn": turn, "drop": drop,
            "fps": getattr(ex, "fps", 60)}


def slice_image(rec, fr, u_rng, w_rng, px, band):
    """RGB image plus dA, dB on the plane through the bolt axis."""
    xb, xn = fr["bolt"], fr["nut"]
    rb = quat_matrix(xb[3:7])
    axis, e = rb[:, 2], rb[:, 0]
    us = np.arange(u_rng[0], u_rng[1], px)
    ws = np.arange(w_rng[1], w_rng[0], -px)
    U, W = np.meshgrid(us, ws)
    p = xb[:3] + U.reshape(-1, 1) * e + W.reshape(-1, 1) * axis
    da = rec["grids"][rec["s_nut"]].sample(to_local(xn, p)).reshape(U.shape)
    db = rec["grids"][rec["s_bolt"]].sample(to_local(xb, p)).reshape(U.shape)
    img = np.ones(U.shape + (3,))
    img[db < 0] = BOLT
    img[da < 0] = NUT
    img[(da < 0) & (db < 0)] = BOTH
    return img, da, db, U, W


def render(recs, args, path):
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    mm = 1e-3
    # Window from the first frame: whole nut plus some bolt below it.
    r0 = recs[0][1]
    g_n = r0["grids"][r0["s_nut"]]
    ext = g_n.origin + g_n.cell * (np.array(g_n.res) - 1)
    half = 0.5 * max(ext[0] - g_n.origin[0], ext[1] - g_n.origin[1]) - 2 * mm
    fr0 = r0["frames"][0]
    w_nut = float(np.dot(fr0["nut"][:3] - fr0["bolt"][:3], quat_matrix(fr0["bolt"][3:7])[:, 2]))
    u_rng = (-half, half)
    w_rng = (w_nut + g_n.origin[2] - 8 * mm, w_nut + ext[2] + 1 * mm)
    zu = (args.zoom_u[0] * mm, args.zoom_u[1] * mm)

    images = []
    n_frames = min(len(r["frames"]) for _, r in recs)
    for i in range(n_frames):
        fig, axes = plt.subplots(3, len(recs), figsize=(4.2 * len(recs), 12.6), dpi=args.dpi,
                                 gridspec_kw={"height_ratios": [1.15, 1, 1]}, squeeze=False)
        for col, (name, rec) in enumerate(recs):
            fr = rec["frames"][i]
            rb = quat_matrix(fr["bolt"][3:7])
            axis, e = rb[:, 2], rb[:, 0]
            nrm = np.cross(e, axis)
            w_now = float(np.dot(fr["nut"][:3] - fr["bolt"][:3], axis))
            zw = (w_now + args.zoom_w[0] * mm, w_now + args.zoom_w[1] * mm)
            windows = [(u_rng, w_rng, args.px * mm), (zu, zw, args.px_zoom * mm), None]
            for row in range(3):
                if row == 2:
                    # Deep zoom: centred on the deepest overlap (or closest approach) in the thread zoom.
                    k = np.unravel_index(np.argmin(np.maximum(da, db)), da.shape)
                    uc, wc = U[k], W[k]
                    h = 0.5 * args.deep * mm
                    windows[2] = ((uc - h, uc + h), (wc - h, wc + h), args.px_deep * mm)
                ur, wr, px = windows[row]
                ax = axes[row][col]
                img, da, db, U, W = slice_image(rec, fr, ur, wr, px, args.band * mm)
                extent = (ur[0] / mm, ur[1] / mm, wr[0] / mm, wr[1] / mm)
                ax.imshow(img, extent=extent, interpolation="nearest")
                eq = np.where((np.abs(da) < args.band * mm) & (np.abs(db) < args.band * mm), da - db, np.nan)
                if np.isfinite(eq).any():
                    ax.contour(U / mm, W / mm, eq, levels=[0.0], colors=["#1a9850"], linewidths=1.2)
                ax.contour(U / mm, W / mm, da, levels=[0.0], colors=["#7f3b08"], linewidths=0.6 if row < 2 else 0.3)
                ax.contour(U / mm, W / mm, db, levels=[0.0], colors=["#253494"], linewidths=0.6 if row < 2 else 0.3)
                for c, n, sep in fr["contacts"]:
                    d = c - fr["bolt"][:3]
                    if abs(np.dot(d, nrm)) > args.plane_tol * mm:
                        continue
                    u, w = np.dot(d, e) / mm, np.dot(d, axis) / mm
                    if not (extent[0] <= u <= extent[1] and extent[2] <= w <= extent[3]):
                        continue
                    col_c = "#d7191c" if sep < 0 else "#2c7bb6"
                    ax.plot(u, w, "o", ms=(3.5, 6, 8)[row], color=col_c, mec="k", mew=0.4)
                    L = (1.2, 0.4, 0.08)[row]
                    ax.plot([u, u + L * np.dot(n, e)], [w, w + L * np.dot(n, axis)], "-", color="k", lw=0.8)
                ax.set_xlim(extent[0], extent[1])
                ax.set_ylim(extent[2], extent[3])
                ax.set_aspect("equal")
                ax.tick_params(labelsize=7)
                if row == 0:
                    t = fr["f"] / rec["fps"]
                    seps = [s for _, _, s in fr["contacts"]]
                    worst = f"{min(seps) * 1e3:+.3f} mm" if seps else "none"
                    ax.set_title(f"{name}\nt={t:.2f}s  contacts {fr['ncontacts']}  min sep {worst}", fontsize=8)
                    ax.set_xlabel("mm across the bolt", fontsize=7)
                elif row == 1:
                    ax.set_title("zoom on the thread", fontsize=8)
                    ax.set_xlabel("mm from the bolt axis", fontsize=7)
                else:
                    # Overlap depth in this slice: -(dA + dB) where both are inside.
                    pen = np.where((da < 0) & (db < 0), -(da + db), 0.0).max() / mm
                    ax.set_title(f"deep zoom ({args.deep:g} mm wide) on the deepest overlap\n"
                                 f"overlap depth in slice {pen * 1e3:.0f} um", fontsize=8)
                    ax.set_xlabel("mm from the bolt axis", fontsize=7)
        fig.suptitle("Slice through the bolt axis: bolt blue, nut orange, overlap red, "
                     "equal-distance surface green; contacts red = overlapping, blue = gap", fontsize=8)
        fig.tight_layout()
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        images.append(Image.fromarray(buf))
    images[0].save(path, save_all=True, append_images=images[1:], duration=int(1000 / args.gif_fps), loop=0)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variants", nargs="+", default=["newton_sdf", "ours_hierarchical_0.25"])
    ap.add_argument("--world-count", type=int, default=1)
    ap.add_argument("--world", type=int, default=0, help="which world to film")
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--eps", type=float, default=1.0e-3)
    ap.add_argument("--slots", type=int, default=128)
    ap.add_argument("--viz-cell", type=float, default=1.0e-4, help="grid cell for drawing [m]")
    ap.add_argument("--px", type=float, default=0.1, help="pixel size, full view [mm]")
    ap.add_argument("--px-zoom", type=float, default=0.02, help="pixel size, zoom [mm]")
    ap.add_argument("--zoom-u", type=float, nargs=2, default=[6.5, 12.5], help="zoom window across [mm]")
    ap.add_argument("--zoom-w", type=float, nargs=2, default=[-6.0, 2.0], help="zoom window along axis [mm]")
    ap.add_argument("--deep", type=float, default=0.6, help="deep-zoom window size [mm]")
    ap.add_argument("--px-deep", type=float, default=0.003, help="pixel size, deep zoom [mm]")
    ap.add_argument("--band", type=float, default=1.5, help="draw dA=dB where both are below this [mm]")
    ap.add_argument("--plane-tol", type=float, default=1.0, help="show contacts this close to the plane [mm]")
    ap.add_argument("--dpi", type=int, default=90)
    ap.add_argument("--gif-fps", type=float, default=12)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="nut_bolt_slice.gif")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    wp.config.quiet = True

    recs, summary = [], {}
    for name in args.variants:
        rec = record(name, args)
        recs.append((name, rec))
        summary[name] = {"nut_turn_deg_per_world": [round(float(x), 1) for x in rec["turn"]],
                         "nut_drop_mm_per_world": [round(float(x), 2) for x in rec["drop"]]}
        print(name, json.dumps(summary[name]))
    path = render(recs, args, args.out)
    print("wrote", path)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(summary, fh, indent=1)


if __name__ == "__main__":
    main()
