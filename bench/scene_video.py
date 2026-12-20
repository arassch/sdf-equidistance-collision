"""Slice videos for the other Newton scenes: bricks, Panda (pen), RJ45.

For each variant it runs the scene's bench (same setup as ``newton_bricks.py``,
``newton_panda.py``, ``newton_rj45.py``), and every ``--every`` frames draws a
slice through a plane attached to one body (or the world):

* bricks: vertical plane through a stud row of the blue (bottom) brick, so the
  studs, tubes and the stack above are cut;
* panda:  plane through the pen axis and the finger-closing direction, so the
  pads gripping the pen are cut;
* rj45:   vertical plane along the insertion axis through the plug centre, so
  plug, latch and socket are cut.

Each shape gets its own colour, overlaps are red, and the contacts the solver
received on the compared pairs (within ``--plane-tol`` of the plane) are drawn
as dots (red = overlapping, blue = gap) with normal ticks. Columns are variants.
A second row zooms (``--zoom`` mm) on the deepest overlap in the slice, with its
depth printed.

    python bench/scene_video.py bricks --out bricks.gif
"""
from __future__ import annotations

import argparse
import importlib
import os
import sys
import types

import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.newton_video import quat_matrix, to_local, to_world  # noqa: E402

PALETTE = [(0.58, 0.68, 0.84), (0.95, 0.68, 0.38), (0.62, 0.80, 0.55), (0.80, 0.65, 0.85),
           (0.95, 0.85, 0.45), (0.65, 0.85, 0.85), (0.85, 0.60, 0.60), (0.70, 0.70, 0.70)]
OVERLAP = (0.86, 0.18, 0.18)
IGNORED = (0.72, 0.62, 0.86)  # overlap of shapes that never collide (e.g. the jointed latch and plug)
MM = 1e-3


def scene_setup(scene, variant, a):
    """Build the example for one variant; return (ex, step(f), plane(ex, q) -> (origin, u, v))."""
    if scene == "bricks":
        nb = importlib.import_module("bench.newton_bricks")
        mod = importlib.import_module(nb.MOD)
        bv = variant if variant in ("newton", "newton_mesh", "ours") else "newton"
        cls = nb.make_class(mod.Example, bv, cell=a.cell * MM, eps=1e-3,
                            slots=128, method="hierarchical", grid_cache={})
        viewer, args = nb._init(mod, a.device)
        ex = cls(viewer, args)

        def plane(ex, q):
            blue = q[ex.brick_bodies[2]]
            r = quat_matrix(blue[3:7])
            origin = blue[:3] + r @ np.array([0.0, 0.004, 0.0])  # through one stud row
            return origin, r[:, 0], r[:, 2]

        return ex, (lambda f: ex.step()), plane, (-20.0, 20.0), (-5.0, 32.0)
    if scene in ("panda", "panda_cube"):
        npd = importlib.import_module("bench.newton_panda")
        mod = importlib.import_module(npd.MOD)
        # The setup that holds the pen (0.5 mm cells, Newton's rule, hydro-style stiffness).
        ns = types.SimpleNamespace(scene="pen" if scene == "panda" else "cube", world_count=1, device=a.device,
                                   cell=0.5, eps=2e-3, slots=128, method="hierarchical", select="newton",
                                   stiffness="hydro", reduce="none")
        cls = npd.make_class(mod.Example, "ours" if variant == "ours" else "newton_hydro", ns, {})
        viewer, args = npd._init(mod, ns)
        ex = cls(viewer, args)

        def plane(ex, q):
            pen = q[ex.object_body_local]
            r = quat_matrix(pen[3:7])
            return pen[:3], r[:, 2], r[:, 1]  # pen axis, finger-closing direction

        return ex, (lambda f: ex.step()), plane, (-75.0, 75.0), (-25.0, 25.0)
    if scene == "rj45":
        nr = importlib.import_module("bench.newton_rj45")
        mod = importlib.import_module(nr.MOD)
        ns = types.SimpleNamespace(cell=0.1, eps=1e-3, slots=64, method="hierarchical", push=30.0, t_in=1.5,
                                   t_hold=0.5, t_out=1.0, t_after=0.5, select=0, kh=1.0e10)
        import dataclasses  # noqa: PLC0415

        if not hasattr(mod, "_ORIG_CFG"):
            mod._ORIG_CFG = (mod.SHAPE_CFG, mod.LATCH_SHAPE_CFG)
        mod.SHAPE_CFG, mod.LATCH_SHAPE_CFG = mod._ORIG_CFG
        if variant in ("hydro", "newton_hydro"):  # same as bench/newton_rj45.py's newton_hydro
            mod.SHAPE_CFG = dataclasses.replace(mod.SHAPE_CFG, is_hydroelastic=True, kh=ns.kh)
            mod.LATCH_SHAPE_CFG = dataclasses.replace(mod.LATCH_SHAPE_CFG, is_hydroelastic=True, kh=ns.kh)
        rv = "ours" if variant == "ours" else ("newton_hydro" if "hydro" in variant else "newton")
        cls = nr.make_class(mod.Example, rv, ns, {})
        viewer, args = nr._init(mod, a.device)
        ex = cls(viewer, args)
        rest = np.array([float(x) for x in ex._rest_pos])

        def plane(ex, q):
            return rest, np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])

        return ex, (lambda f: ex.scripted_step(f * ex.frame_dt)), plane, (-10.0, 40.0), (-12.0, 12.0)
    if scene == "thin":
        # "<newton|hydro|ours>[-t<plate mm>]": a nut dropped on a thin plate (bench/newton_thin.py)
        nt = importlib.import_module("bench.newton_thin")
        thick = 1.0
        if "-t" in variant:
            variant, t = variant.split("-t")
            thick = float(t)
        name = {"newton": "newton_sdf", "hydro": "newton_hydro"}.get(variant, variant)
        ns = types.SimpleNamespace(size=60.0, thickness=thick, drop=30.0, tilt=35.0, world_count=1,
                                   device=a.device, cell=0.25, eps=1.0, slots=128, fine_scale=1, hydro_res=None,
                                   density_scale=1.0, substeps=None, collide_every=None)
        ex = nt.build(name, ns, {})
        return ex, (lambda f: ex.step()), None, None, None
    if scene == "nutbolt":
        ne = importlib.import_module("bench.newton_equidistance")
        # "<variant>-s<S>c<K>": S substeps per frame, collide every K substeps (default: the example's own)
        substeps = collide_every = None
        density = 1.0
        if "-x" in variant:  # "-x5": parts 5x denser (5x the load on the threads)
            variant, dx = variant.split("-x")
            density = float(dx)
        if "-s" in variant:
            variant, sk = variant.split("-s")
            substeps, collide_every = (int(x) for x in sk.split("c"))
        if variant == "hydro":
            mod = importlib.import_module(ne.HYDRO_MOD)
            cls = mod.Example
        else:
            mod = importlib.import_module(ne.SDF_MOD)
            cls = mod.Example
            if variant == "ours":
                cls = ne.make_ours_class(mod.Example, method="hierarchical", cell=0.25e-3, eps=1e-3, slots=128,
                                         grid_cache={}, select="newton")
        if substeps:
            cls = ne.make_uniform_class(cls, substeps, collide_every)
        viewer, args = ne._init(mod, 1, a.device)
        undo = ne.scale_density(mod, density)
        try:
            ex = cls(viewer, args)
        finally:
            undo()
        return ex, (lambda f: ex.step()), None, None, None
    raise ValueError(scene)


def default_frames(scene):
    return {"bricks": 990, "panda": 720, "panda_cube": 720, "rj45": 210, "nutbolt": 240, "thin": 240}[scene]


def pairs_of(ex):
    for name in ("brick_pairs", "eq_pairs", "conn_pairs"):
        if hasattr(ex, name):
            return np.asarray(getattr(ex, name)).reshape(-1, 2)
    raise AttributeError("no pair list")


def record(scene, variant, a):
    from sdfcd.newton_adapter import _shape_geometry, mesh_grid  # noqa: PLC0415

    ex, step, plane, ur, vr = scene_setup(scene, variant, a)
    model = ex.model
    pairs = pairs_of(ex)
    shapes = [int(s) for s in np.unique(pairs)]
    sb = model.shape_body.numpy()
    tf = model.shape_transform.numpy()
    sc = model.shape_scale.numpy()
    grids, cache = {}, {}
    for s in shapes:
        # Baked in the shape's own frame, so shapes sharing a mesh (the floor bricks) share a grid;
        # coarser for large shapes (the Panda table) to bound memory.
        v, f, scale = _shape_geometry(model, s, sc[s])
        v = np.asarray(v, dtype=np.float64) * (scale if scale is not None else 1.0)
        ext = float((v.max(0) - v.min(0)).max())
        cell = max(a.viz_cell * MM, ext / 300.0)
        key = (len(v), round(float(v.sum()), 9), cell)
        if key not in cache:
            cache[key] = mesh_grid(v, f, cell, 2e-3, device=model.device)
        grids[s] = cache[key]
    pair_set = {(int(x), int(y)) for x, y in pairs} | {(int(y), int(x)) for x, y in pairs}

    frames = []
    n_frames = a.frames or default_frames(scene)
    for f in range(n_frames):
        step(f)
        if f % a.every:
            continue
        wp.synchronize()
        q = np.concatenate([ex.state_0.body_q.numpy(), [[0, 0, 0, 0, 0, 0, 1]]], axis=0)
        c = ex.contacts
        n = min(int(c.rigid_contact_count.numpy()[0]), c.rigid_contact_max)
        s0 = c.rigid_contact_shape0.numpy()[:n]
        s1 = c.rigid_contact_shape1.numpy()[:n]
        idx = [i for i in range(n) if (int(s0[i]), int(s1[i])) in pair_set]
        cts = []
        if idx:
            p0 = c.rigid_contact_point0.numpy()[idx]
            p1 = c.rigid_contact_point1.numpy()[idx]
            nn = c.rigid_contact_normal.numpy()[idx]
            m0 = c.rigid_contact_margin0.numpy()[idx]
            m1 = c.rigid_contact_margin1.numpy()[idx]
            for k, i in enumerate(idx):
                w0 = to_world(q[sb[s0[i]]], p0[k][None])[0]
                w1 = to_world(q[sb[s1[i]]], p1[k][None])[0]
                cts.append((0.5 * (w0 + w1), nn[k], float(np.dot(nn[k], w1 - w0) - m0[k] - m1[k])))
        frames.append({"f": f, "q": q, "plane": plane(ex, q), "contacts": cts})
    return {"frames": frames, "grids": grids, "shapes": shapes, "pairs": pairs, "shape_body": sb, "shape_tf": tf, "u": ur, "v": vr,
            "fps": getattr(ex, "fps", 60)}


def slice_image(rec, fr, ur, vr, px):
    origin, eu, ev = fr["plane"]
    us = np.arange(ur[0], ur[1], px)
    vs = np.arange(vr[1], vr[0], -px)
    U, V = np.meshgrid(us, vs)
    p = origin + U.reshape(-1, 1) * eu + V.reshape(-1, 1) * ev
    img = np.ones(U.shape + (3,))
    inside = np.zeros(U.shape, dtype=np.int32)
    dists = []
    for k, s in enumerate(rec["shapes"]):
        x = fr["q"][rec["shape_body"][s]]
        d = rec["grids"][s].sample(to_local(rec["shape_tf"][s], to_local(x, p))).reshape(U.shape)
        img[d < 0] = PALETTE[k % len(PALETTE)]
        inside += d < 0
        dists.append(d)
    # Red only where a compared (colliding) pair overlaps; other overlaps in lilac.
    img[inside > 1] = IGNORED
    pos = {sh: k for k, sh in enumerate(rec["shapes"])}
    depth = np.zeros(U.shape)
    closest = np.full(U.shape, np.inf)
    for s0, s1 in rec["pairs"]:
        d0, d1 = dists[pos[int(s0)]], dists[pos[int(s1)]]
        both = (d0 < 0) & (d1 < 0)
        img[both] = OVERLAP
        depth = np.maximum(depth, np.where(both, -(d0 + d1), 0.0))
        closest = np.minimum(closest, np.maximum(d0, d1))
    return img, U, V, closest, depth


def render(recs, a, path):
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    images = []
    n = min(len(r["frames"]) for _, r in recs)
    for i in range(n):
        fig, axes = plt.subplots(2, len(recs), figsize=(5.0 * len(recs), 9.0), dpi=a.dpi, squeeze=False)
        for col, (name, rec) in enumerate(recs):
            fr = rec["frames"][i]
            ur = (rec["u"][0] * MM, rec["u"][1] * MM)
            vr = (rec["v"][0] * MM, rec["v"][1] * MM)
            img, U, V, D, depth = slice_image(rec, fr, ur, vr, a.px * MM)
            k = np.unravel_index(np.argmax(depth) if depth.max() > 0 else np.argmin(D), depth.shape)
            h = 0.5 * a.zoom * MM
            zr = ((U[k] - h, U[k] + h), (V[k] - h, V[k] + h))
            zimg, ZU, ZV, ZD, zdepth = slice_image(rec, fr, zr[0], zr[1], a.px_zoom * MM)
            origin, eu, ev = fr["plane"]
            en = np.cross(eu, ev)
            for row, (im, uu, vv, rr) in enumerate([(img, U, V, (ur, vr)), (zimg, ZU, ZV, zr)]):
                ax = axes[row][col]
                ext = (rr[0][0] / MM, rr[0][1] / MM, rr[1][0] / MM, rr[1][1] / MM)
                ax.imshow(im, extent=ext, interpolation="nearest")
                for p, nrm, sep in fr["contacts"]:
                    if sep > a.near * MM:
                        continue  # far speculative contacts sit between the bodies, i.e. in mid-air
                    d = p - origin
                    if abs(np.dot(d, en)) > a.plane_tol * MM:
                        continue
                    cu, cv = np.dot(d, eu) / MM, np.dot(d, ev) / MM
                    if not (ext[0] <= cu <= ext[1] and ext[2] <= cv <= ext[3]):
                        continue
                    ax.plot(cu, cv, "o", ms=3 if row == 0 else 6, mfc="#d7191c" if sep < 0 else "none",
                            mec="#d7191c" if sep < 0 else "#2c7bb6", mew=0.8)
                    L = 0.04 * (ext[1] - ext[0])
                    ax.plot([cu, cu + L * np.dot(nrm, eu)], [cv, cv + L * np.dot(nrm, ev)], "-", color="k", lw=0.7)
                ax.set_xlim(ext[0], ext[1])
                ax.set_ylim(ext[2], ext[3])
                ax.set_aspect("equal")
                ax.tick_params(labelsize=7)
                if row == 0:
                    seps = [s for _, _, s in fr["contacts"]]
                    worst = f"{min(seps) * 1e3:+.3f} mm" if seps else "none"
                    near = sum(s <= a.near * MM for s in seps)
                    ax.set_title(f"{name}\nt={fr['f'] / rec['fps']:.2f}s  contacts {len(seps)} ({near} within {a.near:g} mm)"
                                 f"  min sep {worst}",
                                 fontsize=8)
                else:
                    ax.set_title(f"zoom ({a.zoom:g} mm) on the deepest overlap in the slice: "
                                 f"{1e6 * float(zdepth.max()):.0f} um", fontsize=8)
                ax.set_xlabel("mm", fontsize=7)
        fig.suptitle(f"{a.scene}: slice; shapes coloured, overlap red (lilac: parts that never collide); contacts: filled red = overlapping, "
                     f"open blue = gap under {a.near:g} mm (farther ones hidden; they sit between the bodies)",
                     fontsize=8)
        fig.tight_layout()
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()))
        plt.close(fig)
    images[0].save(path, save_all=True, append_images=images[1:], duration=int(1000 / a.gif_fps), loop=0)
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", choices=["bricks", "panda", "rj45"])
    ap.add_argument("--variants", nargs="+", default=["newton", "ours"])
    ap.add_argument("--frames", type=int, default=0, help="0 = the whole scripted task")
    ap.add_argument("--every", type=int, default=0, help="0 = about 100 GIF frames")
    ap.add_argument("--cell", type=float, default=0.2, help="our grid cell for bricks [mm]")
    ap.add_argument("--viz-cell", type=float, default=0.1, help="drawing grid cell [mm]")
    ap.add_argument("--px", type=float, default=0.1, help="pixel size [mm]")
    ap.add_argument("--zoom", type=float, default=1.0, help="zoom window [mm]")
    ap.add_argument("--px-zoom", type=float, default=0.005, help="zoom pixel size [mm]")
    ap.add_argument("--plane-tol", type=float, default=1.0, help="show contacts this close to the plane [mm]")
    ap.add_argument("--near", type=float, default=0.5, help="draw only contacts with a gap below this [mm]")
    ap.add_argument("--dpi", type=int, default=80)
    ap.add_argument("--gif-fps", type=float, default=10)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if not a.every:
        a.every = max(1, (a.frames or default_frames(a.scene)) // 100)
    wp.init()
    recs = []
    for v in a.variants:
        recs.append((v, record(a.scene, v, a)))
        print("recorded", v, len(recs[-1][1]["frames"]), "frames", flush=True)
    out = a.out or f"{a.scene}_slice.gif"
    print("wrote", render(recs, a, out))


if __name__ == "__main__":
    main()
