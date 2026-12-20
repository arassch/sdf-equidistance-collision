"""Thin-feature scene: a steel nut dropped corner-first onto a thin static plate.

Same solver (MuJoCo-Warp) and settings as the nut-bolt benches; the bolt is
replaced by a thin square plate held 20 mm above the ground (a static shape,
like a sheet-metal shelf). The M20 nut falls from ``--drop`` mm onto one corner.
Each method builds its SDFs as in its own Newton example:

* ``newton_sdf``   -- Newton mesh-vs-SDF contacts (512^3 sparse SDF, nut-bolt SDF example)
* ``newton_hydro`` -- Newton hydroelastic contacts (128^3 SDF, ``kh`` 1e11, nut-bolt hydro example;
  ``--hydro-res`` changes the SDF resolution)
* ``ours``         -- our equal-distance contacts on a dense grid of ``--cell`` (Newton's
  contact-selection rule), appended to Newton's buffer

Reported per variant (20 worlds by default): ms/frame (CUDA graph), one
collision pass (graph), MuJoCo solver iterations, contacts per nut-plate pair,
deepest and mean penetration against the exact meshes, and the outcome:

* ``rests``: the nut ends above the plate
* ``through``: the nut ends below the plate's mid-plane (it passed through the sheet)

    python bench/newton_thin.py --thickness 1.0 --variants newton_sdf newton_hydro ours
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import tempfile
import time

import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bench import newton_equidistance as ne  # noqa: E402

PLATE_Z = 0.02  # plate centre height [m]; the ground is at -0.01


def plate_obj(size, thickness):
    """Write a box mesh (size x size x thickness, metres) to a temp OBJ and return its path."""
    import trimesh  # noqa: PLC0415

    m = trimesh.creation.box(extents=(size, size, thickness))
    path = os.path.join(tempfile.gettempdir(), f"thin_plate_{size * 1e3:.0f}x{thickness * 1e6:.0f}um.obj")
    m.export(path)
    return path


def thin_pairs(model):
    """(nut shape, plate shape) per world: each world adds its plate right before its nut."""
    labels = list(model.body_label)
    shape_body = model.shape_body.numpy()
    pairs = []
    for s, b in enumerate(shape_body):
        if b >= 0 and labels[b].rsplit("/", 1)[-1].startswith("nut_") and (s == 0 or shape_body[s - 1] != b):
            assert shape_body[s - 1] < 0, "plate must be the static shape just before the nut"
            pairs.append((s, s - 1))
    return np.array(pairs, dtype=np.int32)


def _load_mesh(mod, path):
    # The two examples' loaders take different keyword arguments.
    try:
        return mod.load_mesh_with_sdf(path, shape_cfg=mod.SHAPE_CFG, center_origin=True)
    except TypeError:
        return mod.load_mesh_with_sdf(path, center_origin=True)


def _qaxis(axis, deg):
    h = np.radians(deg) / 2
    return np.array([*(np.sin(h) * np.asarray(axis)), np.cos(h)])


def _qmul(q1, q2):
    """Hamilton product of (x, y, z, w) quaternions, as a wp.quat."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return wp.quat(w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                   w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2)


def make_scene_class(base, mod, a):
    """Replace the example's nut-bolt grid with one thin plate and one dropped nut per world."""

    class Thin(base):
        def _build_nut_bolt_scene(self):
            import newton  # noqa: PLC0415
            import newton.examples  # noqa: PLC0415

            asset_path = newton.examples.download_external_git_folder(mod.ISAACGYM_ENVS_REPO_URL,
                                                                      mod.ISAACGYM_NUT_BOLT_FOLDER)
            nut_file = str(asset_path / f"factory_nut_{mod.ASSEMBLY_STR}_subdiv_3x.obj")
            nut_mesh, nut_center = _load_mesh(mod, nut_file)
            plate_mesh, _ = _load_mesh(mod, plate_obj(a.size * 1e-3, a.thickness * 1e-3))

            wb = newton.ModelBuilder()
            wb.default_shape_cfg.gap = 0.001
            wb.add_shape_mesh(-1, xform=wp.transform(wp.vec3(0.0, 0.0, PLATE_Z), wp.quat_identity()),
                              mesh=plate_mesh, cfg=mod.SHAPE_CFG, label="plate")
            # Corner first: tilt about x, then about y.
            q = _qmul(_qaxis((0.0, 1.0, 0.0), a.tilt), _qaxis((1.0, 0.0, 0.0), a.tilt))
            p = wp.vec3(0.0, 0.0, PLATE_Z + a.drop * 1e-3)
            body = wb.add_body(label="nut_0_0", xform=wp.transform(p + wp.quat_rotate(q, nut_center), q))
            wb.add_shape_mesh(body, mesh=nut_mesh, cfg=mod.SHAPE_CFG)
            return wb

    return Thin


def build(variant, a, grid_cache):
    if variant == "newton_hydro":
        mod = importlib.import_module(ne.HYDRO_MOD)
    else:
        mod = importlib.import_module(ne.SDF_MOD)
    cls = make_scene_class(mod.Example, mod, a)
    if variant == "ours":
        # make_ours_class pairs nut and "bolt" through nut_bolt_shape_pairs: point it at the plate.
        ne.nut_bolt_shape_pairs = thin_pairs
        cls = ne.make_ours_class(cls, method="hierarchical", cell=a.cell * 1e-3, eps=a.eps * 1e-3, slots=a.slots,
                                 grid_cache=grid_cache, select="newton", fine_scale=a.fine_scale)
    if a.substeps or a.collide_every:
        cls = ne.make_uniform_class(cls, a.substeps, a.collide_every)
    viewer, args = ne._init(mod, a.world_count, a.device)
    undo = ne.scale_density(mod, a.density_scale)
    old_res = getattr(mod, "SDF_MAX_RESOLUTION", None)
    if variant == "newton_hydro" and a.hydro_res:
        mod.SDF_MAX_RESOLUTION = a.hydro_res
    try:
        ex = cls(viewer, args)
    finally:
        undo()
        if old_res is not None:
            mod.SDF_MAX_RESOLUTION = old_res
    return ex


def run_variant(variant, a, grid_cache):
    from sdfcd.newton_adapter import MeshPairReference, contact_min_separation  # noqa: PLC0415

    t0 = time.perf_counter()
    ex = build(variant, a, grid_cache)
    build_s = time.perf_counter() - t0
    model = ex.model
    pairs = thin_pairs(model)
    ref = MeshPairReference(model, pairs)
    nut_bodies = model.shape_body.numpy()[pairs[:, 0]]

    def collide_now():
        if hasattr(ex, "eq"):
            ex.collide(ex.state_0)
        else:
            ex.collision_pipeline.collide(ex.state_0, ex.contacts)

    step_s, depths, counts, niters, zmin = 0.0, [], [], [], np.inf
    for f in range(a.frames):
        t0 = time.perf_counter()
        ex.step()
        wp.synchronize()
        if f >= a.warmup:
            step_s += time.perf_counter() - t0
        it = ne._solver_niter(ex)
        if it is not None:
            niters.append(float(it.mean()))
        if a.check_every and f % a.check_every == 0:
            collide_now()
            exact = ref.min_distance(ex.state_0)
            _, cnt = contact_min_separation(model, ex.state_0, ex.contacts, pairs)
            counts.append(cnt.mean())
            depths.append(np.maximum(0.0, -exact))
            zmin = min(zmin, float(ex.state_0.body_q.numpy()[nut_bodies, 2].min()))
    z_end = ex.state_0.body_q.numpy()[nut_bodies, 2]

    reps = max(10, a.frames // 4)
    ms_graph = float("nan")
    if wp.get_device(model.device).is_cuda:
        with wp.ScopedCapture() as cap:
            collide_now()
        wp.capture_launch(cap.graph)
        wp.synchronize()
        t0 = time.perf_counter()
        for _ in range(reps):
            wp.capture_launch(cap.graph)
        wp.synchronize()
        ms_graph = (time.perf_counter() - t0) * 1e3 / reps

    d = np.array(depths) if depths else np.zeros((1, len(pairs)))
    through = z_end < PLATE_Z
    row = {
        "variant": variant if not (variant == "newton_hydro" and a.hydro_res) else f"newton_hydro_res{a.hydro_res}",
        "worlds": int(len(pairs)),
        "thickness_mm": a.thickness,
        "density_scale": a.density_scale,
        "substeps": int(ex.sim_substeps),
        "collides_per_frame": int(-(-ex.sim_substeps // getattr(ex, "collide_every", ex.sim_substeps)))
        if a.substeps or a.collide_every else None,
        "build_s": build_s,
        "ms_frame": step_s * 1e3 / max(1, a.frames - a.warmup),
        "ms_collide_graph": ms_graph,
        "solver_iters_mean": float(np.mean(niters)) if niters else float("nan"),
        "contacts_per_pair": float(np.mean(counts)) if counts else float("nan"),
        "ref_depth_mm_max": 1e3 * float(d.max()),
        "ref_depth_mm_mean": 1e3 * float(d.mean()),
        "nut_z_end_mm": [round(1e3 * float(z), 2) for z in z_end],
        "plate_z_mm": 1e3 * PLATE_Z,
        "worlds_through": int(through.sum()),
        "success": bool(not through.any()),
        "why": f"nut passed through the plate in {int(through.sum())}/{len(pairs)} worlds" if through.any() else "",
    }
    if hasattr(ex, "eq"):
        res = ex.eq.detector.results()
        row["overflow"] = bool(res["overflow"] or res["block_overflow"] or res["track_overflow"])
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=["newton_sdf", "newton_hydro", "ours"])
    ap.add_argument("--thickness", type=float, default=1.0, help="plate thickness [mm]")
    ap.add_argument("--size", type=float, default=60.0, help="plate side [mm]")
    ap.add_argument("--drop", type=float, default=30.0, help="nut centre height above the plate [mm]")
    ap.add_argument("--tilt", type=float, default=35.0, help="tilt about x then y [deg] (corner first)")
    ap.add_argument("--world-count", type=int, default=20)
    ap.add_argument("--device", default=None)
    ap.add_argument("--frames", type=int, default=240)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--check-every", type=int, default=5)
    ap.add_argument("--cell", type=float, default=0.25, help="our grid cell [mm]")
    ap.add_argument("--eps", type=float, default=1.0, help="our near-contact range [mm]")
    ap.add_argument("--slots", type=int, default=128)
    ap.add_argument("--fine-scale", type=int, default=1, choices=(1, 2))
    ap.add_argument("--hydro-res", type=int, default=None, help="hydroelastic SDF max resolution (example: 128)")
    ap.add_argument("--density-scale", type=float, default=1.0, help="make the parts this many times denser")
    ap.add_argument("--substeps", type=int, default=None)
    ap.add_argument("--collide-every", type=int, default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    wp.config.quiet = True

    rows, cache = [], {}
    for v in a.variants:
        try:
            r = run_variant(v, a, cache)
        except (Exception, SystemExit) as e:  # keep going; report the failure in the table
            import traceback  # noqa: PLC0415

            traceback.print_exc()
            r = {"variant": v, "error": f"{type(e).__name__}: {e}"}
        rows.append(r)
        print(json.dumps(r), flush=True)

    print()
    print("| variant | plate mm | ms/frame | ms/collide | solver iters | contacts/pair | sink max / mean mm | outcome |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        if "error" in r:
            print(f"| {r['variant']} | error: {r['error'][:80]} |||||||")
            continue
        out = "rests" if r["success"] else f"through {r['worlds_through']}/{r['worlds']}"
        print(f"| {r['variant']} | {r['thickness_mm']} | {r['ms_frame']:.2f} | {r['ms_collide_graph']:.3f} "
              f"| {r['solver_iters_mean']:.1f} | {r['contacts_per_pair']:.0f} "
              f"| {r['ref_depth_mm_max']:.3f} / {r['ref_depth_mm_mean']:.3f} | {out} |")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(rows, fh, indent=1)


if __name__ == "__main__":
    main()
