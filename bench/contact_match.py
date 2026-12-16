"""Do our contacts match Newton's SDF contacts, in number and position?

Runs Newton's nut-and-bolt example with its own mesh-SDF collision driving the
simulation. Every ``--check-every`` frames, on that same state, it also runs our
detector into a separate contact buffer and compares, per nut-bolt pair:

* count: Newton's contacts vs ours
* position: for each Newton contact, the distance to our nearest contact, and the
  other way round (contact position = midpoint of the two witness points, the
  convention both use)
* separation: Newton's vs ours at matched contacts
* normal: angle between matched contacts' normals

Only contacts closer than ``--near`` mm count for the position statistics, since
far speculative contacts sit between the bodies by design.

    python bench/contact_match.py --select newton 0 --frames 300
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import warp as wp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bench.newton_equidistance import SDF_MOD, _init, nut_bolt_shape_pairs  # noqa: E402


def _quat_rot(q, v):
    u, w = q[..., :3], q[..., 3:4]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def contact_table(model, state, contacts, pair_index):
    """World midpoints, normals (pair order), separations and pair ids of the paired contacts."""
    n = min(int(contacts.rigid_contact_count.numpy()[0]), contacts.rigid_contact_max)
    s0 = contacts.rigid_contact_shape0.numpy()[:n]
    s1 = contacts.rigid_contact_shape1.numpy()[:n]
    p0 = contacts.rigid_contact_point0.numpy()[:n]
    p1 = contacts.rigid_contact_point1.numpy()[:n]
    nr = contacts.rigid_contact_normal.numpy()[:n]
    m0 = contacts.rigid_contact_margin0.numpy()[:n]
    m1 = contacts.rigid_contact_margin1.numpy()[:n]
    bq = state.body_q.numpy()
    sb = model.shape_body.numpy()
    rows = []
    for i in range(n):
        key = (int(s0[i]), int(s1[i]))
        flip = False
        if key not in pair_index:
            key = (key[1], key[0])
            flip = True
            if key not in pair_index:
                continue
        b0, b1 = sb[s0[i]], sb[s1[i]]
        w0 = p0[i] if b0 < 0 else _quat_rot(bq[b0][3:], p0[i]) + bq[b0][:3]
        w1 = p1[i] if b1 < 0 else _quat_rot(bq[b1][3:], p1[i]) + bq[b1][:3]
        sep = float(np.dot(nr[i], w1 - w0) - m0[i] - m1[i])
        nrm = -nr[i] if flip else nr[i]
        rows.append((pair_index[key], 0.5 * (w0 + w1), nrm, sep))
    if not rows:
        return np.zeros(0, int), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
    pid, pos, nrm, sep = zip(*rows)
    return np.array(pid), np.array(pos), np.array(nrm), np.array(sep)


def compare(a, b, n_pairs, near):
    """Per-frame stats of table a (Newton) vs table b (ours)."""
    pa, xa, na, sa = a
    pb, xb, nb, sb = b
    out = {"count_newton": np.bincount(pa, minlength=n_pairs).mean(),
           "count_ours": np.bincount(pb, minlength=n_pairs).mean()}
    d_ab, d_ba, dsep, ang = [], [], [], []
    for p in range(n_pairs):
        ia = np.where((pa == p) & (sa < near))[0]
        ib = np.where((pb == p) & (sb < near))[0]
        if len(ia) == 0 or len(ib) == 0:
            continue
        D = np.linalg.norm(xa[ia][:, None, :] - xb[ib][None, :, :], axis=2)
        j = D.argmin(axis=1)
        d_ab += list(D.min(axis=1))
        d_ba += list(D.min(axis=0))
        dsep += list(sb[ib][j] - sa[ia])
        cos = np.clip(np.sum(na[ia] * nb[ib][j], axis=1), -1.0, 1.0)
        ang += list(np.degrees(np.arccos(cos)))
    out.update(newton_to_ours=d_ab, ours_to_newton=d_ba, dsep=dsep, angle=ang)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world-count", type=int, default=1)
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--check-every", type=int, default=10)
    ap.add_argument("--cell", type=float, default=0.25, help="our grid cell [mm]")
    ap.add_argument("--eps", type=float, default=1.0e-3)
    ap.add_argument("--slots", type=int, default=128)
    ap.add_argument("--select", nargs="+", default=["newton", "0"],
                    help="selections to compare: newton, 0 (early bins only), N (our patch rule)")
    ap.add_argument("--reduce", default="early", choices=["early", "none"],
                    help="none: no binning before selection")
    ap.add_argument("--near", type=float, default=0.5, help="position stats only for contacts closer than this [mm]")
    ap.add_argument("--device", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    import importlib  # noqa: PLC0415

    import newton  # noqa: PLC0415

    from sdfcd.newton_adapter import EqualDistanceContacts  # noqa: PLC0415

    wp.init()
    mod = importlib.import_module(SDF_MOD)
    viewer, a = _init(mod, args.world_count, args.device)
    ex = mod.Example(viewer, a)
    model = ex.model
    pairs = nut_bolt_shape_pairs(model)
    pair_index = {(int(x), int(y)): k for k, (x, y) in enumerate(pairs)}
    sels = [s if s == "newton" else int(s) for s in args.select]
    grid_cache = {}
    eqs = {s: EqualDistanceContacts(model, pairs, cell=args.cell * 1e-3, eps=args.eps, slots=args.slots,
                                    grid_cache=grid_cache, select=s,
                                    reduce=False if args.reduce == "none" else "early") for s in sels}
    bufs = {s: newton.Contacts(max(4096, eqs[s].out_cap + 16), 0, device=model.device) for s in sels}
    near = args.near * 1e-3
    acc = {s: [] for s in sels}
    for f in range(args.frames):
        ex.step()
        if f % args.check_every:
            continue
        ex.collision_pipeline.collide(ex.state_0, ex.contacts)
        wp.synchronize()
        t_new = contact_table(model, ex.state_0, ex.contacts, pair_index)
        for s in sels:
            bufs[s].rigid_contact_count.zero_()
            eqs[s].collide(ex.state_0, bufs[s])
            wp.synchronize()
            acc[s].append(compare(t_new, contact_table(model, ex.state_0, bufs[s], pair_index), len(pairs), near))

    rows = []
    for s in sels:
        fr = acc[s]
        cat = {k: np.concatenate([np.asarray(x[k], float) for x in fr]) if fr else np.zeros(0)
               for k in ("newton_to_ours", "ours_to_newton", "dsep", "angle")}

        def q(v, p):
            return float(np.percentile(v, p)) * 1e3 if len(v) else float("nan")

        rows.append({
            "select": str(s),
            "contacts_newton": float(np.mean([x["count_newton"] for x in fr])),
            "contacts_ours": float(np.mean([x["count_ours"] for x in fr])),
            "newton_to_ours_mm_median": q(cat["newton_to_ours"], 50),
            "newton_to_ours_mm_p90": q(cat["newton_to_ours"], 90),
            "ours_to_newton_mm_median": q(cat["ours_to_newton"], 50),
            "ours_to_newton_mm_p90": q(cat["ours_to_newton"], 90),
            "sep_diff_mm_median": q(cat["dsep"], 50),
            "normal_deg_median": float(np.median(cat["angle"])) if len(cat["angle"]) else float("nan"),
            "frames": len(fr),
        })
        print(json.dumps(rows[-1]), flush=True)
    cols = list(rows[0].keys())
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"args": vars(args), "rows": rows}, fh, indent=1)


if __name__ == "__main__":
    main()
