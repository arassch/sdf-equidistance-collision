"""Plot finger-object spring force (stiffness x overlap) and pen tilt from newton_panda --grip runs.

    python bench/plot_grip.py results/grip_*.json -o docs/panda_grip_force.png
"""
import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("-o", "--out", default="docs/panda_grip_force.png")
    a = ap.parse_args()
    fig, (ax0, ax1, ax2) = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    for f in a.files:
        for r in json.load(open(f)):
            g = np.array(r.get("grip_trace") or [[np.nan] * 6])
            lab = f"{f.split('/')[-1].replace('.json', '')}: {r['variant']} ({'pass' if r['success'] else 'fail'})"
            ax0.plot(g[:, 0], g[:, 1] + g[:, 2], label=lab)
            ax1.plot(g[:, 0], g[:, 3] + g[:, 4], label=lab)
            t = np.array(r["tilt_trace"])
            ax2.plot(t[:, 0], t[:, 1], label=lab)
            print(f"{lab}: grip force median during carry "
                  f"{np.nanmedian((g[:, 1] + g[:, 2])[(g[:, 0] > 2.0) & (g[:, 0] < 4.0)]):.1f} N, "
                  f"overlapping contacts {np.nanmedian((g[:, 3] + g[:, 4])[(g[:, 0] > 2.0) & (g[:, 0] < 4.0)]):.0f}, "
                  f"max tilt {np.nanmax(t[(t[:, 0] > 2.0) & (t[:, 0] < 4.0), 1]):.1f} deg")
            act = r.get("act_trace")
            if act:
                A = np.array(act)
                m = (A[:, 0] > 2.0) & (A[:, 0] < 4.0)
                # Last two actuators are the fingers on Newton's Panda.
                print(f"   actuator force median during carry (all, world 0): "
                      f"{np.round(np.median(A[m, 1:], axis=0), 1).tolist()}")
    ax0.set_ylabel("sum k x overlap [N]\n(both fingers)")
    ax1.set_ylabel("overlapping contacts")
    ax2.set_ylabel("pen tilt [deg]")
    ax2.set_xlabel("time [s]")
    for ax in (ax0, ax1, ax2):
        ax.axvspan(2.0, 4.0, color="0.92")
        ax.grid(alpha=0.3)
    ax0.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
