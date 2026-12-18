"""Plot and tabulate task success against frame time (results/frontier_<scene>.json).

One panel per scene: each method on its own row, one marker per solver setting
at its whole-frame time. Filled = the task succeeded, hollow with a cross =
failed. A ring marks each method's fastest passing setting (its frontier
point). Prints one Markdown table per scene for the README.

    python bench/plot_frontier.py --out docs/frontier.png
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCENE_ORDER = ["nutbolt", "bricks", "pen", "cube", "rj45"]
TITLES = {"nutbolt": "Nut and bolt (20 worlds)", "bricks": "Brick stacking", "pen": "Panda pen into cup",
          "cube": "Panda cube into cup", "rj45": "RJ45 plug"}
# Validated categorical slots 1-3 (blue, orange, aqua); SDF with proxies shares SDF's hue.
COLORS = {"Newton SDF": "#257de0", "Newton SDF + proxies": "#257de0", "Newton hydro": "#f47230", "ours": "#00b894"}
MARKERS = {"Newton SDF + proxies": "s"}


def tag(r):
    return f"S{r['substeps']}/K{r['collide_every']}"


def load(results):
    data = {}
    for p in sorted(glob.glob(os.path.join(results, "frontier_*.json"))):
        scene = os.path.basename(p)[len("frontier_"):-5]
        if scene in SCENE_ORDER:
            with open(p) as fh:
                data[scene] = json.load(fh)
    return data


def methods_of(rows):
    seen = []
    for r in rows:
        if r["method"] not in seen:
            seen.append(r["method"])
    return seen


def best(rows, method):
    ok = [r for r in rows if r["method"] == method and r["success"] and r["ms_frame"]]
    return min(ok, key=lambda r: r["ms_frame"]) if ok else None


def fmt(x, d=2):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{d}f}"


def tables(data):
    out = []
    for scene in [s for s in SCENE_ORDER if s in data]:
        rows = data[scene]
        ms = methods_of(rows)
        settings = sorted({(r["substeps"], r["collide_every"]) for r in rows}, key=lambda t: (-t[0], t[1]))
        out.append(f"**{TITLES[scene]}** (frame ms / collide ms / sink max mm; FAIL = task failed)\n")
        out.append("| setting | " + " | ".join(ms) + " |")
        out.append("|---|" + "---|" * len(ms))
        for s, k in settings:
            cells = []
            for m in ms:
                r = next((r for r in rows if r["method"] == m and (r["substeps"], r["collide_every"]) == (s, k)), None)
                if r is None:
                    cells.append("")
                    continue
                txt = f"{fmt(r['ms_frame'], 1)} / {fmt(r['ms_collide'])} / {fmt(r['sink_max_mm'])}"
                cells.append(txt if r["success"] else f"FAIL ({txt})")
            out.append(f"| {s} substeps, collide every {k} | " + " | ".join(cells) + " |")
        cells = []
        for m in ms:
            b = best(rows, m)
            cells.append(f"**{fmt(b['ms_frame'], 1)}** at {tag(b)}" if b else "never passes")
        out.append("| **fastest that passes** | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def plot(data, path):
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    scenes = [s for s in SCENE_ORDER if s in data]
    fig, axes = plt.subplots(len(scenes), 1, figsize=(9, 1.0 + 1.25 * sum(len(methods_of(data[s])) for s in scenes) / 1.6),
                             gridspec_kw={"height_ratios": [len(methods_of(data[s])) for s in scenes]})
    axes = [axes] if len(scenes) == 1 else axes
    for ax, scene in zip(axes, scenes):
        rows = data[scene]
        ms = methods_of(rows)
        for yi, m in enumerate(ms):
            y = len(ms) - 1 - yi
            c = COLORS.get(m, "#666666")
            mk = MARKERS.get(m, "o")
            rs = [r for r in rows if r["method"] == m and r["ms_frame"]]
            ax.axhline(y, color="#e6e6e6", lw=0.8, zorder=0)
            for r in rs:
                if r["success"]:
                    ax.scatter(r["ms_frame"], y, s=60, marker=mk, color=c, edgecolor="white", linewidth=1.5, zorder=3)
                else:
                    ax.scatter(r["ms_frame"], y, s=60, marker=mk, facecolor="white", edgecolor=c, linewidth=1.5, zorder=2)
                    ax.scatter(r["ms_frame"], y, s=30, marker="x", color=c, linewidth=1.2, zorder=2)
            b = best(rows, m)
            if b:
                ax.scatter(b["ms_frame"], y, s=230, facecolor="none", edgecolor="#191919", linewidth=1.2, zorder=4)
                ax.annotate(f"{b['ms_frame']:.1f} ms ({tag(b)})", (b["ms_frame"], y), xytext=(0, 9),
                            textcoords="offset points", ha="center", fontsize=7.5, color="#191919")
        ax.set_yticks(range(len(ms)))
        ax.set_yticklabels(list(reversed(ms)), fontsize=8.5, color="#191919")
        ax.set_ylim(-0.6, len(ms) - 0.2)
        ax.set_title(TITLES[scene], loc="left", fontsize=9.5, color="#191919", pad=4)
        ax.tick_params(axis="x", labelsize=8, colors="#666666")
        ax.tick_params(axis="y", length=0)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#b3b3b3")
        lo = min(r["ms_frame"] for r in rows if r["ms_frame"])
        hi = max(r["ms_frame"] for r in rows if r["ms_frame"])
        pad = 0.08 * (hi - lo + 1e-6)
        ax.set_xlim(lo - pad, hi + pad)
    axes[-1].set_xlabel("whole frame time, ms (Kaggle T4; left is faster)", fontsize=8.5, color="#666666")
    from matplotlib.lines import Line2D  # noqa: PLC0415

    handles = [Line2D([], [], marker="o", ls="", color="#666666", markeredgecolor="white", label="task succeeded"),
               Line2D([], [], marker="X", ls="", markerfacecolor="white", markeredgecolor="#666666", label="task failed"),
               Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor="#191919", markersize=11,
                      label="fastest setting that succeeds")]
    fig.legend(handles=handles, loc="upper right", fontsize=8, frameon=False, ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=150)
    print(f"wrote {path}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "frontier.png"))
    args = ap.parse_args(argv)
    data = load(args.results)
    print(tables(data))
    if data:
        plot(data, args.out)


if __name__ == "__main__":
    main()
