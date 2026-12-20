"""Side-by-side comparison videos: 3D renders on top, bar charts of the benchmark below.

Takes the 3D clips that ``bench/scene_3d.py`` writes (one MP4 with the variants
side by side, or one MP4 per variant) and the benchmark JSON in ``results/``, and
composes one 1920-wide video in the style of ``docs/videos/nutbolt_compare.mp4``:

* a black header with the method names (ours in orange),
* the renders, with the simulated time in the corner,
* a dark panel with the scene title and three bar charts, each "lower is better":
  whole frame time, collision query time and deepest penetration, plus the
  outcome of the example's own check under each method's name, and a footnote
  that defines the terms.

Needs only numpy, Pillow and ffmpeg (no GPU), so the clips can be recorded on
Kaggle and the composition done anywhere.

    python bench/compare_video.py nutbolt --clip docs/videos/nutbolt_3d.mp4
    python bench/compare_video.py rj45 --clips newton.mp4 hydro.mp4 ours.mp4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

W = 1920
HEADER = 60
PANEL = 600
BG = (17, 20, 25)
GREY_BAR = (139, 147, 160)
ORANGE = (240, 165, 95)
TEXT = (235, 237, 240)
SUB = (160, 166, 176)

FRAME_DEF = "Whole frame: one full simulation step (collision, solver, and the example's own IK if any), CUDA graph."
COLLIDE_DEF = "Collision query: one contact-generation pass for the whole scene."
DEPTH_DEF = "Penetration: deepest overlap between the parts, measured against the exact meshes."
HYDRO_NOTE = "Hydroelastic contact is soft on purpose (pressure grows with overlap), so some overlap is part of that model."


def _r(name):
    return os.path.join(ROOT, "results", name)


def _ok(word_ok, word_bad):
    def f(d):
        good = d.get("success", d.get("stable"))
        if good is None:
            return ""
        return word_ok if good else f"{word_bad}: {d.get('why') or 'check failed'}"
    return f


def _nut_on_thread(d):
    """Nut-bolt check: a nut that drops more than 30 mm has slid down off the thread."""
    drops = d.get("nut_drop_mm_per_world")
    if not drops:
        return ""
    bad = sum(x > 30.0 for x in drops)
    return "nut stays on the thread" if bad == 0 else f"failed: nut falls off the thread ({bad}/{len(drops)} worlds)"


# Per scene: title, the clip columns in order, and for each column its label,
# the results file and the variant name inside it.
SCENES = {
    "nutbolt": dict(
        title="Nut and bolt, 20 parallel worlds, same solver settings (NVIDIA T4)",
        cols=[("Newton mesh-SDF", "nutbolt_20w_same_s5c1.json", "newton_sdf"),
              ("Newton hydroelastic", "nutbolt_20w_same_s5c1_hydro.json", "newton_hydro"),
              ("Ours", "nutbolt_20w_same_s5c1.json", "ours_hierarchical_0.25")],
        outcome=lambda d: ""),
    "nutbolt_rate": dict(
        title="Nut and bolt, 20 worlds, 5 substeps, contacts computed once per frame (NVIDIA T4)",
        cols=[("Newton mesh-SDF", "rate_newton_sdf_s5c5_w20.json", "newton_sdf"),
              ("Newton hydroelastic", "rate_newton_hydro_s5c5_w20.json", "newton_hydro"),
              ("Ours", "rate_sel_ours_hierarchical_0.25_s5c5_w20.json", "ours_hierarchical_0.25"),
              ("Hydroelastic, own settings*", "rate_newton_hydro_s4c2_w20.json", "newton_hydro")],
        outcome=_nut_on_thread,
        note="* Hydroelastic at its example's own settings: 4 substeps, contacts every 2nd substep. "
             "Ours: Newton's contact-selection rule."),
    "bricks": dict(
        title="Franka stacks three bricks, 1 world (NVIDIA T4)",
        cols=[("Newton mesh-SDF + hidden proxies", "iters_bricks.json", "newton"),
              ("Newton mesh-SDF only", "iters_bricks.json", "newton_mesh"),
              ("Ours", "iters_bricks.json", "ours")],
        outcome=_ok("stack built", "failed")),
    "panda": dict(
        title="Franka picks up a pen and drops it in a cup, 1 world (NVIDIA T4)",
        cols=[("Newton hydroelastic", "iters_pen.json", "newton_hydro"),
              ("Ours", "iters_pen.json", "ours")],
        outcome=_ok("pen placed in cup", "failed")),
    "panda_cube": dict(
        title="Franka picks up a cube and drops it in a cup, 1 world (NVIDIA T4)",
        cols=[("Newton hydroelastic", "iters_cube.json", "newton_hydro"),
              ("Ours", "iters_cube.json", "ours")],
        outcome=_ok("cube placed in cup", "failed")),
    "rj45": dict(
        title="RJ45 plug pushed into its socket and pulled back, 1 world (NVIDIA T4)",
        cols=[("Newton mesh-SDF", "iters_rj45.json", "newton"),
              ("Newton hydroelastic", "rj45_hydro.json", "newton_hydro"),
              ("Ours", "iters_rj45.json", "ours")],
        outcome=lambda d: ("stays latched" if d.get("stable") else "pops out") if "stable" in d else ""),
}


def font(size, bold=False):
    names = (["Inter-SemiBold.otf", "Inter-Bold.otf", "DejaVuSans-Bold.ttf"] if bold
             else ["Inter-Regular.otf", "DejaVuSans.ttf"])
    dirs = ["/usr/share/fonts/opentype/inter", "/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/truetype"]
    try:
        import matplotlib  # noqa: PLC0415

        dirs.append(os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf"))
    except ImportError:
        pass
    for n in names:
        for d in dirs:
            p = os.path.join(d, n)
            if os.path.exists(p):
                return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


def load_stats(scene, cols):
    out = []
    for label, fname, variant in cols:
        rows = json.load(open(_r(fname)))
        d = next((x for x in rows if x.get("variant") == variant), None)
        if d is None:
            raise KeyError(f"{variant} not in {fname}")
        depth = d.get("depth_mm_max", d.get("ref_depth_mm_max", math.nan))
        out.append(dict(label="Ours (equal-distance SDF)" if label == "Ours" else label, frame=d.get("ms_frame", math.nan), collide=d.get("ms_collide_graph", math.nan),
                        depth=depth, outcome=SCENES[scene]["outcome"](d), ours=label.startswith("Ours")))
    return out


def _fmt(v, unit):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    if unit == "mm":
        return f"{v:.2f} mm"
    return f"{v:.1f} ms" if v >= 1 else f"{v:.2f} ms"


def draw_header(labels, widths):
    im = Image.new("RGB", (W, HEADER), (0, 0, 0))
    d = ImageDraw.Draw(im)
    f = font(32)
    x = 0
    for lab, w in zip(labels, widths):
        col = ORANGE if lab.startswith("Ours") else TEXT
        tw = d.textlength(lab, font=f)
        d.text((x + (w - tw) / 2, 10), lab, font=f, fill=col)
        x += w
    return np.asarray(im)


def draw_panel(title, stats, extra_note=""):
    im = Image.new("RGB", (W, PANEL), BG)
    d = ImageDraw.Draw(im)
    ft, fh, fl, fs, fv = font(30, True), font(24), font(23), font(18), font(24, True)
    tw = d.textlength(title, font=ft)
    d.text(((W - tw) / 2, 18), title, font=ft, fill=TEXT)

    label_w = 400
    charts = [("Whole frame time", "frame", "ms"), ("Collision query time", "collide", "ms"),
              ("Deepest penetration", "depth", "mm")]
    cw = (W - label_w - 40) / 3
    bar_max = cw - 150
    n = len(stats)
    top, bottom = 140, PANEL - 120
    pitch = (bottom - top) / n
    bh = min(64, pitch * 0.62)
    for i, s in enumerate(stats):
        cy = top + pitch * (i + 0.5)
        f_lab = fl
        for size in range(23, 14, -1):
            f_lab = font(size)
            if d.textlength(s["label"], font=f_lab) <= label_w - 30:
                break
        lw = d.textlength(s["label"], font=f_lab)
        oy = cy - (14 if s["outcome"] else 0)
        d.text((label_w - 16 - lw, oy - 14), s["label"], font=f_lab, fill=ORANGE if s["ours"] else TEXT)
        if s["outcome"]:
            ow = d.textlength(s["outcome"], font=fs)
            bad = "fail" in s["outcome"] or "pops" in s["outcome"]
            d.text((label_w - 16 - ow, oy + 16), s["outcome"], font=fs, fill=(230, 110, 100) if bad else SUB)
    for c, (name, key, unit) in enumerate(charts):
        x0 = label_w + c * cw
        head = f"{name} (lower is better)"
        hw = d.textlength(head, font=fh)
        d.text((x0 + (cw - 20 - hw) / 2, 82), head, font=fh, fill=SUB)
        vals = [s[key] for s in stats]
        good = [v for v in vals if v is not None and not math.isnan(v)]
        vmax = max(good) if good else 1.0
        for i, s in enumerate(stats):
            v = s[key]
            cy = top + pitch * (i + 0.5)
            ln = 0 if (v is None or math.isnan(v)) else max(3, bar_max * v / vmax)
            d.rectangle([x0, cy - bh / 2, x0 + ln, cy + bh / 2], fill=ORANGE if s["ours"] else GREY_BAR)
            d.text((x0 + ln + 10, cy - 15), _fmt(v, unit), font=fv, fill=TEXT)
    notes = [FRAME_DEF, COLLIDE_DEF + " " + DEPTH_DEF]
    if extra_note:
        notes.append(extra_note)
    y = PANEL - 30 * len(notes) - 12
    for t in notes:
        w = d.textlength(t, font=fs)
        d.text(((W - w) / 2, y), t, font=fs, fill=SUB)
        y += 30
    return np.asarray(im)


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate", "-of", "csv=p=0", path],
                         capture_output=True, text=True, check=True).stdout.strip().split(",")
    num, den = out[2].split("/")
    return int(out[0]), int(out[1]), float(num) / float(den)


def read_frames(path, crop, size):
    """Yield frames of ``path`` cropped to (x, y, w, h) and scaled to (w, h), as uint8 arrays."""
    x, y, cw, ch = crop
    w, h = size
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", path, "-vf", f"crop={cw}:{ch}:{x}:{y},scale={w}:{h}",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    n = w * h * 3
    while True:
        buf = p.stdout.read(n)
        if len(buf) < n:
            break
        yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    p.wait()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", choices=sorted(SCENES))
    ap.add_argument("--clip", help="one MP4 with the variants side by side (from bench/scene_3d.py)")
    ap.add_argument("--columns", type=int, default=0, help="columns in --clip (default: as many as --use)")
    ap.add_argument("--use", type=int, nargs="+", help="which columns of the scene table to show, e.g. 0 2")
    ap.add_argument("--clips", nargs="+", help="one MP4 per shown variant, in the same order")
    ap.add_argument("--trim", type=int, default=30, help="pixels cut from top and bottom of each render "
                                                         "(hides scene_3d's small labels)")
    ap.add_argument("--crop", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                    help="zoom: keep this part of each render, as fractions of its width and height "
                         "(overrides --trim; record at high resolution for a sharp zoom)")
    ap.add_argument("--speed", type=float, default=1.0, help="simulated seconds per video second (0.5 = slow motion)")
    ap.add_argument("--hold", type=float, default=1.0, help="seconds to hold the last frame")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    sc = SCENES[a.scene]
    use = a.use if a.use is not None else list(range(len(sc["cols"])))
    cols = [sc["cols"][i] for i in use]
    stats = load_stats(a.scene, cols)
    n = len(cols)
    widths = [W // n] * n
    widths[-1] += W - sum(widths)

    def region(x, cw, ch):
        if a.crop:
            x0, y0, x1, y1 = a.crop
            c = (x + int(x0 * cw), int(y0 * ch), int((x1 - x0) * cw) // 2 * 2, int((y1 - y0) * ch) // 2 * 2)
        else:
            c = (x, a.trim, cw, ch - 2 * a.trim)
        return c, c[2], c[3]

    sources = []
    if a.clips:
        for path in a.clips:
            cw, ch, fps = probe(path)
            sources.append((path, *region(0, cw, ch)))
    else:
        cw, ch, fps = probe(a.clip)
        k = a.columns or n
        sub = cw // k
        for i in range(n):
            sources.append((a.clip, *region(i * sub, sub, ch)))
    sim_fps = fps
    fps = fps * a.speed
    # One render row height for every column, keeping the first clip's aspect.
    rh = int(round(widths[0] * sources[0][3] / sources[0][2] / 2)) * 2
    gens = [read_frames(p, crop, (w, rh)) for (p, crop, _, _), w in zip(sources, widths)]

    header = draw_header([c[0] for c in cols], widths)
    note = sc.get("note") or (HYDRO_NOTE if any("hydro" in c[0].lower() for c in cols) else "")
    panel = draw_panel(sc["title"], stats, note)
    H = HEADER + rh + PANEL
    out = a.out or os.path.join(ROOT, "docs", "videos", f"{a.scene}_compare.mp4")
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
                            "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24",
                            "-preset", "medium", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    canvas = np.empty((H, W, 3), np.uint8)
    canvas[:HEADER] = header
    canvas[HEADER + rh:] = panel
    ft = font(22)
    count = 0
    last = None
    for frames in zip(*gens):
        canvas[HEADER:HEADER + rh] = np.concatenate(frames, axis=1)
        x = 0
        for w in widths[:-1]:
            x += w
            canvas[HEADER:HEADER + rh, x - 1:x + 1] = 0
        stamp = Image.fromarray(canvas[HEADER + rh - 40:HEADER + rh, W - 150:W])
        ImageDraw.Draw(stamp).text((10, 6), f"t = {count / sim_fps:4.2f} s", font=ft, fill=(255, 255, 255))
        canvas[HEADER + rh - 40:HEADER + rh, W - 150:W] = np.asarray(stamp)
        enc.stdin.write(canvas.tobytes())
        last = canvas.copy()
        count += 1
    for _ in range(int(a.hold * fps)):
        enc.stdin.write(last.tobytes())
    enc.stdin.close()
    enc.wait()
    print("wrote", out, count, "frames", f"{W}x{H}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
