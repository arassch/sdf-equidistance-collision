"""3D videos of the Newton scenes, rendered with Newton's own OpenGL viewer, headless.

Runs each variant of a scene (same setup as the benches) with ``ViewerGL(headless=True)``
and the example's own camera, grabs every ``--every``-th frame, and writes one
video with the variants side by side (MP4 if ffmpeg is available, else GIF).

    python bench/scene_3d.py rj45 --variants newton ours
    python bench/scene_3d.py nutbolt --variants newton hydro ours
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile

# Offscreen OpenGL through EGL (no X display on Kaggle); must be set before pyglet loads.
os.environ.setdefault("PYGLET_HEADLESS", "true")

import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def headless_gl(width, height):
    """Patch newton.examples.init so the benches' ``--viewer null`` becomes a headless GL viewer."""
    import newton.examples  # noqa: PLC0415
    import newton.viewer  # noqa: PLC0415

    orig = newton.examples.init
    orig_gl = newton.viewer.ViewerGL

    class SizedGL(orig_gl):
        def __init__(self, *a, **k):
            k.setdefault("width", width)
            k.setdefault("height", height)
            super().__init__(*a, **k)

    def init(parser=None, *a, **k):
        sys.argv = [("gl" if x == "null" else x) for x in sys.argv] + ["--headless"]
        newton.viewer.ViewerGL = SizedGL
        try:
            return orig(parser, *a, **k) if parser is not None else orig(*a, **k)
        finally:
            newton.viewer.ViewerGL = orig_gl

    newton.examples.init = init
    return orig


def record(scene, variant, a):
    from bench.scene_video import default_frames, scene_setup  # noqa: PLC0415

    ex, step, *_ = scene_setup(scene, variant, a)
    frames = []
    n = a.frames or default_frames(scene)
    for f in range(n):
        step(f)
        if f % a.every == 0:
            ex.render()
            img = ex.viewer.get_frame().numpy()
            frames.append(img.copy())
    try:
        ex.viewer.close()
    except Exception:  # noqa: BLE001
        pass
    return frames


def record_to_mp4(scene, variant, a, out):
    """Stream every ``--every``-th rendered frame of one variant straight into ffmpeg (no labels)."""
    from bench.scene_video import default_frames, scene_setup  # noqa: PLC0415

    ex, step, *_ = scene_setup(scene, variant, a)
    n = a.frames or default_frames(scene)
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", f"{a.width}x{a.height}", "-r", f"{60 / a.every:g}", "-i", "-", "-c:v", "libx264",
                            "-pix_fmt", "yuv420p", "-crf", str(a.crf), "-preset", "medium", out],
                           stdin=subprocess.PIPE)
    count = 0
    for f in range(n):
        step(f)
        if f % a.every == 0:
            ex.render()
            img = ex.viewer.get_frame().numpy()
            enc.stdin.write(np.ascontiguousarray(img[:, :, :3], dtype=np.uint8).tobytes())
            count += 1
    enc.stdin.close()
    enc.wait()
    try:
        ex.viewer.close()
    except Exception:  # noqa: BLE001
        pass
    print("wrote", out, count, "frames", flush=True)


def label(img, text):
    from PIL import Image, ImageDraw  # noqa: PLC0415

    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 8 + 8 * len(text), 22], fill=(0, 0, 0))
    d.text((6, 5), text, fill=(255, 255, 255))
    return np.asarray(im)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", choices=["nutbolt", "bricks", "panda", "panda_cube", "rj45", "thin"])
    ap.add_argument("--variants", nargs="+", default=["newton", "ours"])
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--every", type=int, default=2)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=400)
    ap.add_argument("--cell", type=float, default=0.2)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--separate", metavar="DIR", default=None,
                    help="write one unlabeled MP4 per variant, DIR/<scene>_<variant>.mp4 (for bench/compare_video.py)")
    ap.add_argument("--crf", type=int, default=18)
    a = ap.parse_args(argv)
    wp.init()
    headless_gl(a.width, a.height)
    if a.separate:
        os.makedirs(a.separate, exist_ok=True)
        for v in a.variants:
            record_to_mp4(a.scene, v, a, os.path.join(a.separate, f"{a.scene}_{v}.mp4"))
        return
    cols = []
    for v in a.variants:
        fr = record(a.scene, v, a)
        cols.append([label(x, v) for x in fr])
        print("recorded", v, len(fr), "frames", flush=True)
    n = min(len(c) for c in cols)
    frames = [np.concatenate([c[i] for c in cols], axis=1) for i in range(n)]
    out = a.out or f"{a.scene}_3d.mp4"
    fps = 60 / a.every
    if out.endswith(".mp4") and shutil.which("ffmpeg"):
        with tempfile.TemporaryDirectory() as td:
            from PIL import Image  # noqa: PLC0415

            for i, fr in enumerate(frames):
                Image.fromarray(fr).save(os.path.join(td, f"{i:05d}.png"))
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i",
                            os.path.join(td, "%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", out], check=True)
    else:
        from PIL import Image  # noqa: PLC0415

        out = os.path.splitext(out)[0] + ".gif"
        ims = [Image.fromarray(x) for x in frames]
        ims[0].save(out, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0)
    print("wrote", out)


if __name__ == "__main__":
    main()
