# sdf-equidistance-collision

GPU-resident collision and near-collision detection between signed distance fields, by tracking the equal-distance surface between bodies. Built with [NVIDIA Warp](https://github.com/NVIDIA/warp).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arassch/sdf-equidistance-collision/blob/main/notebooks/colab_gpu.ipynb)

## Idea

Each rigid body carries an SDF grid in its local frame (negative inside). For a pair A, B the equal-distance surface is where |dA| = |dB|. On that surface:

- both distances positive: the bodies are separated and the gap is dA + dB;
- both negative: they overlap and the penetration depth is -(dA + dB).

So one pass over the surface gives contacts **and** near contacts (gap < eps), with a normal from grad(dB - dA).

## Design rule

No host/device transfers inside the frame loop. In the 2013 prototype, CPU-GPU communication was the bottleneck and made the method slower than other collision detection algorithms. Here, poses, SDF grids and result buffers live on the device; `Detector.run()` only launches work. Results are read back only on request, outside timed loops.

![Tracking the equal-distance surface](docs/tracking.gif)

*A ball sweeps past a spinning box (z = 0 slice). Dashed purple: equal-distance surface. Light grey: cells the tracked method tested this frame. Dark grey: surface cells carried to the next frame. Red: contacts. Orange: near misses. Right: minimum gap against ground truth, and work per frame for each method. Rendered on CPU with `sdfcd.viz.save_gif`.*

## What's here

- `sdfcd/narrowphase.py`: one shared cell test (Lipschitz culling, corner sign-change test, same-sign filter, Newton step onto the surface) used by three search methods, all batched over pairs in single launches:
  - `brute`: every cell of A's grid;
  - `hierarchical`: 4x4x4 blocks culled with the same bounds at block scale, survivors refined to cells (coarse to fine);
  - `tracked`: only the neighbourhood (`track_radius`) of last frame's surface cells, deduplicated on the device; pairs with no tracked surface get a coarse search every frame, tracked pairs are re-searched every `reseed_every` frames. Rule of thumb: `track_radius >= ceil(motion per frame / cell)`, plus one for safety.
- `sdfcd/reduce.py`: `ContactReducer`, contact reduction on the device. Keeps at most `slots` contacts per pair (deepest per spatial bin); the deepest contact of each pair always survives.
- `sdfcd/baselines.py`: other algorithms to compare against:
  - `points`: surface points of each body looked up in the other's SDF, both ways (the usual SDF approach in current engines). GPU-resident, same grids and output format.
  - `fcl_gjk`: [FCL](https://github.com/flexible-collision-library/fcl) on the CPU with exact convex primitives (GJK/EPA). Also produces box-box ground truth, so it is a reference rather than a contender.
  - `fcl_bvh`: FCL on the CPU with triangle meshes and bounding-volume hierarchies, as used for general shapes.
- `sdfcd/scenarios.py`: the `sweep` and `row` scenes with poses for every frame and ground-truth gaps.
- `sdfcd/viz.py`: the animation above (`sweep_animation`, `save_gif`).
- `bench/compare.py`: speed, accuracy (recall of contacts and near misses, false alarms, sign errors, gap error), work and contact counts per method. GPU methods are timed with all poses on the device and no copies in the loop.
- `bench/bench_transfers.py`: frame loop in `resident` (zero copies, CUDA-graph replay) and `roundtrip` (2013-style upload and read-back every frame) modes; `--method` and `--reduce` select the search and contact reduction.
- `tests/`: closed-form ground truth (sphere-sphere, sphere on slab, rotated box stack), method agreement (hierarchical and tracked must match brute force every frame of a sweep), re-seeding after a teleport, baselines and contact reduction.

Fixed relative to the 2013 code: B's SDF is always sampled in B's frame; depth is dA + dB (dB alone is about half of it); one contact criterion for every backend; a symmetric tracking window; periodic re-seeding.

## Results so far

First T4 run (Colab, brute force, before coarse-to-fine and reduction): 8 bodies 0.27 ms/frame resident vs 1.32 ms round trip; 64 bodies at cell 0.02, 5.3 ms vs 7.1 ms with 32k contacts per frame.

CPU (Warp CPU backend, 64 bodies, cell 0.02, `compare.py --scene row`, 6 frames; timings on CPU are only indicative):

| method | ms/frame | recall | false alarms | gap err | cells or points tested/frame | contacts/frame | after reduction |
|---|---|---|---|---|---|---|---|
| brute | 1255 | 100% | 0% | 0.0084 | 12.6 M | 8,268 | 205 |
| hierarchical | 144 | 100% | 0% | 0.0084 | 0.76 M | 8,268 | 205 |
| tracked | 122 | 100% | 0% | 0.0084 | 0.29 M | 8,268 | 205 |
| points | 59 | 100% | 0% | 0.0002 | 1.1 M | 14,130 | 218 |
| fcl_gjk | 0.8 | reference | | | | | |
| fcl_bvh | 8.3 | 100% | 0% | 0.0178 | | | |

Observations to keep in mind:

- Separation gaps from the equal-distance surface are accurate to about the grid error. Penetration depth at edges and corners is *under*-estimated: the surface measures how deep the overlap is along |dA| = |dB|, not the translational depth. For a 90 degree edge into a flat face it gives about 0.83 of the true depth. The point-sampling baseline does not have this bias because it samples the box's corner in the ball's SDF.
- These scenes use spheres and boxes, which FCL handles analytically and with 12-triangle meshes. That favours FCL a lot. A fair comparison needs detailed non-convex shapes (mesh-to-SDF baking is not done yet).
- Work counts cell tests only; the coarse block tests of `hierarchical` and the re-seeds of `tracked` are not counted.

Not yet: mesh-to-SDF baking, a broad phase, contact persistence across frames.

## Run

```bash
pip install -r requirements.txt
python -m pytest -q tests                      # uses cuda:0 if present, else Warp's CPU backend
python bench/bench_transfers.py --bodies 8 --frames 100
python bench/compare.py --scene sweep                     # all methods, one pair
python bench/compare.py --scene row --bodies 16           # many pairs
```

No NVIDIA GPU? Open the Colab notebook above (free T4 runtime), or run it on Kaggle Notebooks.

## Conventions

- Poses are `wp.transform` (position, quaternion xyzw) mapping body-local to world.
- Contact normal points from B to A. `gap < 0` means penetration of depth `-gap`.
- Grids are cubic-cell and must be padded by more than `eps` plus a few cells.
