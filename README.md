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

## Status (step 1: correct baseline)

- `sdfcd/narrowphase.py`: brute-force pass over A's grid for every pair in one batched launch, with single-sample Lipschitz culling, a corner sign-change test, same-sign filtering, a Newton step onto the surface, and atomic append of contacts.
- `tests/test_groundtruth.py`: sphere-sphere, sphere-on-floor and rotated box-on-box cases with closed-form gaps, normals and contact points, plus far-apart pairs that must report nothing. Bodies are translated and rotated off the origin to catch frame mix-ups.
- `bench/bench_transfers.py`: frame loop in two modes, `resident` (zero copies, CUDA-graph replay on GPU) and `roundtrip` (2013-style upload of poses and read-back of contacts every frame). Reports ms/frame and bytes copied per frame.

Fixed relative to the 2013 code: B's SDF is always sampled in B's frame; depth is dA + dB (dB alone is about half of it); one contact criterion for every backend.

Not yet: hierarchical (coarse-to-fine) search, GPU temporal tracking, contact reduction (every surface cell is reported), broad phase, mesh-to-SDF baking. See the plan.

## Run

```bash
pip install -r requirements.txt
python -m pytest -q tests                      # uses cuda:0 if present, else Warp's CPU backend
python bench/bench_transfers.py --bodies 8 --frames 100
```

No NVIDIA GPU? Open the Colab notebook above (free T4 runtime), or run it on Kaggle Notebooks.

## Conventions

- Poses are `wp.transform` (position, quaternion xyzw) mapping body-local to world.
- Contact normal points from B to A. `gap < 0` means penetration of depth `-gap`.
- Grids are cubic-cell and must be padded by more than `eps` plus a few cells.
