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
  - `points` (contact-point tracking; not the `points` baseline below): last frame's contact points are reused. A pair is searched again (like `hierarchical`) only once its bodies may have moved more than a margin relative to each other since the last search, and a point is refined again only once the other body has moved past it by more than `point_tol`. See [Contact-point tracking](#contact-point-tracking-methodpoints-kaggle-t4-2026-12-17).
  - `tracked`: last frame's surface *blocks* plus a one-block border (enough for `track_radius` up to the block size), culled with the same block bounds and refined like `hierarchical`. No coarse pass over all blocks, and one atomic claim per block instead of per cell. Pairs with no tracked surface get a coarse search every frame; tracked pairs are re-searched every `reseed_every` frames.
- The cell test no longer uses the 8-corner sign test: a cell owns the surface point its centre projects to (one Newton step). Reported gaps are then refined by sliding along the surface to lower dA + dB (`refine`, default 3 iterations).
- Penetration depth (`depth="surface"`, default): the equal-distance surface measures overlap along |dA| = |dB|, which is shallower than the translational depth at edges and corners (about 0.83x at a 90 degree edge). Contact cells therefore also search for the deepest point of each body inside the other (projected descent), and report that depth, its normal, and the middle of the overlap as the contact point. `depth="equal_distance"` keeps the raw measure.
- `sdfcd/reduce.py`: `ContactReducer`, contact reduction on the device. Keeps at most `slots` contacts per pair (deepest per spatial bin); the deepest contact of each pair always survives.
- `sdfcd/baselines.py`: other algorithms to compare against:
  - `points`: surface points of each body looked up in the other's SDF, both ways (the usual SDF approach in current engines). GPU-resident, same grids and output format. `points_grid` is the same with the points moved onto each grid's own isosurface.
  - `fcl_gjk`: [FCL](https://github.com/flexible-collision-library/fcl) on the CPU with exact convex primitives (GJK/EPA). Also produces box-box ground truth, so it is a reference rather than a contender.
  - `fcl_bvh`: FCL on the CPU with triangle meshes and bounding-volume hierarchies, as used for general shapes.
- `sdfcd/scenarios.py`: the `sweep` and `row` scenes with poses for every frame and ground-truth gaps.
- `sdfcd/viz.py`: the animation above (`sweep_animation`, `save_gif`).
- `bench/compare.py`: speed, accuracy (recall of contacts and near misses, false alarms, sign errors, gap error), work and contact counts per method. GPU methods are timed with all poses on the device and no copies in the loop.
- `bench/bench_transfers.py`: frame loop in `resident` (zero copies, CUDA-graph replay) and `roundtrip` (2013-style upload and read-back every frame) modes; `--method` and `--reduce` select the search and contact reduction.
- `tests/`: closed-form ground truth (sphere-sphere, sphere on slab, rotated box stack), method agreement (hierarchical and tracked must match brute force every frame of a sweep), re-seeding after a teleport, baselines and contact reduction.

Fixed relative to the 2013 code: B's SDF is always sampled in B's frame; depth is dA + dB (dB alone is about half of it); one contact criterion for every backend; a symmetric tracking window; periodic re-seeding.

## Results so far

T4 (Colab), 64 bodies, cell 0.02, before the block tracking and depth work: hierarchical 1.26 ms/frame, tracked 3.0 ms, brute 4.5 ms, surface points 0.17 ms; FCL GJK 1.3 ms and BVH 13.5 ms on the CPU. Frame loop: 8 bodies 0.27 ms resident vs 1.32 ms round trip.

Why tracked was slower then: each surface cell spawned a 5x5x5 window of cell claims (2.1 M atomic claims for 0.2 M real tests on the 64-body scene) and launches were sized to capacity (16 M mostly idle threads). Tracking now works on blocks and launch sizes are bounded (`blocks_per_pair`, `active_per_pair`, overflow is reported).

T4 (Colab), 64 bodies, cell 0.02, 120 frames (`compare.py --scene row`), after block tracking, refinement and depth correction:

| method | ms/frame | gap err | cells or points tested/frame |
|---|---|---|---|
| brute | 4.23 | 0.0030 | 12.6 M |
| hierarchical | 0.95 | 0.0030 | 0.40 M |
| tracked | 0.97 | 0.0030 | 0.37 M |
| points (exact analytic surface points) | 0.18 | 0.0002 | 1.1 M |
| points_grid (points on the grids' own isosurface) | 0.17 | 0.0036 | 1.1 M |
| fcl_gjk (CPU) | 1.85 | reference | |
| fcl_bvh (CPU) | 17.5 | 0.0161 | |

Before these changes: hierarchical 1.26 ms, tracked 3.0 ms, gap error 0.0080. On the packed scene of `bench_transfers.py` (every pair touching, 35k contacts) hierarchical with reduction takes 2.4 ms, because depth correction runs on every contact.

All methods: 100% recall of contacts and near misses, no false alarms. Gap error was 0.008 before refinement and depth correction.

What limits accuracy now is the grid itself: trilinear interpolation rounds sharp features (a box corner reads about half a cell outside, an edge about a third of a cell). The `points` baseline avoids that only because primitives give exact surface points; with points taken from the SDF grids (`points_grid`), as an SDF-only pipeline would have, its error is slightly worse than the equal-distance method's.

These scenes use spheres and boxes, which FCL handles analytically and with 12-triangle meshes, so they favour FCL. Detailed non-convex shapes are the next fair test.

Not yet: mesh-to-SDF baking, a broad phase. Contact persistence across frames: see `method="points"` below.

## When would you pick our collision? (nut-bolt, Kaggle T4, 2026-12-17)

Question: as a Newton user (MuJoCo-Warp solver), is there a setting where our
equal-distance contacts are the better choice than Newton's mesh-SDF or
hydroelastic contacts? Test: the nut-bolt scene, 20 worlds, every method at
several substep counts and collision rates (`--substeps S --collide-every K`),
all in one Kaggle session so the times compare. Files: `results/rate*_*.json`,
`results/load_*.json`.

Terms. *Frame*: one whole simulation step (collision + all substeps), CUDA
graph. *Collide*: one contact-generation pass for the whole scene. *Sink*:
deepest / mean overlap between nut and bolt, measured against the exact
meshes. *Holds*: the nut stays on the thread; *falls off*: it drops more than
30 mm (it slides down the bolt and lands on the ground). A nut that holds
settles 5-10 mm, depending on the method. *Ours*: Newton's contact-selection
rule (`--select newton`); *fs2*: the coarser fine pass (`--fine-scale 2`).

| setting | Newton mesh-SDF | Newton hydroelastic | ours |
|---|---|---|---|
| 5 substeps, contacts once per frame (Newton SDF example's own) | 8.34 ms, collide 3.95, sink 0.17 / 0.02, holds | 3.22 ms, collide 0.36, **falls off in 20/20 worlds** | **6.26 ms**, collide 2.76, **sink 0.06 / 0.01**, holds |
| 4 substeps, contacts every 2nd (hydro example's own) | 9.74 ms (12-16 run) | 7.00 ms, collide 1.30 (x2), sink 1.06 / 0.17, holds | ours at 4 substeps, once: 5.59 ms, holds |
| cheapest setting that holds | 6.43 ms (2 substeps), sink 0.49 / 0.14 | **4.09-4.18 ms** (2 substeps), sink 0.85 / 0.83 | 4.16 ms (3 substeps, fs2), sink 0.44 / 0.05 |

Hydroelastic holds the nut at 2-4 substeps, but falls off at 5 substeps (with
contacts once per frame or every 2nd substep) and slides 10-14 mm down the
thread at 5-8 substeps. With 20x the load on the thread it also falls off at 4
substeps with contacts once per frame. Ours holds at 3-5 substeps with
any load tried (MuJoCo's contact softness is set per acceleration, so ours and
Newton SDF do not change with load; hydroelastic's `kh` is a pressure, so it does).

What this means for a user:

- **Ours vs Newton mesh-SDF: pick ours.** It is faster at every substep count
  where both hold (3 substeps 4.95 vs 6.9 ms, 4: 5.6 vs 7.7, 5: 6.3 vs 8.3; 4.2 ms
  with fs2) and sinks less at the same setting. At 2 substeps our nut settles 6 mm
  lower than at 3-5 (it may skip a thread), so we don't count that one.
- **Ours vs hydroelastic: a tie on speed, a win on robustness and overlap.**
  Hydro tuned to its best setting (2 substeps) and ours at its best (3
  substeps, fs2) take the same frame time (4.1 vs 4.2 ms), but hydro keeps the
  nut 0.83 mm into the bolt on average (the thread is about 1.4 mm deep) vs 0.05 mm for ours. Hydro is
  also sensitive to the substep count: Newton SDF's own settings make its nut fall off.
- Not a win yet: a hydro user who tunes substeps gets the same speed.

Video: [nut-bolt at 5 substeps, contacts once per frame](docs/videos/nutbolt_rate_compare.mp4)
(Newton mesh-SDF, hydroelastic, ours, and hydroelastic at its own settings; 1-world clips,
20-world bars). Clips: `python bench/scene_3d.py nutbolt --variants newton-s5c5 hydro-s5c5 ours-s5c5 hydro-s4c2 --separate DIR`
(`-x<k>` adds k times the load).

Note: our collision query takes 2.8 ms in these runs vs 1.4 ms in the 12-16
runs, with the same code. The nuts now screw about 6 mm further down (MuJoCo-Warp
4.2.0 came out on 12-16), so more thread is in contact. fs2 brings it back to 1.3 ms.

## Does sinking matter? Task success against frame time (Kaggle T4, 2026-12-18)

Question: is sinking itself a problem, or is a faster method that sinks more fine as
long as the task still works? Test: every scene, every collision method, a sweep of
solver settings (`S` substeps per frame, a collision pass every `K` substeps), all in
one Kaggle session. For each run: whole-frame time, collision-query time, deepest
sinking, and the scene's own task check. `python bench/frontier.py`, then
`python bench/plot_frontier.py`; raw rows in `results/frontier_*.json`.

Terms. *Frame*: one whole simulation step (all substeps and collision passes, CUDA
graph). *Collide*: one collision pass for the whole scene. *Sink max*: deepest overlap
between the exact meshes on the colliding pairs during the run. *S/K*: S substeps per
frame, collision every K substeps. *Passes* means the task check below succeeded:

* nut-bolt (20 worlds, 2 s): the nut stays on the thread in every world (fails if it drops more than 30 mm)
* bricks: the example's own check (three bricks stacked, aligned within 1 cm)
* Panda pen and cube: the example's own checks (pen held within 20 deg of level while
  carried, object lifted 15 cm, object ends upright in the cup)
* RJ45: plug seats (at least 24 mm in), latch flexes (at least 4 deg) and holds the plug
  after the pull-back (at least 20 mm in), nothing pushed through, example's own check

![Task success against frame time](docs/frontier.png)

*One row per method, one dot per solver setting at its frame time. Filled: the task
succeeded. Hollow with a cross: it failed. Ring: the fastest setting that succeeds.*

Fastest setting that still does the task (frame ms / collide ms / sink max mm):

| scene | Newton mesh-SDF | Newton hydroelastic | ours | fastest |
|---|---|---|---|---|
| nut-bolt, 20 worlds | 6.0 / 4.15 / 0.49 (S2/K2) | 4.2 / 0.95 / 0.85 (S2/K2) | **3.5 / 1.37 / 0.37** (S2/K2) | ours |
| bricks | **7.6 / 1.88 / 0.29** (S3/K3); with proxies 13.7 | not in the example | 8.3 / 1.23 / 0.33 (S3/K3) | Newton mesh-SDF |
| Panda pen | not in the example | **6.4 / 0.87 / 0.86** (S3/K3) | 8.1 / 1.82 / 1.79 (S2/K1) | hydro |
| Panda cube | not in the example | **5.6 / 0.91 / 1.40** (S2/K2) | 6.6 / 1.27 / 1.21 (S2/K2) | hydro |
| RJ45 | **2.3 / 0.21 / 0.05** (S1/K1) | 2.8 / 0.55 / 0.07 (S1/K1) | 2.8 / 0.91 / 0.13 (S1/K1) | Newton mesh-SDF |

What this says:

- **Sinking by itself does not decide success.** Hydroelastic sinks 0.5-1.4 mm in
  every scene and still does the Panda tasks and keeps the nut on at most settings.
  Where tasks fail, the cause is the solver setting: too few substeps (bricks at 2,
  hydro's pen at 2) or too few collision passes (hydro's nut at 5 substeps with one
  pass per frame keeps only 8 contacts per pair and slides off, with the same 0.85 mm
  sink as its passing runs). So for these tasks a stable run that
  sinks a bit is fine.
- **So the race is frame time at the cheapest passing setting.** Ours wins nut-bolt
  (3.5 ms vs hydro 4.2, mesh-SDF 6.0; at 2 substeps our nuts settle 8.8 mm vs 4.5-4.9 for
  the others, still on the thread). Newton's mesh-SDF wins bricks (our collide is
  faster, 1.23 vs 1.88 ms, but the solver pays more for our contacts) and RJ45 (every
  method passes even at 1 substep; their 128^3 SDF query is the cheapest). Hydro wins
  both Panda scenes.
- **Our pen grasp is fragile.** Ours lifts the pen only when collision runs at least
  every 2-3 substeps; with one pass per frame the fingers never lift it, and at the
  example's own setting (S10/K2) the pen tilted 20.4 deg (limit 20) and failed this time
  (it passed at 20.8 ms before). It passes at S6/K2, S6/K3, and with a pass every substep.
- Sinking still matters where the overlap is a sizable part of the clearance (the
  nut-bolt thread is about 1.4 mm deep; hydro's 0.8 mm mean overlap is half of it) or for
  contact forces and tactile sensing, which these task checks do not measure.

Per scene, every setting (frame ms / collide ms / sink max mm; FAIL = task failed):

**Nut and bolt (20 worlds)** (frame ms / collide ms / sink max mm; FAIL = task failed)

| setting | Newton SDF | Newton hydro | ours |
|---|---|---|---|
| 8 substeps, collide every 8 | 9.1 / 3.36 / 0.80 | 10.0 / 0.96 / 0.52 | 6.6 / 0.74 / 0.04 |
| 5 substeps, collide every 1 | 21.0 / 3.75 / 0.30 | 9.3 / 0.81 / 0.45 | 9.3 / 1.04 / 0.09 |
| 5 substeps, collide every 5 | 7.7 / 3.43 / 0.17 | FAIL (3.3 / 0.36 / 0.85) | 4.9 / 0.73 / 0.10 |
| 4 substeps, collide every 2 | 10.4 / 3.66 / 0.40 | 6.1 / 0.73 / 1.06 | 5.4 / 1.02 / 0.20 |
| 4 substeps, collide every 4 | 7.0 / 3.41 / 0.31 | 6.5 / 0.93 / 0.82 | 4.4 / 0.96 / 0.82 |
| 3 substeps, collide every 3 | 6.3 / 3.48 / 0.69 | 5.5 / 1.17 / 0.73 | 3.7 / 1.04 / 0.44 |
| 2 substeps, collide every 2 | 6.0 / 4.15 / 0.49 | 4.2 / 0.95 / 0.85 | 3.5 / 1.37 / 0.37 |
| **fastest that passes** | **6.0** at S2/K2 | **4.2** at S2/K2 | **3.5** at S2/K2 |

**Brick stacking** (frame ms / collide ms / sink max mm; FAIL = task failed)

| setting | Newton SDF + proxies | Newton SDF | ours |
|---|---|---|---|
| 16 substeps, collide every 8 | 34.6 / 12.24 / 0.07 | 22.3 / 1.89 / 0.33 | 25.2 / 1.21 / 0.34 |
| 16 substeps, collide every 16 | 27.9 / 12.34 / 0.10 | 20.7 / 1.89 / 0.33 | 23.8 / 1.19 / 0.24 |
| 12 substeps, collide every 12 | 23.7 / 12.40 / 0.08 | 16.7 / 1.90 / 0.33 | 19.1 / 1.19 / 0.30 |
| 8 substeps, collide every 8 | 19.1 / 12.56 / 0.10 | 12.6 / 1.88 / 0.33 | 14.4 / 1.19 / 0.24 |
| 4 substeps, collide every 4 | 15.3 / 12.62 / 0.10 | 8.5 / 1.87 / 0.34 | 9.3 / 1.20 / 0.31 |
| 3 substeps, collide every 3 | 13.7 / 12.67 / 0.10 | 7.6 / 1.88 / 0.29 | 8.3 / 1.23 / 0.33 |
| 2 substeps, collide every 2 | FAIL (13.2 / 13.21 / 0.44) | FAIL (7.2 / 2.07 / 0.85) | FAIL (6.6 / 1.05 / 0.31) |
| 1 substeps, collide every 1 | FAIL (10.5 / 8.89 / 1.81) | FAIL (5.1 / 1.51 / 2.36) | FAIL (4.9 / 1.17 / 0.71) |
| **fastest that passes** | **13.7** at S3/K3 | **7.6** at S3/K3 | **8.3** at S3/K3 |

**Panda pen into cup** (frame ms / collide ms / sink max mm; FAIL = task failed)

| setting | Newton hydro | ours |
|---|---|---|
| 10 substeps, collide every 1 | 21.1 / 0.88 / 0.81 | 31.1 / 1.80 / 0.15 |
| 10 substeps, collide every 2 | 17.1 / 0.88 / 0.78 | FAIL (21.1 / 1.79 / 0.50) |
| 10 substeps, collide every 5 | 13.4 / 0.86 / 0.75 | FAIL (15.1 / 1.68 / 1.06) |
| 10 substeps, collide every 10 | 12.5 / 0.87 / 0.85 | FAIL (13.2 / 1.68 / 0.71) |
| 6 substeps, collide every 1 | 14.5 / 0.87 / 0.75 | 18.7 / 1.82 / 0.32 |
| 6 substeps, collide every 2 | 10.9 / 0.87 / 0.84 | 13.5 / 1.83 / 0.59 |
| 6 substeps, collide every 3 | 9.7 / 0.87 / 0.75 | 11.4 / 1.79 / 0.59 |
| 6 substeps, collide every 6 | 9.1 / 0.86 / 0.76 | FAIL (8.1 / 1.81 / 0.59) |
| 4 substeps, collide every 1 | 10.4 / 0.87 / 0.70 | 13.5 / 1.82 / 0.65 |
| 4 substeps, collide every 2 | 8.5 / 0.87 / 0.70 | FAIL (9.9 / 1.81 / 1.35) |
| 4 substeps, collide every 4 | 7.4 / 0.86 / 0.80 | FAIL (6.9 / 1.78 / 0.90) |
| 3 substeps, collide every 1 | 8.6 / 0.86 / 0.99 | 10.9 / 1.82 / 1.03 |
| 3 substeps, collide every 3 | 6.4 / 0.87 / 0.86 | FAIL (6.2 / 1.80 / 0.98) |
| 2 substeps, collide every 1 | FAIL (6.7 / 0.87 / 1.48) | 8.1 / 1.82 / 1.79 |
| 2 substeps, collide every 2 | FAIL (5.8 / 0.85 / 3.43) | FAIL (5.5 / 1.81 / 1.04) |
| **fastest that passes** | **6.4** at S3/K3 | **8.1** at S2/K1 |

**Panda cube into cup** (frame ms / collide ms / sink max mm; FAIL = task failed)

| setting | Newton hydro | ours |
|---|---|---|
| 10 substeps, collide every 1 | 20.5 / 0.92 / 0.48 | 23.7 / 1.25 / 0.34 |
| 10 substeps, collide every 2 | 15.7 / 0.92 / 0.61 | 17.8 / 1.26 / 0.49 |
| 10 substeps, collide every 5 | 13.0 / 0.91 / 0.54 | 14.7 / 1.25 / 0.53 |
| 10 substeps, collide every 10 | 11.7 / 0.91 / 0.50 | FAIL (12.4 / 1.00 / 1.62) |
| 6 substeps, collide every 1 | 13.5 / 0.88 / 0.52 | 15.6 / 1.26 / 0.36 |
| 6 substeps, collide every 2 | 10.9 / 0.91 / 0.58 | 12.8 / 1.26 / 0.46 |
| 6 substeps, collide every 3 | 9.5 / 0.91 / 0.49 | 11.7 / 1.25 / 0.68 |
| 6 substeps, collide every 6 | 8.7 / 0.90 / 0.55 | 10.3 / 1.23 / 0.79 |
| 4 substeps, collide every 1 | 10.3 / 0.92 / 0.68 | 12.1 / 1.26 / 0.56 |
| 4 substeps, collide every 2 | 8.3 / 0.90 / 0.73 | 9.8 / 1.26 / 0.66 |
| 4 substeps, collide every 4 | 7.4 / 0.90 / 0.84 | 8.9 / 1.26 / 1.07 |
| 3 substeps, collide every 1 | 8.3 / 0.91 / 0.72 | 9.8 / 1.26 / 0.84 |
| 3 substeps, collide every 3 | 6.3 / 0.91 / 0.63 | 7.8 / 1.24 / 1.22 |
| 2 substeps, collide every 1 | 6.6 / 0.91 / 1.22 | 7.6 / 1.25 / 1.19 |
| 2 substeps, collide every 2 | 5.6 / 0.91 / 1.40 | 6.6 / 1.27 / 1.21 |
| **fastest that passes** | **5.6** at S2/K2 | **6.6** at S2/K2 |

**RJ45 plug** (frame ms / collide ms / sink max mm; FAIL = task failed)

| setting | Newton SDF | Newton hydro | ours |
|---|---|---|---|
| 6 substeps, collide every 1 | 13.5 / 0.27 / 0.05 | 16.2 / 0.65 / 0.05 | 16.4 / 1.05 / 0.05 |
| 6 substeps, collide every 2 | 12.4 / 0.27 / 0.05 | 14.2 / 0.72 / 0.05 | 13.2 / 1.02 / 0.05 |
| 6 substeps, collide every 3 | 11.8 / 0.34 / 0.05 | 13.2 / 0.73 / 0.05 | 12.3 / 1.06 / 0.05 |
| 6 substeps, collide every 6 | 11.5 / 0.34 / 0.05 | 12.6 / 0.66 / 0.05 | 11.4 / 1.03 / 0.05 |
| 4 substeps, collide every 1 | 9.0 / 0.28 / 0.05 | 10.9 / 0.66 / 0.05 | 10.8 / 1.07 / 0.05 |
| 3 substeps, collide every 1 | 6.9 / 0.28 / 0.05 | 8.4 / 0.67 / 0.05 | 8.3 / 1.06 / 0.05 |
| 3 substeps, collide every 3 | 6.3 / 0.29 / 0.05 | 7.1 / 0.68 / 0.05 | 6.5 / 1.07 / 0.05 |
| 2 substeps, collide every 1 | 4.7 / 0.30 / 0.05 | 5.7 / 0.70 / 0.05 | 5.6 / 1.07 / 0.05 |
| 2 substeps, collide every 2 | 4.3 / 0.30 / 0.05 | 5.0 / 0.69 / 0.05 | 4.9 / 1.10 / 0.06 |
| 1 substeps, collide every 1 | 2.3 / 0.21 / 0.05 | 2.8 / 0.55 / 0.07 | 2.8 / 0.91 / 0.13 |
| **fastest that passes** | **2.3** at S1/K1 | **2.8** at S1/K1 | **2.8** at S1/K1 |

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

### Newton 1.9 baseline (Colab T4, 120 frames, examples as shipped)

| example | solver | worlds | ms/frame | ms/collide | contacts |
|---|---|---|---|---|---|
| nut_bolt_sdf (mesh vs SDF) | mujoco | 100 | 18.47 | 14.06 | 9754 |
| nut_bolt_hydro (hydroelastic) | mujoco | 20 | 6.45 | 3.86 | 870 |
| rj45_plug | VBD | 1 | 10.81 | 2.01 | 180 |
| nut_bolt_sdf | mujoco | 1 | 4.42 | 3.40 | 97 |
| nut_bolt_hydro | mujoco | 1 | 4.28 | 3.81 | 42 |

One nut-bolt pair costs about 3.4 to 3.8 ms of collision per frame in Newton, mostly fixed overhead
(hydroelastic barely changes from 1 to 20 worlds). Produced by `notebooks/newton_t4.ipynb`.

### Our method inside Newton: nut and bolt (Colab T4, MuJoCo solver, `notebooks/newton_equidistance_t4.ipynb`)

Same scene, solver, frame rate and substeps; only the nut-bolt collision changes. Collision times are
CUDA-graph timings of one collision pass (Newton's pipeline handles the ground in every variant, about
0.12 ms). "Sink" is the deepest penetration between the exact meshes during the run; "error" compares the
reported separation with the exact meshes at the same pose.

| variant | worlds | ms/frame | collision ms | of which ours | contacts/pair | sink max / mean (mm) | error (mm) |
|---|---|---|---|---|---|---|---|
| Newton mesh-SDF (512) | 1 | 4.17 | 0.41 | | 83 | 0.17 / 0.010 | 0.0004 |
| Newton hydroelastic (128) | 1 | 4.23 | 0.37 | | 26 | 1.06 / 0.096 | 0.012 |
| ours, coarse-to-fine, 0.5 mm grid | 1 | 3.48 | 0.24 | 0.12 | 23 | 0.93 / 0.110 | 0.062 |
| ours, coarse-to-fine, 0.25 mm grid | 1 | 4.20 | 0.83 | 0.68 | 61 | 0.76 / 0.037 | 0.003 |
| ours, tracked, 0.25 mm grid | 1 | 4.16 | 0.70 | 0.56 | 61 | 0.76 / 0.036 | 0.003 |
| Newton mesh-SDF (512) | 20 | 7.47 | 3.17 | | 76 | 0.17 / 0.038 | 0.0005 |
| Newton hydroelastic (128) | 20 | 5.82 | 0.74 | | 29 | 1.06 / 0.302 | 0.029 |
| ours, coarse-to-fine, 0.25 mm grid | 20 | 8.66 | 3.84 | 3.70 | 60 | 0.76 / 0.143 | 0.004 |
| ours, tracked, 0.25 mm grid | 20 | 8.86 | 4.02 | 3.89 | 60 | 0.76 / 0.140 | 0.004 |

Not a win yet: at 0.5 mm we are about 2.4x faster than Newton's mesh-SDF on the pair but let the parts sink
far deeper; at 0.25 mm our contacts are accurate but slower, and with 20 worlds hydroelastic is 5x faster.

#### After the speed work (Kaggle T4, commit 51be0eb, `notebooks/newton_equidistance_kaggle.ipynb`)

Grid-stride launches, per-(bin, normal direction) reduction before refinement and depth, and a separate
2x2x2 sub-block cull pass. 0.25 mm grid, 1 mm speculative range unless noted.

| variant | worlds | collision ms | of which ours | contacts/pair | sink max / mean (mm) | error (mm) | nut turn (deg) |
|---|---|---|---|---|---|---|---|
| Newton mesh-SDF (512) | 1 | 0.417 | | 82 | 0.17 / 0.010 | 0.001 | 53 |
| Newton hydroelastic (128) | 1 | 0.385 | | 28 | 1.06 / 0.093 | 0.015 | 170 |
| ours, coarse-to-fine | 1 | 0.370 | 0.230 | 64 | 0.71 / 0.033 | 0.011 | 69 |
| ours, tracked | 1 | 0.367 | 0.226 | 64 | 0.71 / 0.033 | 0.012 | 62 |
| ours, coarse-to-fine, 3 mm range | 1 | 0.396 | 0.253 | 64 | 0.56 / 0.027 | 0.012 | 73 |
| Newton mesh-SDF (512) | 20 | 3.443 | | 76 | 0.17 / 0.038 | 0.001 | 92 |
| Newton hydroelastic (128) | 20 | 0.738 | | 28 | 1.06 / 0.301 | 0.027 | 68 |
| ours, coarse-to-fine | 20 | 1.622 | 1.592 | 64 | 0.71 / 0.129 | 0.025 | 5 |
| ours, tracked | 20 | 1.686 | 1.645 | 64 | 0.71 / 0.128 | 0.022 | 4 |
| ours, coarse-to-fine, 3 mm range | 20 | 2.671 | 2.456 | 64 | 0.56 / 0.105 | 0.023 | 5 |

Profile, one pair: 0.189 ms per pass with the sub-block cull, 0.198 ms without. Doing the cull inside the
cell kernel (commit 4487719) made each thread test 8 cells in turn and doubled the fine pass (1.43 to
3.34 ms at 20 pairs); the separate pass fixed it.

Now 2.1x faster than Newton's mesh-SDF at 20 worlds and slightly faster on one pair, but hydroelastic is
still 2.2x faster at 20 worlds. Open issues: parts sink about 3x deeper than with mesh-SDF; at 20 worlds
the nut barely turns with our contacts (5 deg against 92), which needs a look; the 3 mm range overflows the
candidate buffer at 20 worlds and costs 1 ms more for a small sinking gain.

#### Less sinking: more contacts per pair, finer bins (Kaggle T4)

The early reduction kept 64 contacts per pair in 2 mm bins. More, finer bins fix the sinking. Each
elliptic-cone contact takes 3 MuJoCo constraint rows and the example allows 500 per world, so the bench
now raises that budget for our variant (with 256 contacts rows were being dropped). 0.25 mm grid,
coarse-to-fine, 1 mm bins; 1 world 240 frames, 20 worlds 120 frames; sink = deepest exact-mesh
penetration, max / mean over checks:

| variant | worlds | collision ms | ms/frame | contacts/pair | sink max / mean (mm) |
|---|---|---|---|---|---|
| Newton mesh-SDF | 1 | 0.417 | 4.44 | 82 | 0.168 / 0.010 |
| ours, 64 slots, 2 mm bins (before) | 1 | 0.370 | 4.69 | 64 | 0.706 / 0.033 |
| **ours, 128 slots** | 1 | **0.356** | 5.73 | 128 | **0.040 / 0.005** |
| ours, 256 slots | 1 | 0.362 | 6.41 | 254 | 0.135 / 0.010 |
| Newton mesh-SDF | 20 | 3.443 | 7.80 | 76 | 0.169 / 0.038 |
| Newton hydroelastic | 20 | 0.738 | 6.13 | 28 | 1.061 / 0.301 |
| **ours, 128 slots** | 20 | **1.589** | 8.02 | 128 | **0.040 / 0.016** |
| ours, 256 slots | 20 | 1.510 | 9.31 | 253 | 0.135 / 0.034 |

With 128 contacts per pair in 1 mm (4-cell) bins, now the default, the parts sink about 4x less than with
Newton's mesh-SDF (max 0.040 against 0.168 mm), and collision is 2.2x faster at 20 worlds. The solver
pays for the extra contacts: a whole frame is 3% slower than mesh-SDF at 20 worlds. Hydroelastic is still
faster at 20 worlds but sinks about 19x deeper on average.

`bench/newton_video.py` films a slice through the bolt axis (bolt, nut, overlap, the dA = dB surface and
the contacts the solver received). All 20 worlds behave alike within a method; the nut's turn over a run
varies a lot between runs and settings, so it is not a reliable quality measure on its own.

### Scene 2: brick stacking (Kaggle T4, `bench/newton_bricks.py`)

Newton's `brick_stacking` example: a Franka stacks three 2x4 bricks on a fixed
floor of 8 bricks. The example adds hidden box and cylinder proxies to every
brick on top of the 256^3 mesh SDFs. Ours replaces the 27 brick-brick and
brick-floor pairs (0.2 mm grid, eps 1 mm). Our contacts keep each shape's
contact margin (40 um here): the stud-tube grip comes from that skin, and
without it the bricks do not hold together (cfc5bc4).

| variant | ms/frame | collide ms | contacts | overlap max / mean (mm) | stack built |
|---|---|---|---|---|---|
| Newton as shipped (mesh + proxies) | 28.5 | 12.57 | 343 | 0.089 / 0.030 | yes |
| Newton mesh only | 20.8 | 1.90 | 337 | 0.318 / 0.038 | yes |
| ours, 128 per pair | 56.3 | 1.09 | 823 | 0.170 / 0.025 | yes (sits 0.5 mm high) |
| ours, 64 per pair | 25.1 | 0.97 | 448 | 0.850 / 0.232 | no (pair not lifted) |

Detection is fastest with ours, but the solver pays for our extra contacts;
choosing fewer, better contacts is the next step.

### Contact selection (Kaggle T4, 2026-12-16)

Our detector finds hundreds of contacts per pair; the solver pays for each one. With
`select="newton"` our contacts go through Newton's own mesh-mesh reduction rule
(12 normal bins x (6 outline directions + deepest) + 100 voxel slots), so the
solver gets a Newton-sized contact set. `bench/contact_match.py` compares the two
contact sets on the same states.

Nut-bolt, 20 worlds, whole frame (CUDA graph):

| variant | ms/frame | ms/collide | contacts/pair | sink max/mean (mm) |
|---|---|---|---|---|
| Newton mesh-SDF | 8.73 | 4.05 | 83 | 0.169 / 0.018 |
| Newton hydroelastic | 7.25 | 1.29 | 29 | 1.061 / 0.173 |
| ours, 128 binned contacts | 9.46 | 2.74 | 128 | 0.040 / 0.012 |
| **ours, Newton's selection rule** | **6.42** | 2.80 | 61 | **0.072 / 0.013** |

Our contacts vs Newton's on the same frames (20 worlds): 59 vs 79 per pair; median
distance to the nearest matching contact 0.55 mm (Newton to ours) / 0.57 mm (ours
to Newton); separation differs by 0.001 mm; normals by 4.3 deg.

Feeding every candidate to Newton's rule, without our 1 mm binning first, makes
the contact sets match (78 vs 80 per pair, 0.41 mm median distance) and the
sinking then matches Newton's too (0.161 / 0.017 mm), but our collision pass
rises to 8.9 ms. Binning first is both faster and sinks less, so it stays.

Bricks with Newton's rule: 22.9 ms/frame (Newton 28.5, Newton mesh without proxies
20.8), 245 contacts (Newton 343), sink 0.21 / 0.05 mm, stacking succeeds.
Panda pen: with plain point contacts it fails (the pen pivots in the fingers once
lifted, [tilt plot](docs/panda_pen_tilt.png)). With `stiffness="hydro"` (per-contact
stiffness from kh x patch area x depth, spread over the kept contacts as Newton's
hydroelastic does), patch outlines taken only from overlapping contacts, and a
0.5 mm cell, it passes: max tilt 3.4 deg while carried, sink 0.50 / 0.06 mm
(hydroelastic 0.50 / 0.30), but 25.3 ms/frame and 2.5 ms collide vs hydroelastic's
16.3 and 0.87. At 1 mm cells it still pivots (37.6 deg).
Panda cube with Newton's rule: passes, 16.0 ms/frame (hydroelastic 15.8), sink
0.32 / 0.14 mm (hydroelastic 0.53 / 0.19).
RJ45 with Newton's rule: seats and latches like Newton; 16.3 ms/frame vs 13.5,
collide 1.03 vs 0.34 ms, 55 vs 57 contacts, sink 0.054 / 0.027 vs 0.051 / 0.027 mm.
Raw: `results/match*_nutbolt_*.json`, `results/*sel*.json`.

#### Where our collision time goes (Kaggle T4, `bench/profile_scene.py`)

| scene | whole collide | ours | biggest kernel |
|---|---|---|---|
| Panda pen (0.5 mm, no binning) | 2.30 ms | 1.59 ms | finish_candidates 0.86 ms (15k candidates, 67 kept) |
| RJ45, half inserted | 0.46 ms | 0.24 ms | coarse_blocks 0.13 ms (about 1 ms once seated) |
| nut-bolt, 20 worlds | 1.89 ms | 1.77 ms | fine_subblocks 0.91 ms (233k candidates) |

Tried so far:
- `fine_eps` 0.25 mm (test far sub-blocks as one 2h cell, refine only near contact):
  nut-bolt ours 1.60 ms (-10%), frame 6.79 ms, same sink; no gain on Panda or RJ45.
- Tracked search (reuse last frame's surface blocks): RJ45 collide 0.99 ms
  (hierarchical 0.97), frame 15.9; nut-bolt 20 worlds collide 3.15 ms (hierarchical
  2.65), frame 6.71, sink 0.072 / 0.013. No gain as it stands.
- Panda pen, select before refining (`late_refine`):

  | variant | ms/frame | ms/collide | pen |
  |---|---|---|---|
  | refine all 15k candidates (current pass) | 25.6 | 2.52 | holds (tilt 3.5 deg) |
  | `late_refine=True`: select raw, refine the ~65 kept | **21.0** | **1.81** | slips (54 deg) |
  | `late_refine="overlap"`: refine overlapping first, near ones late | 23.4 | 2.46 | slips |

  Almost all 15k candidates already overlap, so "overlap" saves nothing. Both
  variants slip, so the grip depends on refinement turning near-band candidates
  into overlapping, force-carrying ones. That may mean the passing setup counts
  some contact area twice.
- Grip force on the pen (`--grip`, `bench/plot_grip.py`, median during the 2-4 s carry):

  | variant | ms/frame | grip force | overlapping contacts | max tilt |
  |---|---|---|---|---|
  | Newton hydroelastic | 17.0 | 17.3 N | 14 | 1.6 deg (holds) |
  | ours, refine all | 24.9 | 164.5 N | 8 | 3.9 deg (holds) |
  | ours, late refine (before fix) | 20.4 | 20.0 N, spikes to 35,000 N | 12 | 78 deg (slips) |
  | ours, late refine + near-gap clamp (951111a) | 20.1 | 46.2 N, peak 197 N | 12 | 40 deg (slips) |

  (This was an estimate; see the actuator-force check below: the real squeeze is the same.) The clamp fix removed the huge spikes, but late refine still slips.
  Plot: [results/panda_grip_force.png](results/panda_grip_force.png),
  [results/panda_grip_force2.png](results/panda_grip_force2.png).
- Like for like (`--substeps`, `--collide-every`, same for all three; nut-bolt, 20 worlds;
  `results/nutbolt_20w_same_*.json`). Newton's own examples differ: SDF collides once per
  frame with 5 substeps, hydro every 2 of 4 substeps.

  | settings | method | ms/frame | ms/collide | contacts/pair | sink max / mean mm | solver iters |
  |---|---|---|---|---|---|---|
  | 5 substeps, collide once | Newton SDF | 7.43 | 3.15 | 76 | 0.169 / 0.039 | 1.8 |
  | | Newton hydro | **3.26** | **0.36** | 8 | 0.851 / 0.142 | **1.3** |
  | | ours | 5.13 | 1.41 | 34 | **0.059 / 0.019** | 1.5 |
  | 4 substeps, collide every 2 | Newton SDF | 9.74 | 3.31 | 77 | 0.401 / 0.091 | 2.8 |
  | | Newton hydro | **5.81** | **0.75** | 28 | 1.061 / 0.297 | 2.8 |
  | | ours | 6.16 | 1.75 | 34 | **0.200 / 0.053** | **2.2** |

  With the same settings hydro has the fastest frame; our earlier frame win over hydro
  came from the examples' different settings. Ours beats Newton SDF on every column and
  sinks 5-14x less than hydro. Outside collision, our solver time is lower than hydro's at
  4 substeps (2.7 vs 4.3 ms, fewer iterations) but higher at 5 (3.7 vs 2.9 ms, where hydro
  keeps only 8 contacts per pair).
- Pen grip, real gripper force: MuJoCo's finger actuator force during the carry is the
  same for hydro and ours (7.9 vs 8.0 N per finger; `results/grip_act.json`). The
  "164 N vs 17 N" above was a stiffness x overlap estimate, not the force MuJoCo
  applies, so there is no 10x overcount. Ours holds the pen (tilt 2.3 deg, 23.8 vs
  16.5 ms/frame).
- All scenes, frame / collide ms / MuJoCo solver iterations per step (`results/iters_*.json`,
  `results/rj45_hydro.json`; every run passes its task):

  | scene | Newton | ours |
  |---|---|---|
  | bricks | SDF 27.9 / 11.5 / 1.0, mesh only 20.4 / 1.88 / 1.0 | 23.1 / **1.11** / 1.0 |
  | Panda cube | hydro **15.8 / 0.90 / 2.7** | 17.8 / 1.25 / 4.7 |
  | Panda pen | hydro **16.6 / 0.87 / 3.5** | 23.8 / 2.13 / 4.6 |
  | RJ45 (VBD, no iteration count) | SDF **12.5 / 0.27**, hydro 16.0 / 0.64 | 14.9 / 1.05 |

  Hydro does not need more solver iterations than ours; on the Panda scenes it needs fewer.
- Cull coarse blocks outside B's bounding box (fa6a919, now default):

  | scene | coarse_blocks before / after | whole collide before / after |
  |---|---|---|
  | Panda pen | 0.341 / **0.160** ms | 2.30 / **2.10** ms |
  | RJ45, half in | 0.13 / **0.061** ms | 0.46 / **0.40** ms |
  | nut-bolt, 20 worlds | 0.237 / **0.188** ms | 1.89 / **1.61** ms |
Raw: `results/profile*.md`, `results/*tracked*.json`, `results/panda_pen_fine2.json`,
`results/panda_pen_late.json`, `results/panda_pen_overlap.json`, `results/grip_*.json`.

#### Fewer candidates: one test per 2x2x2 sub-block (`--fine-scale 2`, Kaggle T4, 2026-12-16)

The fine pass used to test all 8 cells of each surviving sub-block, but binning keeps only one
candidate per 4-cell bin and refinement then slides it to the true closest point. With
`fine_scale=2` each sub-block is tested as one cell of twice the size (about 4x fewer candidates;
CPU test: same minimum gap to 3 um). Same settings for old and new run:

| Scene | fine scale | Frame ms | Collide ms | Solver iters | Contacts/pair | Sink max / mean mm |
|---|---|---|---|---|---|---|
| Nut-bolt 20 worlds (5 substeps, collide once) | 1 | 5.30 | 1.46 | 1.5 | 35 | 0.059 / 0.020 |
| | 2 | **4.72** | **0.97** | 1.5 | 36 | 0.101 / 0.031 |
| | Newton hydro | 3.26 | 0.36 | 1.3 | 8 | 0.851 / 0.142 |
| | Newton SDF | 7.43 | 3.15 | 1.8 | 76 | 0.169 / 0.039 |
| Panda pen (passing setup) | 1 | 24.5 | 2.20 | 5.2 | 56 | 0.499 / 0.073 |
| | 2 | **20.8** | **1.75** | 4.3 | 50 | 0.499 / 0.079 |
| | Newton hydro | 16.6 | 0.87 | 3.5 | 134 | 0.889 / 0.400 |

Results: `results/nutbolt_20w_fs{1,2}.json`, `results/pen_fs{1,2}.json`; pen still passes.

#### Contact-point tracking (`method="points"`, Kaggle T4, 2026-12-17)

The search (`hierarchical`) itself is cheap. Most of the collision time goes into refining
candidate points and correcting their depth. Tracking the *search region* (`tracked`) therefore
saved nothing, so this method tracks the *refined contact points* instead:

- **When to search again.** A search keeps every surface point whose gap is at most eps + margin
  (the margin defaults to 2 cells). dB at a fixed point of A's frame changes by at most how far B
  moved there. So while that motion stays below the margin, nothing new can come within eps.
  Per pair, each frame, we bound B's motion since the last search over the part of A's grid that
  B's grid covers, and search again only when the bound exceeds the margin.
- **Which points to refine again.** Each point adds up how far B has moved past it since its last
  refinement. Below `point_tol`, the point keeps last frame's result (the gap error is at most
  `point_tol`). Above it, the point restarts from its cell's search-time surface point, takes one
  Newton step back onto dA = dB, and is refined and depth-corrected as before. Points still
  farther than eps + 2r (r = half a cell's diagonal) plus the motion cost nothing.
- **Fair timing.** Repeating a collision call at one frozen pose would flatter this method,
  because every call after the first sees no motion (nut-bolt: 0.10 ms frozen vs 1.64 ms real).
  So the collision-query times below replay the run's own recorded poses in order
  (`bench/replay.py`).

Terms: *frame* = one whole simulation frame (collision plus all solver substeps); *collision
query* = our collision pass only, timed over the replayed poses; *solver iters* = MuJoCo
iterations per substep (VBD in RJ45 reports none); *searched* = share of pair-frames that ran a
new search; *refined* = share of tracked points refined again.

| Scene (same settings for both rows) | method | Frame ms | Collision query ms | Solver iters | Searched | Refined | Task / sinking |
|---|---|---|---|---|---|---|---|
| RJ45 plug | hierarchical | 17.9 | 0.72 | | | | seats and latches, overlap 0.016 mm |
| | **points** | **15.7** | **0.44** | | 6% | 50% | same, overlap 0.015 mm |
| Panda pen (passing setup) | hierarchical | 24.6 | 2.34 | 5.1 | | | pass |
| | points, `point_tol` 0.05 mm | 21.7 | 1.76 | 6.4 | 3% | 16% | **fail** (pen tilts 20.3 deg, limit 20) |
| | points, `point_tol` 0.01 mm | 22.0 | **1.74** | 5.5 | 3% | 22% | pass |
| | points, `point_tol` 0 | **21.8** | 2.23 | **3.1** | 3% | 40% | pass |
| Nut-bolt, 20 worlds (5 substeps, collide once) | hierarchical | 5.49 | 1.59 | 1.5 | | | sink max 0.059 mm |
| | points, margin 0.5 mm | 5.59 | 1.64 | 1.5 | 87% | 94% | 0.073 mm |
| | points, margin 2 mm | 5.35 | 1.37 | 1.5 | 54% | 95% | **0.42 mm** |

For comparison, Newton's own collision query: RJ45 SDF 0.27 ms, hydroelastic 0.64 ms; pen
hydroelastic 0.87 ms (3.5 solver iterations).

- **RJ45:** 39% less collision time, 12% shorter frames, same result. Our query is now faster than
  Newton hydroelastic (0.44 vs 0.64 ms), though not yet Newton SDF (0.27 ms).
- **Panda pen:** the default `point_tol` (0.1 cell) lets the grip drift and the pen tips past the
  limit; 0.01 mm passes with 26% less collision time. `point_tol` 0 refines every point that moved
  at all and saves less collision time, but the solver needs far fewer iterations (3.1, fewer than
  hydro's 3.5): the contact set stays the same from frame to frame, which suits the solver's warm
  start. Whole frame 11% shorter either way.
- **Nut-bolt:** no gain. The nut moves enough each frame that most pairs need a new search, and
  with binned contacts (one point per bin, chosen at search time) a wider margin lets the nut sink
  much deeper. Keep `hierarchical` here.

Results: `results/pts_*.json`, `results/pts2_*.json`.

### Comparison videos (`bench/compare_video.py`)

Renders on top, benchmark below: whole frame time, collision query time and
deepest penetration for each method (numbers from the `results/` file named in
the script), with the example's own pass/fail check under each name.

* [Nut and bolt at 5 substeps, contacts once per frame](docs/videos/nutbolt_rate_compare.mp4): hydroelastic's nut falls off the bolt; ours holds and is faster than Newton mesh-SDF
* [All scenes, one after another](docs/videos/all_compare.mp4) (60 s)
* [Nut and bolt](docs/videos/nutbolt_compare.mp4) and [zoomed on the nut](docs/videos/nutbolt_compare_zoom.mp4), half speed: Newton mesh-SDF, Newton hydroelastic, ours (bars: 20 worlds, same solver settings)
* [Brick stacking](docs/videos/bricks_compare.mp4): Newton mesh-SDF with its hidden proxies, Newton mesh-SDF only, ours
* [Panda pen into cup](docs/videos/panda_pen_compare.mp4): Newton hydroelastic, ours
* [Panda cube into cup](docs/videos/panda_cube_compare.mp4): Newton hydroelastic, ours
* [RJ45 plug](docs/videos/rj45_compare.mp4), zoomed on the latch, half speed: Newton mesh-SDF, Newton hydroelastic, ours

### 3D videos (Kaggle T4, `bench/scene_3d.py`)

Newton's own renderer, run headless, each variant side by side over the whole task:

* [Nut and bolt](docs/videos/nutbolt_3d.mp4): Newton mesh-SDF, Newton hydroelastic, ours
* [Brick stacking](docs/videos/bricks_3d.mp4): Newton, ours
* [Panda pen into cup](docs/videos/panda_3d.mp4): Newton hydroelastic, ours (setup that holds the pen: 0.5 mm cells, Newton's rule, hydro-style stiffness)
* [Panda cube into cup](docs/videos/panda_cube_3d.mp4): Newton hydroelastic, ours
* [RJ45 plug](docs/videos/rj45_3d.mp4): Newton, ours

### Videos (Kaggle T4, `bench/newton_video.py`)

Slice through the bolt axis: bolt blue, nut orange, overlap red, equal-distance
surface dA = dB green; contact dots red when overlapping, blue when apart.

**Newton mesh-SDF vs Newton hydroelastic vs ours, with a deep zoom** (bottom row:
a 0.6 mm window that follows the deepest overlap in the slice and prints its depth):

![3-way with deep zoom](docs/videos/nut_bolt_deep.gif)

Same, without the deep zoom: [nut_bolt_3way.gif](docs/videos/nut_bolt_3way.gif).
Earlier runs (64 contacts per pair): [1 world](docs/videos/nut_bolt_1world.gif),
[world 7 of 20](docs/videos/nut_bolt_20worlds_w7.gif).

**Brick stacking** (vertical slice through a stud row of the bottom brick; the
stack builds up over the run; floor bricks at the bottom):

![Bricks slice](docs/videos/bricks_slice.gif)

**Panda pen grasp** (slice through the pen axis and the finger-closing direction,
following the pen; finger pads green and orange, pen yellow):

![Panda pen slice](docs/videos/panda_pen_slice.gif)

**RJ45 plug** (slice along the insertion axis; plug orange, latch green, socket blue;
red = overlap of colliding parts, lilac = latch inside plug at the hinge, a pair
the example never collides):

![RJ45 slice](docs/videos/rj45_slice.gif)

Raw results: [results/](results/).

### Scene 3: Panda pick-and-place, hydroelastic (Kaggle T4, `bench/newton_panda.py`)

Newton's `robot_panda_hydro`: a Franka picks a pen (capsule) or a cube from a
table and drops it into a cup. Newton runs hydroelastic contacts (64^3 SDFs,
kh = 1e11) on hand, fingers, pads, table, object and cup, colliding 5 times per
frame. Ours replaces the 21 pairs per world that involve the object or the cup,
as rigid contacts (1 mm grid, eps 2 mm, 32 per pair).

| scene | variant | ms/frame | collide ms | contacts | overlap max / mean (mm) | lift (mm) | example's checks |
|---|---|---|---|---|---|---|---|
| pen | Newton hydro | 16.9 | 0.87 | 138 | 0.83 / 0.40 | 254 | pass |
| pen | ours | 24.2 | 1.22 | 71 | 1.08 / 0.34 | 205 | fail: pen tilted 21 deg (max 20) while carried |
| cube | Newton hydro | 15.8 | 0.91 | 125 | 0.53 / 0.19 | 223 | pass |
| cube | ours | 22.5 | 1.22 | 72 | 0.42 / 0.16 | 222 | pass |

Here hydroelastic wins on speed: its 64^3 SDFs are coarse and cheap, while we
search 21 pairs on a 1 mm grid. MuJoCo also hits its 15-iteration limit with
our rigid contacts (the example tunes the finger drives for compliant contact).

### Scene 4: RJ45 plug into socket, VBD solver (Kaggle T4, `bench/newton_rj45.py`)

Newton's `contacts_rj45_plug` with the gizmo scripted: push the plug 30 mm in
over 1.5 s (it starts 25 mm out), hold 0.5 s, pull back over 1 s. Ours replaces
plug-socket and latch-socket (0.1 mm grid, 64 per pair); collision runs every
substep (6 per frame).

| variant | ms/frame | collide ms | contacts | overlap max / mean (mm) | max insertion | after pull-back | latch deflection |
|---|---|---|---|---|---|---|---|
| Newton mesh SDF (128^3) | 13.6 | 0.27 | 57 | 0.051 / 0.027 | 25.1 mm | 24.4 mm (latched) | 8.5 deg |
| ours | 17.6 | 0.96 | 88 | 0.016 / 0.010 | 25.2 mm | 24.4 mm (latched) | 8.6 deg |

Same behaviour (seats, latch flexes and catches), 3x less overlap, but our
detection is 3.6x slower here. Coarser settings (eps 0.5 mm) narrow it:

| ours | collide ms | overlap max / mean (mm) |
|---|---|---|
| 0.1 mm cell, eps 1 mm | 0.96 | 0.016 / 0.010 |
| 0.15 mm cell, eps 0.5 mm | 0.82 | 0.021 / 0.015 |
| 0.2 mm cell, eps 0.5 mm | 0.68 | 0.027 / 0.019 |

Still 2.5x Newton's 0.27 ms, still half its overlap. In a tight fit the whole
plug lies within the near-contact band, so we search its entire surface.
