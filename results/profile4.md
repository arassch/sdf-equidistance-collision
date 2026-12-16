/usr/local/lib/python3.13/dist-packages/newton/_src/solvers/mujoco/solver_mujoco.py:8865: DeprecationWarning: In future, it will be an error for 'np.bool' scalars to be interpreted as an index
  body = mj_bodies[body_mapping[parent]].add_body(**body_kwargs)
solver iterations limit reached - please increase iterations beyond 15
To disable the print warning: m.opt.warn_overflow &= ~mjw.OverflowType.ITERATIONS (or = 0 for all)
   CUDA Toolkit 13.4, Driver 13.0
   Devices:
     "cpu"      : "x86_64"
     "cuda:0"   : "Tesla T4" (15 GiB, sm_75, mempool enabled)
     "cuda:1"   : "Tesla T4" (15 GiB, sm_75, mempool enabled)
   CUDA peer access:
     Supported fully (all-directional)
   Kernel cache:
     /root/.cache/warp/1.20.1

## panda (fine_eps None, late_refine True): whole collide 1.864 ms, ours 1.149 ms per pass (graph), detect+select 1.048 ms
pairs 25; A grid (145, 145, 325) cells, (37, 37, 82) blocks/pair (2806450 coarse block tests)
blocks queued 2480, sub-blocks kept 8827, candidates 15103, contacts 13673, selected 69
| kernel | ms (synced) |
|---|---|
| refine_selected | 0.362 |
| coarse_blocks | 0.341 |
| nw_min | 0.179 |
| nw_claim | 0.178 |
| fine_subblocks | 0.117 |
| finish_candidates | 0.103 |
| stiff_force | 0.074 |
| cull_subblocks | 0.074 |
| sel_compact | 0.064 |
| stiff_write | 0.053 |
| sel_clear | 0.053 |
| _gather_poses | 0.051 |
| stiff_kept_depth | 0.047 |
| stiff_clear | 0.042 |
| begin_frame | 0.037 |
| end_frame | 0.037 |
| clear_pair_track | 0.036 |
