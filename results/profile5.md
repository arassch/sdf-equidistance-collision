   CUDA Toolkit 13.4, Driver 13.0
   Devices:
     "cpu"      : "x86_64"
     "cuda:0"   : "Tesla T4" (15 GiB, sm_75, mempool enabled)
     "cuda:1"   : "Tesla T4" (15 GiB, sm_75, mempool enabled)
   CUDA peer access:
     Supported fully (all-directional)
   Kernel cache:
     /root/.cache/warp/1.20.1

## panda (fine_eps None, late_refine overlap): whole collide 2.492 ms, ours 1.785 ms per pass (graph), detect+select 1.717 ms
pairs 25; A grid (145, 145, 325) cells, (37, 37, 82) blocks/pair (2806450 coarse block tests)
blocks queued 2386, sub-blocks kept 8602, candidates 14886, contacts 13638, selected 64
| kernel | ms (synced) |
|---|---|
| finish_candidates | 0.938 |
| coarse_blocks | 0.334 |
| nw_min | 0.182 |
| nw_claim | 0.172 |
| fine_subblocks | 0.120 |
| refine_selected | 0.113 |
| cull_subblocks | 0.074 |
| stiff_force | 0.071 |
| sel_compact | 0.059 |
| sel_clear | 0.052 |
| stiff_write | 0.052 |
| _gather_poses | 0.047 |
| stiff_kept_depth | 0.045 |
| end_frame | 0.039 |
| stiff_clear | 0.037 |
| begin_frame | 0.036 |
| clear_pair_track | 0.033 |
