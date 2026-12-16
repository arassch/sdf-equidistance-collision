   CUDA Toolkit 13.4, Driver 13.0
   Devices:
     "cpu"      : "x86_64"
     "cuda:0"   : "Tesla T4" (15 GiB, sm_75, mempool enabled)
     "cuda:1"   : "Tesla T4" (15 GiB, sm_75, mempool enabled)
   CUDA peer access:
     Supported fully (all-directional)
   Kernel cache:
     /root/.cache/warp/1.20.1

## panda (fine_eps None, late_refine False): whole collide 2.099 ms, ours 1.378 ms per pass (graph), detect+select 1.323 ms
pairs 25; A grid (145, 145, 325) cells, (37, 37, 82) blocks/pair (2806450 coarse block tests)
blocks queued 2356, sub-blocks kept 8536, candidates 14870, contacts 14642, selected 49
| kernel | ms (synced) |
|---|---|
| finish_candidates | 0.870 |
| nw_min | 0.173 |
| nw_claim | 0.164 |
| coarse_blocks | 0.160 |
| fine_subblocks | 0.112 |
| stiff_force | 0.065 |
| cull_subblocks | 0.065 |
| sel_compact | 0.059 |
| stiff_write | 0.054 |
| sel_clear | 0.050 |
| stiff_kept_depth | 0.045 |
| _gather_poses | 0.044 |
| pair_boxes | 0.043 |
| stiff_clear | 0.038 |
| end_frame | 0.038 |
| begin_frame | 0.035 |
| clear_pair_track | 0.032 |

## rj45 (fine_eps None, late_refine False): whole collide 0.402 ms, ours 0.174 ms per pass (graph), detect+select 0.165 ms
pairs 2; A grid (190, 494, 153) cells, (48, 124, 39) blocks/pair (464256 coarse block tests)
blocks queued 747, sub-blocks kept 1625, candidates 1005, contacts 99, selected 11
| kernel | ms (synced) |
|---|---|
| finish_candidates | 0.099 |
| coarse_blocks | 0.061 |
| nw_min | 0.059 |
| nw_claim | 0.059 |
| fine_subblocks | 0.052 |
| sel_compact | 0.051 |
| cull_subblocks | 0.045 |
| pair_boxes | 0.042 |
| early_min | 0.041 |
| sel_clear | 0.039 |
| _gather_poses | 0.039 |
| early_claim | 0.037 |
| end_frame | 0.030 |
| begin_frame | 0.030 |
| early_clear | 0.030 |
| early_compact | 0.029 |
| clear_pair_track | 0.028 |
Downloading nut/bolt assets...
Cloning https://github.com/isaac-sim/IsaacGymEnvs.git (ref: main)...
Successfully downloaded folder to: /root/.cache/newton/2ffe0bb20dcb0be4_1fb8764099721604c4960b299f4719f8b3040887/assets/factory/mesh/factory_nut_bolt
Assets downloaded to: /root/.cache/newton/2ffe0bb20dcb0be4_1fb8764099721604c4960b299f4719f8b3040887/assets/factory/mesh/factory_nut_bolt

## nutbolt (fine_eps None, late_refine False): whole collide 1.605 ms, ours 1.496 ms per pass (graph), detect+select 1.357 ms
pairs 20; A grid (144, 163, 88) cells, (36, 41, 22) blocks/pair (649440 coarse block tests)
blocks queued 31108, sub-blocks kept 113707, candidates 233696, contacts 9746, selected 1195
| kernel | ms (synced) |
|---|---|
| fine_subblocks | 0.885 |
| coarse_blocks | 0.188 |
| finish_candidates | 0.173 |
| cull_subblocks | 0.115 |
| early_min | 0.090 |
| nw_min | 0.076 |
| early_claim | 0.075 |
| nw_claim | 0.072 |
| sel_compact | 0.054 |
| sel_clear | 0.044 |
| _gather_poses | 0.040 |
| pair_boxes | 0.040 |
| early_clear | 0.034 |
| early_compact | 0.032 |
| end_frame | 0.032 |
| begin_frame | 0.031 |
| clear_pair_track | 0.031 |
