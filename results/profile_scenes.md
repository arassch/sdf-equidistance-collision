  body = mj_bodies[body_mapping[parent]].add_body(**body_kwargs)

## panda: ours 1.552 ms per pass (graph), detect+select 1.470 ms
pairs 25; A grid (145, 145, 325) cells, (37, 37, 82) blocks/pair (2806450 coarse block tests)
blocks queued 2357, sub-blocks kept 8516, candidates 14845, contacts 14621, selected 38
| kernel | ms (synced) |
|---|---|
| finish_candidates | 0.878 |
| coarse_blocks | 0.336 |
| nw_min | 0.190 |
| nw_claim | 0.178 |
| fine_subblocks | 0.118 |
| cull_subblocks | 0.069 |
| stiff_force | 0.062 |
| sel_compact | 0.059 |
| sel_clear | 0.051 |
| stiff_write | 0.050 |
| stiff_kept_depth | 0.045 |
| _gather_poses | 0.045 |
| end_frame | 0.039 |
| stiff_clear | 0.036 |
| begin_frame | 0.035 |
| clear_pair_track | 0.032 |

## rj45: ours 0.236 ms per pass (graph), detect+select 0.228 ms
pairs 2; A grid (190, 494, 153) cells, (48, 124, 39) blocks/pair (464256 coarse block tests)
blocks queued 747, sub-blocks kept 1625, candidates 1005, contacts 99, selected 11
| kernel | ms (synced) |
|---|---|
| coarse_blocks | 0.128 |
| finish_candidates | 0.098 |
| nw_min | 0.061 |
| nw_claim | 0.060 |
| fine_subblocks | 0.057 |
| sel_compact | 0.055 |
| cull_subblocks | 0.049 |
| early_min | 0.042 |
| _gather_poses | 0.042 |
| sel_clear | 0.041 |
| early_claim | 0.037 |
| end_frame | 0.033 |
| begin_frame | 0.032 |
| clear_pair_track | 0.031 |
| early_clear | 0.031 |
| early_compact | 0.030 |
Downloading nut/bolt assets...
Assets downloaded to: /root/.cache/newton/2ffe0bb20dcb0be4_1fb8764099721604c4960b299f4719f8b3040887/assets/factory/mesh/factory_nut_bolt
  body = mj_bodies[body_mapping[parent]].add_body(**body_kwargs)

## nutbolt: ours 1.559 ms per pass (graph), detect+select 1.376 ms
pairs 20; A grid (144, 163, 88) cells, (36, 41, 22) blocks/pair (649440 coarse block tests)
blocks queued 31117, sub-blocks kept 113569, candidates 233350, contacts 9739, selected 1177
| kernel | ms (synced) |
|---|---|
| fine_subblocks | 0.970 |
| coarse_blocks | 0.237 |
| finish_candidates | 0.186 |
| cull_subblocks | 0.105 |
| early_min | 0.096 |
| nw_min | 0.078 |
| nw_claim | 0.077 |
| early_claim | 0.076 |
| sel_compact | 0.057 |
| _gather_poses | 0.043 |
| sel_clear | 0.042 |
| early_clear | 0.038 |
| end_frame | 0.036 |
| begin_frame | 0.032 |
| clear_pair_track | 0.032 |
| early_compact | 0.031 |
