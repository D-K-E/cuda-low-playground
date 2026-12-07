# 12-day plan: all 61 drills, CV-backed ones first

Days are numbered, not dated. "Day 3" is the third day you work on this,
whenever that is. Days 1-11 each cover one theme. Day 12 is review and a mock
call. The order front-loads what the interviewer is most likely to ask about
(your CV lines and the job description's core). If you stop early, what you've
done is still the most useful part.

## How a day runs (2-3 hours for the core, up to 4 with stretch)

| step | time | what |
|---|---|---|
| setup | 10 min | Open the notebook, run the setup cell (Drive mount, cd, pip). |
| warm-up | 15 min | Redo one **core** drill from an earlier day from memory: `make stubs N="NN"`, solve, `make NN`. (This resets that drill only. Pick one you finished.) Skip it on Day 1. |
| core | 1.5-2.5 h | The day's **core** drills, in order. These are the ones that must get done. |
| stretch | 0.5-1.5 h | The **stretch** drills, if there's time. Unfinished stretch drills go to the overflow list (below). |
| say it | ~3 min per drill | Read each finished drill's SAY IT out loud, then say it again **without** reading. Record yourself once a day. |
| numbers | 5 min | Copy the timings you just measured into "My numbers" in `README.md`. Quote only those numbers. |

### Where the times come from

The README's "min" column is **solving time only**. A realistic slot per drill
adds reading the header, building, running, a first failed attempt, and the
say-it step:

| kind of drill | realistic time per drill | notes |
|---|---|---|
| CUDA (`.cu`) | 1.75 × min + 8 min build/run + 3 min say-it = **28-46 min** | a 10-min drill ≈ 30 min, 15 ≈ 37, 20 ≈ 46; 58 builds against cuBLAS (+5) |
| Python with torch / GPU / installs | 1.5 × min + 10 + 3 = **28-58 min** | 25 and 35 compile a kernel (~1 min per run, +5); 39 exports and calibrates (+5); 60 installs TensorRT and builds two engines (+15) |
| numpy only | 1.5 × min + 5 + 3 = **23-38 min** | most of 27-32 and 41-54 |

Fixed cost per session: about 30 min (setup, warm-up, numbers). Days 1, 2 and
5 have extra talk-track work (listed per day). A drill where you need `make
sNN` and a rewrite adds about 15 min.

**Totals:** core days 1-11 ≈ 29 h, Day 12 ≈ 2.5-3 h, stretch ≈ 12 h. That's
**about 32 h for the core plan and 44 h for everything**. At 3 h a session,
the full set takes **15-16 sessions**: the 12 days cover the core plus
whatever overflow you get through.

Rules for every drill: about 15-20 minutes of solving on your own (the "min"
column). If you're still stuck, run `make sNN`, read the solution, close it,
and write yours again. Mark that drill **R** (repeat) in the tracker. R drills
become warm-ups on later days.

Colab notes: start each day with the setup cell. On Day 1, and after any
change to `drills/solutions`, also run `!make verify`. If Colab gives you no
GPU that day, see "Bad days" below.

## The days

| day | theme | core (must) | stretch | also do | core day | full day |
|---|---|---|---|---|---|---|
| 1 | Memory and warps | 01 coalescing, 03 warp_reduce, 05 occupancy | 02 transpose_smem | Colab setup, `make verify` (~15 min), read the talk track once (~20 min) | 2 h 50 | 3 h 25 |
| 2 | Launches, I/O, load balancing | 06 cuda_graph, 08 stream_load_balance, 09 atomic_work_queue | 07 pinned_overlap, 40 latency_percentiles | **Write your real load-balancing story** (talk track to-do 1, ~30 min): where, which jobs, how uneven, what it bought | 2 h 45 | 3 h 50 |
| 3 | GEMM and batch-1 layers | 11 register_blocked_gemm, 12 fused_epilogue, 13 gemv_batch1 | 10 tiled_gemm, 56 batch_latency_throughput | Know your % of cuBLAS (11) and of peak GB/s (13) | 2 h 20 | 3 h 35 |
| 4 | Precision and tensor cores | 15 online_softmax, 17 int8_dp4a, 18 wmma_tensor_core | 16 mixed_precision, 58 tensor_core_utilization | | 2 h 30 | 3 h 50 |
| 5 | Measuring and profiling | 59 ncu_profile, 24 ptx_and_shuffle_cost, 55 warp_divergence | 23 pointer_chase, 57 compensated_sum | **Say the Nsight workflow out loud** (talk track to-do 2, ~20 min), using your 59 numbers | 2 h 50 | 3 h 55 |
| 6 | Compact models: MLP and trees | 14 fused_tiny_mlp, 19 tree_ensemble, 61 lightgbm_to_gpu | 20 oblivious_trees | | 2 h 30 | 2 h 55 |
| 7 | State space models and Python bridges | 04 block_scan, 21 ssm_recurrence, 22 ssm_parallel_scan, 25 torch_custom_op | 26 triton_softmax | | 3 h | 3 h 40 |
| 8 | Graph passes and torch.fx | 28 dead_node_elimination, 31 fold_batchnorm, 32 pattern_fusion, 33 fx_fuse_conv_bn | 27 toposort, 29 constant_folding, 30 identity_and_pipeline, 34 fx_pattern_rewrite | Short drills (10 min to solve each), but 8 of them | 2 h 20 | 4 h |
| 9 | Deployment: ONNX, ORT, TensorRT | 35 fx_to_custom_kernel, 39 ort_static_int8, 60 tensorrt_engine | 36 onnx_dead_nodes, 37 onnx_layerwise_diff, 38 ort_optimizer | Start 60's cell first: the TensorRT install runs while you read. 36 backs a CV line, so it's the first stretch drill | 3 h 5 | 4 h 20 |
| 10 | Quantization | 47 quant_params, 48 quantize_dequantize, 49 per_channel_scales, 52 fixed_point_requant, 53 int8_linear | 50 calibration_basic, 51 calibration_entropy, 54 layer_sensitivity | 47-54 are numpy: they run anywhere, no GPU needed | 2 h 40 | 4 h 5 |
| 11 | Compiler passes, then overflow | 41 fusion_planner, 42 fusion_memory_traffic, 43 tensor_lifetimes | 44 arena_planner, 45 loop_schedule, 46 cache_model_autotune | After 41-43, work through the overflow list | 1 h 55 | 3 h 25 |
| 12 | Review and mock call | All R drills once more, timed (~1 h) | Whatever is left on the overflow list | Mock call (45 min) + listening back and redoing the two weakest answers (45 min) | 2 h 30-3 h | as time allows |

**core day** = fixed costs + core drills; **full day** adds the stretch
drills. Plan your calendar around the core-day column and treat stretch as a
bonus. If a day keeps running long, move its last core drill to the next
session, but don't drop the say-it step.

### Day 12 mock call (45 min, out loud, recorded)
1. 90-second opening from the talk track.
2. For each CV line in the talk track's table: 1 minute of story plus
mechanism. Name the drill and the number you measured.
3. One 30-second answer per job-description topic (compact NNs, trees, SSMs,
numerics, I/O, tensor cores/PTX, frameworks, profiling).
4. "Walk me through how you'd make this model faster": pick 13 → 56 → 06 → 14
and talk through the measurements.
5. Your questions for them.

Listen back, and redo the weakest two answers.

## Missed days

The plan bends; it doesn't slip day by day. Don't try to do two full days in
one sitting.

**Missed one day:** the next session does the **missed day's core** plus
**today's core**. Move both days' stretch drills to the overflow list. Skip
the warm-up that day.

**Missed two or three days in a row:** do one day's core per session as usual,
but merge Day 11 into Day 12. Run Day 11's core (41-43) in the first half of
Day 12 and the mock call in the second half. The overflow list is then
optional.

**Missed more than three days, or the interview was booked sooner than the
plan allows:** switch to the critical path below. Do it in order, core drills
only, and keep the "say it" step. Stop where the time runs out. That's fine,
because the order is by priority.

**Bad days:**
- *No Colab GPU today (quota, outage):* swap in a numpy day (Day 10, or the
  numpy half of Day 8 or 11). Those run on the Colab CPU runtime or locally
  (`make NN` with numpy installed). Do the GPU day when the GPU is back.
- *Only 45-60 minutes:* do the first core drill plus its say-it (one drill
  realistically takes 30-45 min). Leave the rest of the core for the next
  session (that counts as half a missed day).
- *A drill eats more than 60 minutes:* stop. Run `make sNN`, read the
  solution, mark it R, and move on. Finishing the day matters more than
  finishing that drill.

### Overflow list
Unfinished stretch drills go here, in the order they were skipped. They're worked off on Day
11 (after its core), on Day 12, and as warm-ups. They're nice to have: skipping some is fine.

### Critical path (when time is short)
1. CV lines: 03, 11, 12, 06, 08, 09, 24, 23, 02
2. Job-description core: 13, 56, 14, 19, 61, 21, 22, 55, 59
3. Precision: 15, 17, 18, 16
4. Graph level and deployment (CV lines too): 28, 31, 33, 35, 36, 39, 60

Steps 1-4 are 29 drills ≈ 20 h with fixed costs, i.e. about 7 sessions of 3 h.
5. Quantization: 47, 49, 52, 53
6. Everything else

## Tracker

Mark each drill **done**, **R** (needed the solution; repeat it later), or
**skip**. Note which day it was done on, for example `done d3`.

| day | drills | status |
|---|---|---|
| 1 | 01 03 05 · 02 | done |
| 2 | 06 08 09 · 07 40 | done (not checked) |
| 3 | 11 12 13 · 10 56 | done (not checked) |
| 4 | 15 17 18 · 16 58 | done 15 |
| 5 | 59 24 55 · 23 57 | |
| 6 | 14 19 61 · 20 | |
| 7 | 04 21 22 25 · 26 | |
| 8 | 28 31 32 33 · 27 29 30 34 | |
| 9 | 35 39 60 · 36 37 38 | |
| 10 | 47 48 49 52 53 · 50 51 54 | |
| 11 | 41 42 43 · 44 45 46 | |
| 12 | R drills, overflow, mock | |

(Before the dot: core. After it: stretch.)

Overflow: 

Talk-track to-dos: [ ] load-balancing story (day 2)   [ ] Nsight workflow out loud (day 5)   [ ] mock call recorded (day 12)
