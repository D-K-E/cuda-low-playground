# Drills: 67 small exercises (01-26 CUDA, 27-54 graph compiler, deployment, quantization, 55-61 gaps, 62-67 fix-it)

**Short plan to 17 December: [PLAN.md](PLAN.md).** The longer 12-day plan over everything: [schedule.md](schedule.md).

Each drill asks for **one or two functions** (usually a kernel body) that show one idea. Every file
starts with:
- **WHY**: the idea, with the numbers or a short trace that make it concrete;
- **TASK**: the exact contract, close to pseudo-code;
- **SAY IT**: 2–3 sentences to say out loud in an interview.

`main()` checks the result against a CPU reference (or cuBLAS / PyTorch) and prints timings next to
the speed limit (peak GB/s, cuBLAS, a plain copy). The timings are what you talk about, so write
your numbers down (the table at the end).

## Layout

```
Makefile                      make NN / make sNN / make sass N=NN / make verify / make stubs
drills/NN_*.cu, NN_*.py       YOUR files: fill in the TODO
drills/solutions/NN_*         reference solutions (the stubs are generated from these)
drills/pylib/                 drillcheck.py (test runner for .py drills), ir.py (graph IR for 27-32)
drills/check.cuh              CHECK / CHECK_NEAR / report, CUDA_OK, time_ms, Dev<T> buffers
tools/gen_stubs.py            solutions -> stubs
tools/gen_notebook.py         drill headers -> colab/drills.ipynb
tools/run.sh, tools/verify.sh build + run one drill; kit self-test
colab/drills.ipynb            the Colab entry point
```

## Run

**Colab** (T4, `sm_75`): open `colab/drills.ipynb` (File → Upload notebook, or open it from GitHub),
Runtime → Change runtime type → **T4 GPU**, run the setup cell. It clones the repo into your
Google Drive, so your edits survive a disconnect. Edit `drills/NN_*.cu` in Colab's file browser
(double-click opens an editor; it saves as you type), then run that drill's cell (`!make NN`).

**Any machine with nvcc**:

```bash
make 07          # build + run YOUR drills/07_*.cu (arch from nvidia-smi; ARCH=sm_50 make 07 to force)
make s07         # the reference solution
make sass N=11   # SASS of your drill 11; make ptx N=11 for the PTX
make verify      # kit self-test: every solution passes, every fresh stub fails (your files untouched)
make stubs N="07 08"   # reset those drills from the solutions (OVERWRITES them)
```

- Edit the `TODO` in `drills/NN_*`, then `make NN` until it prints `all N checks passed`.
- Stuck for more than ~10 minutes? `make sNN`, read the solution, come back to it later.
- Drill 18 needs `sm_70+` (Tensor Cores); on the local Maxwell card it prints SKIPPED.
- 25 and 26 are Python (PyTorch, Triton); Colab has both installed.
- 27-54 are Python (`make NN` works the same). Most need only numpy. 33-35 need torch, and 35
  needs a GPU; 36-39 need `pip install onnx onnxruntime` (the notebook's setup cell does this).
  Without a package, a drill prints SKIPPED. Python drills check themselves with `test_*`
  functions (`drills/pylib/drillcheck.py`), and the graph drills share a tiny IR (`drills/pylib/ir.py`).
- 55-58 are CUDA (58 needs `sm_70+` and links cuBLAS). 59 runs `ncu` (and `nsys` if present) on a
  small program it compiles; its parser tests run anywhere, and the live part is skipped if the
  GPU counters are locked. 60 needs `pip install tensorrt` (its notebook cell does it), 61 needs
  lightgbm (preinstalled on Colab).
- 27-54 were ported from the edge-ml-prep kit (G01-G04, E01, C01-C03, Q01-Q03, Q05) and cut down to
  one idea each.

How these were checked before the first GPU run: the numpy drills (27-32, 40-54) and the ONNX
drills (36-38) were run locally: each solution passes and each stub fails. 33-35 and 39 (torch)
were only byte-compiled. Of 55-61: 61 (without the GPU part) and 59's parser tests were run locally,
55-58 were compile-checked (NVRTC device code for sm_75 and sm_50, g++ host syntax), and 60 was
only byte-compiled. For the CUDA drills there was no GPU on the authoring machine, so every
solution and every stub was compiled in two halves. Device code went through NVRTC for `sm_75`
and `sm_50`, and host code through g++ `-fsyntax-only` with a CUDA shim. The first real build
and run is `make verify` on Colab: run it once before you start.

## Drills

| # | drill | the one idea | backs (CV / job) | min (solving only; see schedule.md for realistic times) |
|---|---|---|---|---|
| | **Memory and warps** | | | |
| 01 | coalescing | `threadIdx.x` on the contiguous index; count sectors | memory hierarchy | 10 |
| 02 | transpose_smem | smem tile coalesces both sides; `[32][33]` kills bank conflicts | CV: transpose | 15 |
| 03 | warp_reduce | `__shfl_down_sync` in 5 steps, one atomic per block, determinism | CV: reductions, warp-level | 15 |
| 04 | block_scan | Hillis-Steele with `__shfl_up_sync`, then the warp totals | scan (needed by 22) | 15 |
| 05 | occupancy | blocks/SM = min(threads, regs, smem, cap); occupancy ≠ speed | occupancy | 15 |
| | **Latency, launches, I/O, load balancing** | | | |
| 06 | cuda_graph | capture 50 tiny launches, replay with one call | CV: CUDA graph launch bench | 10 |
| 07 | pinned_overlap | pinned memory + chunked H2D / compute / D2H over streams | I/O optimisation | 15 |
| 08 | stream_load_balance | the next job goes to whichever stream is free (event polling) | **CV: dynamic load balancing across streams** | 15 |
| 09 | atomic_work_queue | persistent warps pull rows from an `atomicAdd` counter | dynamic load balancing in a kernel | 15 |
| | **GEMM and layers** | | | |
| 10 | tiled_gemm | smem tiles: each load reused TILE times | CV: tiled kernels | 15 |
| 11 | register_blocked_gemm | 4×4 outputs per thread: ILP, % of cuBLAS | **CV: register-blocked GEMM** | 20 |
| 12 | fused_epilogue | bias + ReLU on the accumulator: 1 pass instead of 5 | **CV: fused bias/activation epilogues** | 10 |
| 13 | gemv_batch1 | batch 1 is GEMV, 0.5 FLOP/B: warp per row, float4, GB/s | low-latency inference | 15 |
| 14 | fused_tiny_mlp | whole 16→32→8 MLP in one kernel; `__constant__` broadcast | compact neural networks | 15 |
| | **Numerics and precision** | | | |
| 15 | online_softmax | running (max, sum) merge; no overflow; FlashAttention's core | numerical stability, fusion | 15 |
| 16 | mixed_precision | fp16 storage, fp32 accumulation; stagnation | precision trade-offs | 10 |
| 17 | int8_dp4a | per-channel int8, `__dp4a`, rescale once at the end | quantisation (CV) | 20 |
| 18 | wmma_tensor_core | one warp = one 16×16 tile, fp16 in, fp32 acc (`sm_70+`) | tensor cores | 15 |
| | **Tree models and state space models** | | | |
| 19 | tree_ensemble | flattened trees, thread per sample, feature-major input | tree models (LightGBM) | 15 |
| 20 | oblivious_trees | leaf index = D comparison bits: no branches, no pointers | model design vs hardware | 10 |
| 21 | ssm_recurrence | parallel over channels, time-major layout; decode = 1 step | state space models (Mamba) | 10 |
| 22 | ssm_parallel_scan | `(a1,b1)∘(a2,b2) = (a1a2, a2b1+b2)`, warp scan + replay | Mamba selective scan | 20 |
| | **Measuring and low level** | | | |
| 23 | pointer_chase | dependent loads over a random cycle: L1 / L2 / DRAM cycles | CV: memory-latency bench | 15 |
| 24 | ptx_and_shuffle_cost | inline PTX `%laneid`; SHFL vs FFMA latency; read SASS | CV: warp-shuffle bench, PTX | 15 |
| | **Python side** | | | |
| 25 | torch_custom_op | fused bias + GELU as a PyTorch op via `load_inline` | custom operators | 15 |
| 26 | triton_softmax | the softmax of 15 as a Triton block program | Triton | 15 |
| | **Graph passes (numpy IR)** | | | |
| 27 | toposort | Kahn's algorithm, stable order, cycle detection | graph compilers | 10 |
| 28 | dead_node_elimination | walk back from the outputs; drop the rest and unused weights | **CV: dead-node elimination** | 10 |
| 29 | constant_folding | evaluate all-constant nodes to a fixpoint | graph optimisation | 10 |
| 30 | identity_and_pipeline | bypass Identity; order of passes matters | graph optimisation | 10 |
| 31 | fold_batchnorm | BN = per-channel affine → fold into conv w, b | **CV: conv-BN fusion** | 10 |
| 32 | pattern_fusion | Conv→BN, Conv→ReLU only on single-consumer edges | operator fusion | 15 |
| | **torch.fx, ONNX, ONNX Runtime** | | | |
| 33 | fx_fuse_conv_bn | fx graph + `node.users` for the safety check | **CV: torch.fx rewrites** | 15 |
| 34 | fx_pattern_rewrite | `replace_pattern` (x·σ(x) → SiLU), retarget ops | graph rewriting | 10 |
| 35 | fx_to_custom_kernel | fx pass swaps add+GELU for drill 25's CUDA kernel (GPU) | **custom kernel in a real model** | 20 |
| 36 | onnx_dead_nodes | DCE on a ModelProto; checker must pass | **CV: ONNX graph surgery** | 15 |
| 37 | onnx_layerwise_diff | intermediates as outputs → first diverging layer | debugging int8 / TensorRT accuracy | 10 |
| 38 | ort_optimizer | what ORT fuses at basic/extended; read the optimised graph | know the runtime before writing kernels | 10 |
| 39 | ort_static_int8 | export (dynamic batch) → calibrate → QDQ int8 → agreement | PTQ deployment path | 20 |
| 40 | latency_percentiles | warm-up, per-call timing, p50/p99; eager vs CUDA graph | **low-latency measurement** | 10 |
| | **Compiler passes** | | | |
| 41 | fusion_planner | TVM-style op kinds → fusion groups | ML compilers | 20 |
| 42 | fusion_memory_traffic | bytes per fused kernel: 2055 B → 935 B | why fusion pays | 10 |
| 43 | tensor_lifetimes | peak activation memory = max alive at one step | memory planning | 10 |
| 44 | arena_planner | greedy-by-size offsets in one arena | runtime memory planning | 15 |
| 45 | loop_schedule | compute vs schedule: tiles and loop order | TVM / Triton schedules | 15 |
| 46 | cache_model_autotune | LRU miss count → pick the best schedule | autotuning | 15 |
| | **Quantization** | | | |
| 47 | quant_params | scale, zero-point; symmetric vs asymmetric | quantization (CV) | 10 |
| 48 | quantize_dequantize | Q/DQ, half-to-even, error ≤ scale/2 | QDQ graphs, QAT | 10 |
| 49 | per_channel_scales | one scale per output channel, free at run time | per-channel int8 (17) | 10 |
| 50 | calibration_basic | min-max vs percentile vs MSE | PTQ calibration | 10 |
| 51 | calibration_entropy | KL calibration (TensorRT's default) | TensorRT int8 | 20 |
| 52 | fixed_point_requant | M = m0·2^-(31+shift); integer-only epilogue | int8 kernels | 15 |
| 53 | int8_linear | int32 accumulate; fold z_x into the bias | int8 GEMM (17) | 15 |
| 54 | layer_sensitivity | quantize one layer at a time; mixed-precision plan | mixed precision | 10 |
| | **Closing the gaps** | | | |
| 55 | warp_divergence | a branch that splits a warp costs both paths; group work by kind | SIMT execution | 15 |
| 56 | batch_latency_throughput | batch B reuses each weight B times: latency flat, throughput ×B | latency/throughput trade-offs | 15 |
| 57 | compensated_sum | Kahan keeps the bits a long fp32 sum drops | numerical methods, stability | 10 |
| 58 | tensor_core_utilization | 2×2 fragments per warp; % of cuBLAS fp16 | tensor-core utilization | 20 |
| 59 | ncu_profile | Nsight Compute counters: GB/s, sectors/request, lanes/instruction | **profile and benchmark** | 20 |
| 60 | tensorrt_engine | ONNX → fp32/fp16 engine, dynamic batch, fused layers, latency | TensorRT | 20 |
| 61 | lightgbm_to_gpu | real LightGBM dump → flat arrays, exact match, then GPU | tree models (LightGBM) | 20 |
| | **Fix it: working but slow code. No recipe: floor, guess, change, measure. Hints at the bottom of each file** | | | |
| 62 | fix_row_stats | per-row mean/max; ≥2x | "optimize this kernel" | 45 |
| 63 | fix_total_sum | sum of 2^24 floats; ≥10x | "why is this so slow" | 45 |
| 64 | fix_sync_in_loop | time-stepping loop that syncs every step; ≥2x | host-side latency | 30 |
| 65 | fix_transpose | naive transpose; ≥1.5x, vs a plain copy | the classic | 45 |
| 66 | fix_fuse_elementwise | refactor 3 kernels + temporaries into 1; ≥2.5x | refactoring + fusion | 30 |
| 67 | fix_rolling_zscore (Python, CPU) | loop-heavy function; ≥20x, same results | "optimize this function" | 30 |

**Order for an interview with little time:** first the drills behind CV lines (03, 02, 11, 12, 06,
08, 09, 23, 24), then the job-specific ones (13, 14, 19, 20, 21, 22), then numerics (15, 16, 17, 18),
then the rest. On the compiler/deployment side: 28, 31, 33, 35, 36, 39, 40, then quantization 47-53.

## My numbers (fill in from the runs; these are what you quote)

| GPU | drill | measured | vs limit |
|---|---|---|---|
| T4 | 01 coalesced copy | GB/s | % of peak |
| T4 | 02 tiled transpose | GB/s | % of copy |
| T4 | 06 50 kernels: stream vs graph | us / us | ×  |
| T4 | 08 static vs dynamic streams | ms / ms | × |
| T4 | 09 static split vs atomic queue | ms / ms | × |
| T4 | 11 register-blocked SGEMM 2048³ | GFLOP/s | % of cuBLAS |
| T4 | 13 GEMV 4096² fp32 | GB/s | % of peak |
| T4 | 17 int8 vs fp32 GEMV | ms / ms | × |
| T4 | 23 latency L1 / L2 / DRAM | cycles | |
| T4 | 24 SHFL / FFMA latency | cycles | |
| T4 | 35 head with fused bias+GELU | ms / ms | × |
| T4 | 40 batch-1 MLP p50 / p99: eager vs CUDA graph | us / us | × |
| CPU | 39 int8 vs fp32 file size, agreement | KB / KB | top-1 |
| T4 | 55 divergent vs grouped | ms / ms | × |
| T4 | 56 batch 1 → 32: latency, requests/ms | ms / ms | knee at B = |
| T4 | 58 WMMA 1x1 / 2x2 vs cuBLAS fp16 4096³ | GFLOP/s | % of cuBLAS |
| T4 | 59 strided vs coalesced: sectors/request, lanes/inst | | |
| T4 | 60 batch 1: torch vs TensorRT fp32 / fp16 | us / us / us | × |
