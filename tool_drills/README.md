# tool_drills: use the tools directly

Everything here is a **copy**; the originals are untouched. Nothing was compiled or run when this
was written (no `nvcc`/GPU available), so expect small fixes on first build, and if a metric or
section name errors, list the real ones with `ncu --query-metrics` / `ncu --list-sections`.

Run everything from this folder. Set your arch once (T4 = `sm_75`):

```bash
nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader     # e.g. 7.5 -> sm_75
export ARCH=sm_75
mkdir -p build
```

## Build

```bash
nvcc -O3 -std=c++17 -lineinfo -arch=$ARCH -Icommon -Idrills bugs/01_it_passes.cu -o build/01
nvcc -O3 -std=c++17 -lineinfo -arch=$ARCH -Icommon -Idrills drills/10_tiled_gemm.cu -o build/10 -lcublas
```
`-lineinfo` is what lets Nsight Compute show your source lines next to the SASS. Use `-G -g -O0`
instead of `-O3` only for `cuda-gdb` (it changes the code; never profile that build).

## compute-sanitizer: correctness (works on Colab, no counter access needed)

```bash
compute-sanitizer --tool memcheck --leak-check full ./build/01   # out-of-bounds, misaligned, leaks
compute-sanitizer --tool racecheck ./build/02                    # shared-memory hazards (missing __syncthreads)
compute-sanitizer --tool initcheck ./build/03                    # reads of memory nobody wrote
compute-sanitizer --tool synccheck ./build/XX                    # barriers reached by some threads only
```
Read the first error: it gives the kernel, the thread/block, the address and (with `-lineinfo`) the line.

## Nsight Compute (`ncu`): why is ONE kernel slow (needs counters; may be locked on Colab)

```bash
ncu -c 1 ./build/04                                                  # default sections, first launch only
ncu --set full --import-source yes -c 1 -o build/04 -f ./build/04    # everything, to a report
ncu --import build/04.ncu-rep --page details                         # print it in the terminal
# the .ncu-rep opens in the Nsight Compute GUI (download it): roofline chart, source/SASS view

# coalescing: sectors per request (4 = a warp reads 128 contiguous bytes, 32 = worst case)
ncu -c 1 --section SpeedOfLight --section MemoryWorkloadAnalysis --section MemoryWorkloadAnalysis_Tables \
    --metrics l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum,dram__bytes_read.sum,dram__bytes_write.sum ./build/04

# shared-memory bank conflicts
ncu -c 1 --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,l1tex__data_pipe_lsu_wavefronts_mem_shared.sum ./build/05

# occupancy (theoretical vs achieved, and the limiting resource), warp stall reasons
ncu -c 1 --section LaunchStats --section Occupancy --section WarpStateStats ./build/06

# divergence: active lanes per warp instruction (32 = none; ~16 = half masked)
ncu -c 1 --section SourceCounters --metrics smsp__thread_inst_executed_per_inst_executed.ratio,sm__warps_active.avg.pct_of_peak_sustained_active ./build/XX

# roofline sections only
ncu -c 1 --section SpeedOfLight --section SpeedOfLight_RooflineChart -o build/roof -f ./build/XX
```
The programs time themselves with many launches; `-c 1` profiles only the first. `REPS=1 ./build/04`
shortens the ones that use `common/bench.cuh`. If `ncu` says `ERR_NVGPUCTRPERM`, counters are
locked: use the other tools.

## Nsight Systems (`nsys`): the whole program's timeline

```bash
nsys profile --stats=true --trace=cuda,nvtx,osrt -o build/run -f true ./build/XX
nsys stats build/run.nsys-rep            # summary tables again, without re-running
```
Look for: gaps between kernels (launch-bound), copies that do not overlap compute, kernels that
serialise on one stream, CPU time between launches. Open the `.nsys-rep` in the Nsight Systems GUI
for the picture.

## What the compiler produced (no GPU needed)

```bash
nvcc -O3 -std=c++17 -arch=$ARCH -Icommon -Idrills -ptx   drills/24_ptx_and_shuffle_cost.cu -o build/24.ptx
nvcc -O3 -std=c++17 -arch=$ARCH -Icommon -Idrills -cubin drills/24_ptx_and_shuffle_cost.cu -o build/24.cubin
cuobjdump -sass build/24.cubin | less        # SASS: grep for LDG.E.128, LDS, FFMA, SHFL, HMMA, BAR
nvdisasm -g build/24.cubin                   # same, with source line info
nvcc -O3 -std=c++17 -arch=$ARCH -Icommon -Idrills --resource-usage -cubin bugs/06_few_warps.cu -o build/06.cubin
nvcc -O3 -std=c++17 -arch=$ARCH -Icommon -Idrills -Xptxas -v,-warn-spills -cubin FILE.cu -o build/x.cubin
```
`--resource-usage` / `-Xptxas -v` print registers, shared memory and spills per kernel: the inputs to
an occupancy calculation.

**Hopper without a Hopper GPU** (read only, you cannot run the result):
```bash
nvcc -O3 -std=c++17 -arch=sm_90a -Icommon -Idrills -cubin FILE.cu -o build/x90.cubin && cuobjdump -sass build/x90.cubin
```

## cuda-gdb

```bash
nvcc -G -g -O0 -std=c++17 -arch=$ARCH -Icommon bugs/01_it_passes.cu -o build/01_dbg
cuda-gdb ./build/01_dbg
# (cuda-gdb) break saxpy      run      info cuda kernels      info cuda threads
# (cuda-gdb) cuda thread (255,0,0)      print i      cuda block 3      next
```

## Numerics experiments

```bash
nvcc -O3 -std=c++17 -arch=$ARCH -Icommon -Idrills --fmad=false   drills/57_compensated_sum.cu -o build/57a
nvcc -O3 -std=c++17 -arch=$ARCH -Icommon -Idrills -use_fast_math drills/57_compensated_sum.cu -o build/57b
```
Run both and compare the error against the default build.

## Python drills

```bash
PYTHONPATH=drills/pylib python3 drills/59_ncu_profile.py   # drives ncu itself and parses its CSV
PYTHONPATH=drills/pylib python3 drills/67_fix_rolling_zscore.py
python3 -m cProfile -s cumtime drills/67_fix_rolling_zscore.py | head -20
```

---

## 1. Easy problems (`bugs/`): run the program first, then the tool

Spoilers (causes and fixes) are in `bugs/ANSWERS.md`. Build each with
`nvcc -O3 -std=c++17 -lineinfo -arch=$ARCH -Icommon bugs/0N_name.cu -o build/0N`.

| file | symptom | tool command |
|---|---|---|
| `01_it_passes.cu` | prints PASS | `compute-sanitizer --tool memcheck ./build/01` |
| `02_sometimes_wrong.cu` | PASS or FAIL per run | `compute-sanitizer --tool racecheck ./build/02` |
| `03_garbage_sum.cu` | right only if leftover shared memory is zero | `compute-sanitizer --tool initcheck ./build/03` |
| `04_slow_copy.cu` | correct, far below peak GB/s | the coalescing `ncu` command above |
| `05_slow_tile.cu` | coalesced, still slow | the bank-conflict `ncu` command above |
| `06_few_warps.cu` | correct, SMs mostly idle | `--resource-usage` build, then the occupancy `ncu` command |

For each: symptom, the tool's evidence, cause, fix, number before/after. That is the shape of a
short interview answer.

## 2. Fix-it drills (`drills/62..67`, the starting code is the slow version)

| drill | find the problem with |
|---|---|
| `62_fix_row_stats` | `ncu` sectors/request on the loads; GB/s against the printed peak |
| `63_fix_total_sum` | `ncu` DRAM throughput, warp-state stalls and launch shape: one slow kernel, find why |
| `64_fix_sync_in_loop` | `nsys`: tiny kernels with gaps; the gaps close after the fix |
| `65_fix_transpose` | `ncu` sectors/request first, then bank conflicts after tiling |
| `66_fix_fuse_elementwise` | `nsys` kernel count; `ncu` DRAM bytes per kernel, 3 kernels vs 1 |
| `67_fix_rolling_zscore.py` | `cProfile`, then vectorise and keep the test green |

Reference solutions: `../drills/solutions/`.

## 3. Working programs to point a tool at (`drills/`, copied from the solutions so they run)

To practise *writing* them use the originals in `../drills/`.

| drill | tool | what to look for |
|---|---|---|
| `01_coalescing` | `ncu` coalescing command | `scale_bad` ~32 sectors/request, `scale_good` ~4 |
| `02_transpose_smem` | `ncu` bank-conflict command | its header contrasts `tile[32][32]` with `tile[32][33]` |
| `05_occupancy` | `--resource-usage` + occupancy `ncu` | does your hand-computed occupancy match? which limit binds? |
| `06_cuda_graph` | `nsys` | launch overhead per kernel with and without the graph |
| `07_pinned_overlap` | `nsys` | pageable vs pinned copies, copy/compute overlap |
| `08_stream_load_balance` | `nsys` | streams side by side, idle tails |
| `10_tiled_gemm` | roofline `ncu`, `cuobjdump -sass` | position relative to cuBLAS; LDS vs LDG counts |
| `11_register_blocked_gemm` | SASS, `-Xptxas -v`, occupancy `ncu` | FFMA per LDS; registers vs occupancy; spills |
| `24_ptx_and_shuffle_cost` | `-ptx`, SASS | `SHFL` vs `FFMA`; which PTX became which SASS |
| `55_warp_divergence` | divergence `ncu` | lanes per instruction ~16 vs ~32 |
| `56_batch_latency_throughput` | `nsys` | latency vs throughput as the batch grows |
| `57_compensated_sum` | `--fmad=false`, `-use_fast_math` | does the error change? |
| `58_tensor_core_utilization` | SASS, full `ncu` | `cuobjdump -sass ... \| grep HMMA`; tensor-pipe utilisation |
| `59_ncu_profile.py` | run it | it drives `ncu` and parses the CSV |
| `60_tensorrt_engine.py` | run it (`pip install tensorrt`) | engine build; per-layer view with `trtexec` |
| `25_torch_custom_op.py` | `torch.profiler` | wrap the call in `torch.profiler.profile()` and read the op table |
| `26_triton_softmax.py` | Triton's cache `~/.triton/cache` | the `.ttir`, `.ptx`, `.cubin` of your kernel |

## 4. Programs from other folders (`programs/`)

Only programs that are believed to build are copied: `devinfo`, `chase`, `launch`, `ex06`,
`exercises`. Point `compute-sanitizer`, `nsys` and `ncu` at them; for example
`cuobjdump -sass` on `ex06`, and grep for the 16-byte `LDG.E.128` loads of the `float4` kernel.
The larger programs (`01_memory/{gemm,reduce,transpose}.cu`, `10_massively_parallel/ch07/conv.cu`,
`ch08/stencil.cu`, `ch09/histogram.cu`) are not copied: they are your working files, and a copy
would drift. They now have test harnesses and should build (never compiled yet); build them from
their own folders, for example
`nvcc -O3 -std=c++17 -lineinfo -arch=$ARCH ../01_memory/transpose.cu -o build/transpose`, then run
`compute-sanitizer --tool racecheck` / `initcheck` / `memcheck` on them: the halo, the barriers and
the shared bins are exactly what those tools check.

## Not here yet

No thread-block-cluster / distributed-shared-memory / TMA example. Without an H100 the first step
is the `sm_90a` compile above on any file, to read what it generates.
