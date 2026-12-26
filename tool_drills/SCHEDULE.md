# How to go through these drills

About 4 sessions. The per-drill routine matters more than the order. Commands for every tool are in
[README.md](README.md); causes and fixes for `bugs/` are in `bugs/ANSWERS.md` (read them last).

## Per-drill routine (10 to 20 minutes each)

1. **Predict first.** Write down what you expect: which limit binds (bandwidth, latency,
   occupancy, bank conflicts, launch gaps) and a rough number.
2. **Run it plain** and note the time and GB/s.
3. **Run one tool** from the README and find the evidence. Copy the one or two numbers that
   matter, not the whole report.
4. **Change one thing**, re-run the same tool, and compare the numbers.
5. **Say it out loud** in three sentences: symptom, evidence, cause and fix, with before/after.
   That is your interview answer.

Keep a notes file with one line per drill: `tool -> number -> cause -> fix -> speedup`. It is also
what you skim the night before.

## Order

**Session 1: setup and correctness tools** (these work even on Colab, where `ncu` may be locked)
- Run `nvidia-smi` and `programs/devinfo.cu`, then check which tools work: `compute-sanitizer`,
  `ncu`, `nsys`, `cuobjdump`. Write the working set at the top of your notes.
- `bugs/01`, `02`, `03` with `compute-sanitizer` (`memcheck`, `racecheck`, `initcheck`). Read each
  report before looking at `ANSWERS.md`.

**Session 2: Nsight Compute on single kernels** (if counters are locked, read SASS and use
`--resource-usage` instead)
- `bugs/04` (coalescing), `05` (bank conflicts), `06` (occupancy).
- Drills `01_coalescing`, `02_transpose_smem`, `05_occupancy`, `55_warp_divergence`. Each is a
  before/after pair with a named metric.

**Session 3: Nsight Systems and the fix-it drills**
- `64_fix_sync_in_loop` and `66_fix_fuse_elementwise` with `nsys` (timeline gaps).
- `62`, `63`, `65`: floor first (bytes / peak GB/s), then your guess, then one change.
- `06_cuda_graph`, `07_pinned_overlap`: read the timeline for launch overhead and copy/compute
  overlap.

**Session 4: machine code and your own files**
- `24_ptx_and_shuffle_cost` and `11_register_blocked_gemm`: read the PTX and SASS (`SHFL`, `FFMA`,
  `LDS`). Also read `programs/ex06.cu`'s SASS for the 16-byte loads.
- Build `histogram`, `stencil` and `conv` from your own folders. Run `compute-sanitizer` on them,
  then `ncu` on the tiled versions.
- Do the `sm_90a` compile on any kernel (see the README) and skim the SASS differences.

## What to skip or defer

- `57`, `58`, `59`, `60`, `25`, `26` are optional unless the job interest is numerics, tensor
  cores, TensorRT or Triton. For this job description, 57 (numerics) and 58 (tensor cores) are
  worth one pass each.
- There are no cluster or TMA examples yet. Reading `sm_90a` output is enough for exposure.

## Things that will trip you up

- Nothing here has been compiled, so expect to fix small build errors on first build. A failing
  build is not a failed drill.
- Don't profile `-G` builds, and don't compare timings from different machines.
- `ncu` slows each launch, so use `-c 1` and `REPS=1`.

## Interview framing

For the 30-minute call, pick three of your own results and rehearse each in two minutes: the
problem, the tool's evidence, the change, the number. The histogram ladder, the stencil bugs found
by `racecheck`, and `bugs/04` are good candidates. Mention that you checked against a CPU
reference, since that fits the job's numerics and correctness emphasis.

## Notebook

[practice.ipynb](practice.ipynb) walks through the same routine in Colab: for each drill, one cell
each for predict, build and run plain, the tool, the change (rebuild as `..._after`), and
`record(...)`, which appends to `notes.md`. It uses the raw commands from the README. The repo
must be pushed to GitHub for the notebook's `git clone` / `git pull` to find `tool_drills/`.
