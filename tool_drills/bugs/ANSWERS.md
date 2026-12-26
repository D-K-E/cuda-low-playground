# Answers (spoilers: try the tool first)

| # | Tool | What it reports | Cause | Fix |
|---|---|---|---|---|
| 01 | compute-sanitizer memcheck | invalid `__global__` read/write of size 4, threads with `i >= 1000`, in `saxpy` | 4 blocks x 256 = 1024 threads for n = 1000, no bounds guard. `cudaMalloc` rounds allocations up, so the 24 extra writes landed in padding and the result looked right. | `if (i < n)` |
| 02 | compute-sanitizer racecheck | shared-memory hazard (RAW) between the write `s[threadIdx.x] = ...` and the read `s[B-1-threadIdx.x]` from another warp | thread t reads the cell written by thread B-1-t, which can be in another warp that has not written it yet | `__syncthreads();` between the write and the read |
| 03 | compute-sanitizer initcheck | "Uninitialized __shared__ memory read" at `warp_sums[lane]` | 256 threads = 8 warps, so only `warp_sums[0..7]` were written; lanes 8..31 of warp 0 read leftovers | `float s = lane < blockDim.x / 32 ? warp_sums[lane] : 0.f;` |
| 04 | ncu memory workload (sectors/request) | sectors/request near 32 on the load and store; DRAM throughput far below peak | `threadIdx.x` indexes the row, so a warp's 32 lanes touch 32 different rows (stride C floats) | make `threadIdx.x` the column (`c`) and `threadIdx.y`/`blockIdx.y` the row; swap the grid dims to match |
| 05 | ncu bank-conflict metrics | many shared-load bank conflicts (about 32-way on `t[threadIdx.x][threadIdx.y]`) | a warp reads one column of a 32 x 32 float tile, so all 32 lanes hit the same bank | `__shared__ float t[32][33];` |
| 06 | `--resource-usage` + ncu Occupancy section | 48 KB static shared memory per block; theoretical occupancy is limited by shared memory (1 block of 4 warps per SM on a 64 KB SM) | the scratch array is 12 K floats but only `B` = 128 are used | `__shared__ float scratch[B];` |
