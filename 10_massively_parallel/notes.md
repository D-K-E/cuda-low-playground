# Some notes on book

## Terms

- speed of light analysis: we compare the kernel's values against peak
  supported by hardware. For example, a kernel that accessed 12 GB during the
  entire duration of execution (let's say 4 ms) would have an average access
  rate of 12 GB / 4 ms, so 3000 GB/s (3 TB/s). If the peak access supported by
  hardware is 3500 GB/s, we take the kernel's value 3000 and divide it to
  hardware's peak 3500, and get 3000/3500, which is roughly 86%.

- roofline chart shows how efficient a kernel is by showing how close it is to
  hardware limits. X-axis represents the amount of work done per each loaded
  byte. Y-axis represents computational throughput. The lines represent the
  hardware limits in that chart. The meeting point of the lines show the
  computational intensity threshold (the ridge point, in flop/byte, like the
  20.0 flop/byte above), after which the
  programs are considered compute bound as opposed to memory bound. Lower
  computational intensity are prevented from achieving peak computational
  throughput by the memory bandwidth. A point in chart represent the kernel
  performance. The more close the point is to the intersection point of lines,
  the more close it is to peak computational throughput and consequently the
  more efficient it is.

- wave: is a group of thread blocks executing at the same time. The ratio of
  total number of thread blocks in a grid to the number that can execute
  simultaneously is number of waves

- occupancy: measures how many warps an SM can hold at once.
- memory-bound: means memory throughput is higher than compute throughput.

- Streaming Multiprocessor (SM)

## Architectural Remarks

On the software side we have:

- Threads
- Blocks where block dimension equals to the number of threads in that block
- Grids where grid dimension equals to the number of blocks in that grid

The underlying current that decides number of threads, blocks and grid is:
- Workload

Number of threads are usually determined by the piece of work. For example, we
may want to make sure that a thread computes one operation for each pixel of
an image, so that total number of threads = grid dimension * block dimension
equals to the size of the image. For example for an image of 640x480 we would
want grid dimension = number of blocks = 6400 and block dimension = number of
threads in a block = 48.

On the hardware side:

- streaming processor: these share control logic and memory resources.
- Streaming Multiprocessor (SM): which contains group of streaming processors
- GPU Processing Cluster (GPC): which contains group of SMs
- GPU: which contains GPCs

Threads in the same block are assigned to SM to be executed by streaming
processors. So the blocks are distributed among SMs.
Blocks that are in the same thread block cluster are assigned to a GPC. So the
thread block clusters are distributed among GPCs

Threads in the same block share assets using shared memory.
Blocks in the same cluster share assets using distributed shared memory.


## Tips and Tricks

- compute to global memory access ratio tells if it is compute bound or memory
  bound. Example:
```
C[i] = A[i] + B[i];
```
store(4byte) = load(4byte) fadd  load(4byte)

so total of 12 bytes of read-write access to global memory and 1 floating
point operation: 1 flop / 12 byte = 0.083 flop/byte. Assuming the hardware
limit is 20.0 flop/byte. Since 0.083 is smaller than 20.0, this would be a
memory bound operation.



- register spills to global memory.

- Accessing value from registers is way more energy efficient, so keeping
  values in registers is an efficiency gain. But registers are a per-SM budget:
  too many registers per thread means fewer resident threads (lower occupancy)
  and, past the limit, spills to global memory.

- tiled matmul kernel:
```cuda
template <int Tile>
__global__ void gemm_tiled_v3(const float *__restrict__ A,
                              const float *__restrict__ B,
                              float *__restrict__ C, int M, int N, int K) {
  // shape of the algorithm

  // divide K to tile phases
  constexpr int nb_rows_spanned_by_block = Tile;
  constexpr int nb_cols_spanned_by_block = Tile;
  constexpr int tile_stride = Tile + 1;
  __shared__ float ta[nb_rows_spanned_by_block * tile_stride];
  __shared__ float tb[nb_rows_spanned_by_block * tile_stride];

  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int bx = blockIdx.x;
  int by = blockIdx.y;

  int row = by * nb_rows_spanned_by_block;
  int col = bx * nb_cols_spanned_by_block;

  // iterate over each k phase
  int nb_phases = (K + Tile - 1) / Tile;

  auto block = cg::this_thread_block();
  float acc = 0.f;

  for (size_t i = 0; i < nb_phases; i++) {
    // load from A[M][K] to ta[ty][tx]
    int k = i * Tile;
    int r_a = row + ty;
    int c_a = k + tx;
    if (r_a < M && c_a < K) {
      ta[ty * tile_stride + tx] = A[r_a * K + c_a];
    } else {
      ta[ty * tile_stride + tx] = 0.f;
    }
    // load from B[K][N] to tb[ty][tx]
    int r_b = k + ty;
    int c_b = col + tx;
    if (r_b < K && c_b < N) {
      tb[ty * tile_stride + tx] = B[r_b * N + c_b];
    } else {
      tb[ty * tile_stride + tx] = 0.f;
    }
    // sync
    cg::sync(block);
    // iterate over ta and tb and accumulate the result
    for (size_t j = 0; j < Tile; j++) {
      int ta_r = ty;
      int ta_c = j;
      int tb_r = j;
      int tb_c = tx;
      acc += ta[ta_r * tile_stride + ta_c] * tb[tb_r * tile_stride + tb_c];
    }
    // sync
    cg::sync(block);
  }

  // store to C[M][N]
  int r_c = row + ty;
  int c_c = col + tx;
  if (r_c < M && c_c < N) {
    C[r_c * N + c_c] = acc;
  }
}
```

- the first sync is due to read-after-write: threads must wait until the data
  is written to correct place
- the second sync is due to write-after-read: threads must wait before
  overwriting a memory location (`ta[...] = ...` lines) until all relevant
  threads finished reading it (`acc += ...` line).

the first one is a true dependency. The second one is a false dependency. The
writing thread does not have any real dependency to the memory location yet it
waits.

Simple example for read-after-write:
```c++
auto x = 40;
auto y = x + 2;
```
`y` has read after write dependence to `x`.

Simple example for write-after-read:
```c++
auto x = 40;
auto y = x + 2;
x = 10;
```
write on `x` (`x = 10`) must happen after read on `x` (`auto y = x+2`)


- corner turning trick, this basically about multiplying row major matrix with
  a column major matrix. Two things `CMajMat[col * NbRows + row]` is how you
  access to cells, and one uses threadIdx.x to access row and Idx.y to access
  to col. See, `01_memory/gemm.cu`

- Bus, Bank, Channel of DDRAM: DDRAM allows access to a processor using a
  channel which connects to banks using a bus as in:
```text
     bus          bus          bus          bus
     | |          | |          | |          | |
  +--+--+      +--+--+      +--+--+      +--+--+
  |Bank |+     |Bank |+     |Bank |+     |Bank |+
  +--+--+      +--+--+      +--+--+      +--+--+
     | |          | |          | |          | |
  +--+--+      +--+--+      +--+--+      +--+--+
  |Bank |+     |Bank |+     |Bank |+     |Bank |+
  +--+--+      +--+--+      +--+--+      +--+--+
     | |          | |          | |          | |
     v ^          v ^          v ^          v ^
  +--+--+------+--+--+------+--+--+------+--+--+---+
  |  +-------+  +-------+  +-------+  +-------+  |
  |  |Chann.0|  |Chann.1|  |Chann.2|  |Chann.3|  |
  |  +-------+  +-------+  +-------+  +-------+  |
  |                      Processor               |
  +----------------------------------------------+
```
This is ability to access to multiple banks in a bus is necessary for hiding
memory access latency A bank can serve only for 1 access at the time. So, when
access to the same bank is requested simultaneously, we get a **bank
conflict** and are unable to hide the access latency.

Note: the DRAM banks above and the shared memory banks below are two different
mechanisms that happen to share the word "bank".

A bank in shared memory is 32 bits (4 bytes) long. This doesn't matter if one
says `__shared__ double []` or `int16` or something. If it is double each
element takes 2 banks, if it is `char`, multiple elements pack into a single
bank. The bank of an element in a list can be computed like: 
```
float a[3];
double b[3];
```
- `a[0] == bank 0`,`a[1] == bank 1`, `a[2] == bank 2`
- `b[0] == bank 0,1`, `b[1] == bank 2,3`, `b[2] == bank 4,5`

so `(sizeof(type) * index / 4) % 32` (multiply first, then divide by the 4-byte
bank width, otherwise types smaller than 4 bytes give 0).

- thread coarsening is needed when there is an overhead in parallelizing the
  work, for example due to insufficient hardware resources or similar. The
  term coarsening implies that instead of assigning 1 unit of output work to a
  thread, we assign multiple units of work to a thread. So some work gets
  executed in sequence.
  - several pitfalls:
  - too much coarsening can underutilize gpu resources, always make sure that
    the actual executing blocks are aligned with blocks that can be executed
    in parallel by the gpu.
  - each hardware has a different resource, coarsening factor needs to be
    tuned for each hardware and each dataset.
  - too many registers and too much shared memory hurts occupancy and harms
    performance.

- loop unrolling:
```
for (int i=0; i < 16; i++){
    foo(i);
}
```
can be expressed as:
```
for (int i=0; i < 16; i+=4){
    foo(i);
    foo(i+1);
    foo(i+2);
    foo(i+3);
}
```
or put it shortly:
```
#pragma unroll 4
for (int i=0; i < 16; i++){
    foo(i);
}
```
why would we want to do that ? 
Less branch instruction ( `i < 16` is branch instruction after all) and
enables compiler to do instruction scheduling, meaning that it can reorder
instructions to avoid stalling. Usually compiler does these so we don't
usually need to write explicit unroll pragmas.

- double buffering:
  - false dependencies like write-after-read, can be usually fixed by using
    more than one buffer. The wait for write to finish reading can be fixed by
    writing to one buffer and reading from another buffer. The structure goes
    like the following:

A loop that goes like this:
```
for(unsigned int i = 0; i < N; ++i) {
  ... = buffer[anotherThreadID];
  __syncthreads();
  buffer[myThreadID] = ...;
  __syncthreads();
}
```
current thread reads some value written by another thread, and assigns some
value at the same buffer by current thread.
The first sync is write-after-read, since the read of `...=buffer[...]` must
happen before any write happens by a thread.
The second sync is a read after write, since it signals that all threads must
finish writing before something else reads from them.

If each write happened to a separate location, we wouldn't need the first
sync, since we would be able to say `myThreadID` writes to a different
location than where we are reading from anyway, so we don't need to worry
about finishing reads before the writes. Adding a new buffer for each
iteration consume too much resources. So, we add one another buffer and swap
as in:
```
for(unsigned int i = 0; i < N; ++i) {
  ... = in_buffer[anotherThreadID];
  out_buffer[myThreadID] = ...;
  __syncthreads();
  swap(in_buffer, out_buffer);
}
```

- Optimization strategy selection goes like the following:

1. launch the profiler with the kernel
2. look at the roofline and find where the point sits:
  - near the bandwidth roof (memory bound): go to memory utilization
  - near the compute roof (compute bound): go to compute utilization, mostly
    fewer instructions (unrolling, less index math)
  - far below both roofs: the hardware is idle, usually occupancy, control
    divergence, or threads waiting on barriers. Go to compute utilization or
    synchronization latency.
3. pick from the checklist below (book Fig. 6.13), implement one optimization
4. Reiterate steps 1-3 until the point is close to the roof that applies to it
   (the bandwidth roof if it is left of the ridge point, the compute roof if
   it is right of it).

The checklist is organized by which aspect of performance an optimization
tries to improve (primary intent, some fit several):

- compute utilization (reduce idle cores):
  - tune occupancy: block count, registers, shared memory per SM must not limit
    resident threads. More threads hide pipeline latency and also memory
    latency, since enough memory requests in flight are needed to saturate
    bandwidth.
  - loop unrolling: fewer branches, more independent instructions to schedule,
    local array indices become constants so they can live in registers.
    Essential for register tiling after coarsening, and for compensating low
    occupancy.
  - reduce control divergence: make threads in a warp take the same path.
    Rearrange which threads get the work (use whole warps first), or rearrange
    the data layout so adjacent threads have similar workload.
- memory utilization:
  - coalesced global accesses: warp touches adjacent addresses in one cache
    line / DRAM burst. Irregular patterns: load coalesced into shared memory
    then do the irregular access there (corner turning), remap threads to
    data, or change the layout (transpose, array of structs to struct of
    arrays).
  - shared memory tiling: data reused within a block is moved from global
    memory once.
  - register tiling: data reused within a thread (or warp) is kept in
    registers, e.g. the accumulator, or one thread computing several outputs.
  - vector loads and stores (e.g. float4): fewer instructions per byte moved.
  - avoid shared memory bank conflicts: remap threads to data or pad the
    layout (`Tile + 1`).
  - privatization: update a private copy, commit to the public one at the end
    (histograms, filtering, graph traversal output lists).
- synchronization latency (less waiting at barriers):
  - warp-level primitives (`__shfl_*`): do the work at warp level first, then
    combine warp results at block level. No block barrier, no shared memory.
  - double buffering: separate read and write buffers remove the false
    write-after-read dependence, so that barrier can be dropped.
- general: thread coarsening. Its goal depends on context: reuse of loaded
  input to compute more outputs (stencil, matmul), fewer private copies to
  commit (histogram), less sync and divergence overhead (reduction, scan),
  less redundant parallel work (scan), better coalescing (filtering, sorting).
