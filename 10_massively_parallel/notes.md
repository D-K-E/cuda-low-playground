# Some notes on book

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

- speed of light analysis: we compare the kernel's values against peak
  supported by hardware. For example, a kernel that accessed 12 GB during the
  entire duration of execution (let's say 4 ms) would have an average access
  rate of 12/4ms, so 3 GB/s. If the peak access supported by hardware is 3.5
  GB/s, we take the kernel's value 3 and divide it to hardware's peak 3.5, and
  get 3/3.5, which is roughly 90%.

- roofline chart shows how efficient a kernel is by showing how close it is to
  hardware limits. X-axis represents the amount of work done per each loaded
  byte. Y-axis represents computational throughput. The lines represent the
  hardware limits in that chart. The meeting point of the lines show the
  computational intensity threshold, similar to 3.5 above, after which the
  programs are considered compute bound as opposed to memory bound. Lower
  computational intensity are prevented from achieving peak computational
  throughput by the memory bandwidth. A point in chart represent the kernel
  performance. The more close the point is to the intersection point of lines,
  the more close it is to peak computational throughput and consequently the
  more efficient it is.

- register spills to global memory.

- Accessing value from registers is way more energy efficient, so having large
  number of registers is an efficiency gain.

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
  if (row < M && col < N) {
    C[row * N + col] = acc;
  }
}
```

- the first sync is due to read-after-write: threads must wait until the data
  is written to correct place
- the second sync is due to write-after-read: threads must wait before
  overwriting a memory location until all relevant threads finished reading it

the first one is a true dependency. The second one is a false dependency. The
writing thread does not have any real dependency to the memory location yet it
waits.


- corner trick
