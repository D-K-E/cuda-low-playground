// 02 Transpose through shared memory: coalesce BOTH sides, pad away bank
// conflicts
// ---------------------------------------------------------------------------
// WHY: out[c][r] = in[r][c]. A naive kernel can coalesce the read or the write,
// never both (drill 01). Fix: a block loads a 32x32 tile with coalesced reads
// into SHARED memory, then writes it out transposed with coalesced writes. The
// transposed read from shared memory is a COLUMN of the tile, and that is where
// bank conflicts come from:
//     32 banks, 4 bytes wide, bank = (word address) % 32
//     tile[32][32]: column j = words j, 32+j, 64+j ... -> all in bank j ->
//     32-way conflict tile[32][33]: column j = words j, 33+j, 66+j ... -> banks
//     j, j+1, j+2 ... -> no conflict
// One padding float per row turns 32 serial accesses into 1.
// Block (32, 8): each thread copies 4 rows of the tile (rows ty, ty+8, ty+16,
// ty+24).
//
// TASK: transpose_tiled(in, out, R, C): in is R x C, out is C x R, row-major.
//   __shared__ float tile[32][33];
//   x = blockIdx.x*32 + tx, y = blockIdx.y*32 + ty;
//   for j in 0,8,16,24: if (x < C && y+j < R) tile[ty+j][tx] = in[(y+j)*C + x];
//   __syncthreads();
//   x = blockIdx.y*32 + tx, y = blockIdx.x*32 + ty;           (swap the BLOCK
//   indices) for j in 0,8,16,24: if (x < R && y+j < C) out[(y+j)*R + x] =
//   tile[tx][ty+j];
// SAY IT: "I stage a 32 by 32 tile in shared memory so both the global read and
// the global write are coalesced, and pad each row to 33 floats so reading a
// column hits 32 different banks. I measure it as a fraction of a plain copy's
// bandwidth."
#include "check.cuh"

constexpr int TILE = 32, ROWS = 8;

// Given: reads coalesced, writes strided by R.
__global__ void transpose_naive(const float *in, float *out, int R, int C) {
  int c = blockIdx.x * TILE + threadIdx.x;
  int r = blockIdx.y * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += ROWS)
    if (c < C && r + j < R)
      out[c * R + (r + j)] = in[(r + j) * C + c];
}

// Given: the speed limit, a plain tiled copy with the same launch shape.
__global__ void copy_tiled(const float *in, float *out, int R, int C) {
  int c = blockIdx.x * TILE + threadIdx.x;
  int r = blockIdx.y * TILE + threadIdx.y;
  for (int j = 0; j < TILE; j += ROWS)
    if (c < C && r + j < R)
      out[(r + j) * C + c] = in[(r + j) * C + c];
}

__global__ void transpose_tiled_eq_tile(const float *in, float *out, int R,
                                        int C) {
  // speed up comes up from global coalesced access
  __shared__ float tile[TILE * (TILE + 1)];
  //
  constexpr int cols_spanned_by_block = TILE;
  constexpr int rows_spanned_by_block = TILE;
  int block_id_x = blockIdx.x * cols_spanned_by_block;
  int block_id_y = blockIdx.y * rows_spanned_by_block;
  int in_c = block_id_x + threadIdx.x; // threadidx.x walks columns
  int in_r = block_id_y + threadIdx.y; // threadidx.y walks rows
  int tile_c = threadIdx.x % TILE;
  int tile_r = threadIdx.y % TILE;

  // shape of the algorithm
  // read coalesced from global and store into tiled
  if (in_c < C && in_r < R) {
    tile[tile_r * (TILE + 1) + tile_c] = in[in_r * C + in_c];
  }
  // sync
  __syncthreads();
  // write coalesced using values in tiled
  // since all threads in the block has written to tile this is fine
  int out_c = block_id_y + threadIdx.x;
  int out_r = block_id_x + threadIdx.y;
  tile_c = threadIdx.y % TILE;
  tile_r = threadIdx.x % TILE;
  if (out_c < R && out_r < C) {
    out[out_r * R + out_c] = tile[tile_r * (TILE + 1) + tile_c];
  }
}

__global__ void transpose_tiled(const float *in, float *out, int R, int C) {
  constexpr int nb_cols_spanned_by_each_block = TILE;
  constexpr int nb_rows_spanned_by_each_block = TILE;
  int block_col = blockIdx.x * nb_cols_spanned_by_each_block;
  int block_row = blockIdx.y * nb_rows_spanned_by_each_block;

  constexpr int TILE_COLS = nb_cols_spanned_by_each_block + 1;

  __shared__ float tile[nb_rows_spanned_by_each_block * TILE_COLS];

  // coalesced read from global into tile

  // the for loop works here because block spans more data than its thread
  // arrangement, the i+=blockDim.y enables us to mirror the thread behaviour
  // of this block in parts of the data region that is not directly covered by
  // the thread index. This assumes
  // nb_rows_spanned_by_each_block % blockDim.y == 0
  for (size_t i = 0; i < nb_rows_spanned_by_each_block; i += blockDim.y) {
    int tile_r = threadIdx.y + i;
    int tile_c = threadIdx.x;
    int in_r = block_row + tile_r;
    int in_c = block_col + tile_c;
    if (in_r < R && in_c < C) {
      tile[tile_r * TILE_COLS + tile_c] = in[in_r * C + in_c];
    }
  }
  // sync
  __syncthreads();
  // coalesced write into out from tile

  // the row indices from previous loop became col indices
  for (size_t i = 0; i < nb_rows_spanned_by_each_block; i += blockDim.y) {
    // tile rows are columns now
    int tile_c = threadIdx.y + i;
    int tile_r = threadIdx.x;
    float tile_value = tile[tile_r * TILE_COLS + tile_c];
    // number of spanned rows spanned by the tile correspond to columns now
    int out_c = block_row + tile_r; // increases with threadIdx.x
    int out_r = block_col + tile_c; // increases with threadIdx.y
    if (out_r < C && out_c < R) {
      out[out_r * R + out_c] = tile_value;
    }
  }
}

int main() {
  auto grid_for = [](int R, int C) {
    return dim3(ceil_div(C, TILE), ceil_div(R, TILE));
  };
  dim3 block(TILE, ROWS);
  { // ragged edges: 70 x 45 is not a multiple of 32 in either direction
    int R = 70, C = 45;
    auto h = random_vec(size_t(R) * C, 3);
    Dev<float> in(h), out(h.size());
    out.zero();
    transpose_tiled<<<grid_for(R, C), block>>>(in.p, out.p, R, C);
    CUDA_OK(cudaGetLastError());
    auto got = out.down();
    bool ok = true;
    for (int r = 0; r < R; ++r)
      for (int c = 0; c < C; ++c)
        ok &= got[c * R + r] == h[r * C + c];
    CHECK(ok, "70 x 45: out[c][r] == in[r][c] for every element");
  }
  {
    int R = 4096, C = 4096;
    auto h = random_vec(size_t(R) * C, 4);
    Dev<float> in(h), out(h.size());
    double bytes = 2.0 * R * C * sizeof(float);
    float tc = time_ms(
        [&] { copy_tiled<<<grid_for(R, C), block>>>(in.p, out.p, R, C); });
    float tn = time_ms(
        [&] { transpose_naive<<<grid_for(R, C), block>>>(in.p, out.p, R, C); });
    float tt = time_ms(
        [&] { transpose_tiled<<<grid_for(R, C), block>>>(in.p, out.p, R, C); });
    CUDA_OK(cudaGetLastError());
    auto got = out.down();
    CHECK(got[size_t(7) * R + 4000] == h[size_t(4000) * C + 7],
          "4096^2: out[7][4000] == in[4000][7]");
    std::printf("  copy (speed limit) %7.3f ms  %6.1f GB/s\n", tc,
                bytes / tc / 1e6);
    std::printf("  naive transpose    %7.3f ms  %6.1f GB/s\n", tn,
                bytes / tn / 1e6);
    std::printf("  tiled + padding    %7.3f ms  %6.1f GB/s  (%.0f%% of copy)\n",
                tt, bytes / tt / 1e6, 100 * tc / tt);
    std::printf(
        "  try it: change TILE + 1 to TILE and run again (bank conflicts)\n");
  }
  return report("02_transpose_smem");
}
