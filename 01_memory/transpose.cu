// transpose: naive vs shared-memory tiled (padded) versions, checked against a CPU transpose
// on ragged shapes, then timed. Usage: ./transpose   (REPS=n sets the timed launches)
#include "../common/bench.cuh"
#include <cooperative_groups.h>
#include <cstdlib>
#include <vector>

namespace cg = cooperative_groups;

__global__ void transpose_naive(const float *in, float *out, int width,
                                int height) {
  // assuming grid size matches the matrix size
  // in: n x m
  // out: m x n

  // x coordinate accessible by current thread
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  // y coordinate accessible by current thread
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  //
  // in idx
  if (x < width && y < height) {
    int in_idx = y * width + x;
    int out_idx = x * height + y;
    out[out_idx] = in[in_idx];
  }
}

template <size_t Tile>
__global__ void transpose_shared(const float *__restrict__ in,
                                 float *__restrict__ out, int width,
                                 int height) {
  // shape of the algorithm

  // find block start
  constexpr int nb_cols_spanned_by_block = Tile;
  constexpr int nb_rows_spanned_by_block = Tile;
  int block_start_row = blockIdx.y * nb_rows_spanned_by_block;
  int block_start_col = blockIdx.x * nb_cols_spanned_by_block;

  // initialize tile
  constexpr int tile_row = nb_rows_spanned_by_block;
  constexpr int tile_col = nb_cols_spanned_by_block + 1;
  __shared__ float tile[tile_row * tile_col];

  auto block = cg::this_thread_block();

  // iterate over the block dimension and pick rows
  for (size_t i = 0; i < nb_rows_spanned_by_block; i += blockDim.y) {
    // this is possible because of the assumptions Tile % blockDim.y == 0 and
    // blockDim.x == Tile
    int t_r = i + threadIdx.y;
    int t_c = threadIdx.x;
    int block_row = block_start_row + t_r;
    int block_col = block_start_col + t_c;
    // store data region spanned by the block to shared memory
    if (block_row < height && block_col < width) {
      auto block_val = in[block_row * width + block_col];
      tile[t_r * tile_col + t_c] = block_val;
    }
  }
  // sync
  cg::sync(block);

  // write the data region in shared memory out using reversed indices
  // in[R][C] == out[C][R]
  // tile[r][c] must be read as tile[c][r]

  for (size_t i = 0; i < nb_rows_spanned_by_block; i += blockDim.y) {
    int t_r = i + threadIdx.y;
    int t_c = threadIdx.x;
    // row stride is tile_col (the row length), same as in the load phase. The
    // +1 padding in tile_col is what makes this column read bank-conflict-free.
    float tile_value = tile[t_c * tile_col + t_r];
    int out_row = block_start_col + t_r;
    int out_col = block_start_row + t_c;
    if (out_row < width && out_col < height) {
      out[out_row * height + out_col] = tile_value;
    }
  }
}

template <size_t Tile>
__global__ void transpose_shared_v2(const float *__restrict__ in,
                                    float *__restrict__ out, int width,
                                    int height) {
  // shape of the algorithm

  constexpr int nb_rows_spanned_by_block = Tile;
  constexpr int nb_cols_spanned_by_block = Tile;

  // find the start of the data region spanned by the block
  int block_start_row = blockIdx.y * nb_rows_spanned_by_block;
  int block_start_col = blockIdx.x * nb_cols_spanned_by_block;

  // shared memory
  __shared__ float
      tile[nb_rows_spanned_by_block * (nb_cols_spanned_by_block + 1)];

  // iterate over data region by row using blockDim.y stride
  for (size_t i = 0; i < nb_rows_spanned_by_block; i += blockDim.y) {
    int tile_r = i + threadIdx.y;
    int tile_c = threadIdx.x;
    int in_r = block_start_row + tile_r;
    int in_c = block_start_col + tile_c;
    // load data region to shared memory
    if (in_r < height && in_c < width) {
      tile[tile_r * (nb_cols_spanned_by_block + 1) + tile_c] =
          in[in_r * width + in_c];
    }
  }
  auto block = cg::this_thread_block();

  // sync
  cg::sync(block);

  // write data region to out
  // in[R][C] == out[C][R]
  // tile[r][c] = tile[c][r]
  for (size_t i = 0; i < nb_rows_spanned_by_block; i += blockDim.y) {
    int tile_r = threadIdx.y + i;
    int tile_c = threadIdx.x;
    // basically we give up coalesced access to tile to achieve coalesced
    // access at global
    float tile_value = tile[tile_c * (nb_cols_spanned_by_block + 1) + tile_r];

    int out_r = block_start_col + tile_r;
    int out_c = block_start_row + tile_c;
    if (out_r < width && out_c < height) {
      out[out_r * height + out_c] = tile_value;
    }
  }
}

template <size_t Tile>
__global__ void transpose_shared_v3(const float *__restrict__ in,
                                    float *__restrict__ out, int width,
                                    int height) {
  // shape of the algorithm

  constexpr int nb_cols_spanned_by_block = Tile;
  constexpr int nb_rows_spanned_by_block = Tile;
  constexpr int tile_stride = Tile + 1;
  __shared__ float tile[nb_rows_spanned_by_block * tile_stride];

  int block_start_row = blockIdx.y * nb_rows_spanned_by_block;
  int block_start_col = blockIdx.x * nb_cols_spanned_by_block;

  // load from in[R][C] to t[ty][tx]
  for (size_t i = 0; i < nb_rows_spanned_by_block; i += blockDim.y) {
    int in_r = block_start_row + i + threadIdx.y;
    int in_c = block_start_col + threadIdx.x;
    if (in_r < height && in_c < width) {
      tile[threadIdx.y * tile_stride + threadIdx.x] = in[in_r * width + in_c];
    }
  }

  // sync
  auto block = cg::this_thread_block();
  cg::sync(block);

  // store to out[C][R] from t[c][r]
  for (size_t i = 0; i < nb_rows_spanned_by_block; i += blockDim.y) {
    int out_r = block_start_col + i + threadIdx.y;
    int out_c = block_start_row + threadIdx.x;
    if (out_r < width && out_c < height) {
      out[out_r * height + out_c] =
          tile[threadIdx.x * tile_stride + threadIdx.y];
    }
  }
}

static int cdiv(int a, int b) { return (a + b - 1) / b; }

int main() {
  // ragged shapes (not multiples of the tile), then a large one for timing
  const int shapes[][2] = {{1, 1}, {33, 31}, {100, 37}, {1000, 777}, {4096, 4096}};
  bool all = true;
  std::printf("peak DRAM %.1f GB/s\n", peak_dram_gbs());
  for (const auto &sh : shapes) {
    const int W = sh[0], H = sh[1]; // in is H x W row-major, out is W x H
    const size_t n = (size_t)W * H;
    auto in = random_vec(n, 1);
    std::vector<float> ref(n);
    for (int r = 0; r < H; r++)
      for (int c = 0; c < W; c++) ref[(size_t)c * H + r] = in[(size_t)r * W + c];
    float *d_in = to_device(in), *d_out = device_alloc(n);
    const double bytes = 8.0 * n;
    std::printf("-- %d x %d\n", W, H);

    dim3 block(32, 8); // Tile = 32, blockDim.y = 8: each thread does 4 rows
    dim3 grid(cdiv(W, 32), cdiv(H, 32));
    dim3 grid_naive(cdiv(W, 32), cdiv(H, 8)); // one element per thread
    all &= check_and_time("transpose_naive", d_out, ref, 0, bytes, 0xFF,
                          [&] { transpose_naive<<<grid_naive, block>>>(d_in, d_out, W, H); });
    all &= check_and_time("transpose_shared<32>", d_out, ref, 0, bytes, 0xFF,
                          [&] { transpose_shared<32><<<grid, block>>>(d_in, d_out, W, H); });
    all &= check_and_time("transpose_shared_v2<32>", d_out, ref, 0, bytes, 0xFF,
                          [&] { transpose_shared_v2<32><<<grid, block>>>(d_in, d_out, W, H); });
    all &= check_and_time("transpose_shared_v3<32>", d_out, ref, 0, bytes, 0xFF,
                          [&] { transpose_shared_v3<32><<<grid, block>>>(d_in, d_out, W, H); });
    CHECK(cudaFree(d_in));
    CHECK(cudaFree(d_out));
  }
  std::printf(all ? "ALL PASS\n" : "SOME FAILED\n");
  return all ? 0 : 1;
}
