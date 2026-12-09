// reduce: sum n floats; times each version and prints effective bandwidth.
// Usage: ./reduce [n]   (default 2^24)
#include "../common/check.cuh"
#include <cooperative_groups.h>
#include <cstdlib>
#include <vector>

// v0: one atomicAdd per element. Correct and slow: the baseline.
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

// TODO v1..v6: see README.md. Each is a kernel plus a run_vN launcher below.

using Launch = void (*)(const float *in, float *out, int n);
struct Version {
  const char *name;
  Launch run;
};

static void run_v0(const float *in, float *out, int n) {
  reduce_v0<<<(n + 255) / 256, 256>>>(in, out, n);
}
static void run_v1(const float *in, float *out, int n) {
  constexpr size_t shared = 32;
  reduce_v1<shared><<<(n + 255) / 256, 256>>>(in, out, n);
}

static void run_v3(const float *in, float *out, int n) {
  constexpr size_t shared = 32;
  reduce_v3<shared><<<(n + 255) / 256, 256>>>(in, out, n);
}

static Version versions[] = {
    {"v0 atomic per element", run_v0},
};

int main(int argc, char **argv) {
  int n = argc > 1 ? std::atoi(argv[1]) : 1 << 24;

  // Values -3..3 repeating: every partial sum is a small integer, so float
  // addition is exact in any order and the result can be compared with ==.
  std::vector<float> h(n);
  double want = 0;
  for (int i = 0; i < n; ++i) {
    h[i] = float(i % 7) - 3.0f;
    want += h[i];
  }

  float *d_in, *d_out;
  CHECK(cudaMalloc(&d_in, n * sizeof(float)));
  CHECK(cudaMalloc(&d_out, sizeof(float)));
  CHECK(cudaMemcpy(d_in, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));

  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  double peak = peak_dram_gbs();
  std::printf("n = %d, peak %.1f GB/s\n", n, peak);

  for (const Version &v : versions) {
    // One untimed run: checks the result and warms up.
    float got = 0;
    CHECK(cudaMemset(d_out, 0, sizeof(float)));
    v.run(d_in, d_out, n);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(&got, d_out, sizeof(float), cudaMemcpyDeviceToHost));

    // Timed runs. The memset is included; it is tiny next to reading n floats.
    const int reps = 20;
    CHECK(cudaEventRecord(start));
    for (int r = 0; r < reps; ++r) {
      CHECK(cudaMemsetAsync(d_out, 0, sizeof(float)));
      v.run(d_in, d_out, n);
    }
    CHECK(cudaEventRecord(stop));
    CHECK(cudaEventSynchronize(stop));
    CHECK(cudaGetLastError());
    float ms = 0;
    CHECK(cudaEventElapsedTime(&ms, start, stop));
    ms /= reps;

    double gbs = n * sizeof(float) / (ms * 1e6);
    std::printf("%-28s %9.3f ms %8.1f GB/s %5.1f%% of peak  %s\n", v.name, ms,
                gbs, 100 * gbs / peak, got == want ? "ok" : "WRONG");
  }

  CHECK(cudaFree(d_in));
  CHECK(cudaFree(d_out));
}
