#include "../common/check.cuh"
#include <cooperative_groups.h>
#include <cstdlib>
#include <vector>
namespace cg = cooperative_groups;

template <int Tile>
__global__ void gemm_tiled(const float *A, const float *B, float *C, int M,
                           int N, int K) {
  // shape of the algorithm

  // given A[M][K] x B[K][N] = C[M][N]
  // iterate on K by Tile
  // find start of data region covered by tiles
  // store data region to tiles
  // sync
  // accumulate matmul of data region into accumulator
  // sync
  // write the accumulated value to C

  constexpr int nb_rows_spanned_by_block = Tile;
  constexpr int nb_cols_spanned_by_block = Tile;
  constexpr int tile_stride = nb_cols_spanned_by_block + 1;

  __shared__ float tile_a[nb_rows_spanned_by_block * tile_stride];
  __shared__ float tile_b[nb_rows_spanned_by_block * tile_stride];

  int a_row_start = blockIdx.y * nb_rows_spanned_by_block;
  int b_col_start = blockIdx.x * nb_cols_spanned_by_block;
  auto block = cg::this_thread_block();

  float acc = 0.f;

  // iterate on K by Tile
  for (size_t k = 0; k < K; k += Tile) {
    int row_a = a_row_start + threadIdx.y;
    int col_a = k + threadIdx.x;
    int row_b = k + threadIdx.y;
    int col_b = b_col_start + threadIdx.x;
    if (row_a < M && col_a < K) {
      tile_a[threadIdx.y * tile_stride + threadIdx.x] = A[row_a * K + col_a];
    } else {
      tile_a[threadIdx.y * tile_stride + threadIdx.x] = 0.f;
    }
    if (row_b < K && col_b < N) {
      tile_b[threadIdx.y * tile_stride + threadIdx.x] = B[row_b * N + col_b];
    } else {
      tile_b[threadIdx.y * tile_stride + threadIdx.x] = 0.f;
    }
    cg::sync(block); // all tile loads of this block are done
    // we need to do tile_a[m][k] * tile_b[k][n]
    // shared reads are bank-conflict-free: tile_a[ty][i] is a broadcast within
    // a warp (same ty), tile_b[i][tx] is consecutive in tx
    for (size_t i = 0; i < nb_rows_spanned_by_block; i++) {
      int ta_r = threadIdx.y;
      int ta_c = i;
      int tb_r = i;
      int tb_c = threadIdx.x;
      acc +=
          tile_a[ta_r * tile_stride + ta_c] * tile_b[tb_r * tile_stride + tb_c];
    }
    cg::sync(block); // everyone is done reading the tiles
  }

  // store the accumulator
  int c_row = a_row_start + threadIdx.y;
  int c_col = b_col_start + threadIdx.x;
  if (c_row < M && c_col < N) {
    C[c_row * N + c_col] = acc;
  }
}

template <int Tile>
__global__ void gemm_tiled_v2(const float *__restrict__ A,
                              const float *__restrict__ B,
                              float *__restrict__ C, int M, int N, int K) {
  // shape of the algorithm
  constexpr int nb_rows_spanned_by_block = Tile;
  constexpr int nb_cols_spanned_by_block = Tile;
  constexpr int tile_stride = Tile + 1;
  __shared__ float tile_a[nb_rows_spanned_by_block * tile_stride];
  __shared__ float tile_b[nb_rows_spanned_by_block * tile_stride];

  int block_a_row = blockIdx.y * nb_rows_spanned_by_block;
  int block_b_col = blockIdx.x * nb_cols_spanned_by_block;
  auto block = cg::this_thread_block();

  float acc = 0.f;

  for (size_t k = 0; k < K; k += nb_cols_spanned_by_block) {
    int a_row = block_a_row + threadIdx.y;
    int a_col = k + threadIdx.x;
    int b_row = k + threadIdx.y;
    int b_col = block_b_col + threadIdx.x;
    // load A[M][K] to tile_a[r][c]
    if (a_row < M && a_col < K) {
      tile_a[threadIdx.y * tile_stride + threadIdx.x] = A[a_row * K + a_col];
    }
    // load B[K][N] to tile_b[r][c]
    if (b_row < K && b_col < N) {
      tile_b[threadIdx.y * tile_stride + threadIdx.x] = B[b_row * N + b_col];
    }

    // sync
    cg::sync(block);
    // do the accumulation op with tiles
    for (size_t j = 0; j < nb_cols_spanned_by_block; j++) {
      int ta_r = threadIdx.y;
      int ta_c = j;
      int tb_r = j;
      int tb_c = threadIdx.x;
      acc +=
          tile_a[ta_r * tile_stride + ta_c] * tile_b[tb_r * tile_stride + tb_c];
    }
    // sync
    cg::sync(block);
  }

  // assign to C
  int row_c = block_a_row + threadIdx.y;
  int col_c = block_b_col + threadIdx.x;
  if (row_c < M && col_c < N) {
    C[row_c * N + col_c] = acc;
  }
}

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

template <int Tile>
__global__ void gemm_tiled_v4(const float *__restrict__ A,
                              const float *__restrict__ B,
                              float *__restrict__ C, int M, int N, int K) {
  constexpr int nb_cols_spanned_by_block = Tile;
  constexpr int nb_rows_spanned_by_block = Tile;
  constexpr int tile_stride = Tile + 1;
  __shared__ float ta[Tile * tile_stride];
  __shared__ float tb[Tile * tile_stride];

  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int bx = blockIdx.x;
  int by = blockIdx.y;

  int block_row0 = by * nb_rows_spanned_by_block;
  int block_col0 = bx * nb_cols_spanned_by_block;

  // phase from K/tile
  int nb_phases = (K + Tile - 1) / Tile;

  auto block = cg::this_thread_block();
  float acc = 0.f;

  for (size_t i = 0; i < nb_phases; i++) {
    // k from phase
    int k = i * Tile;
    // load from A[M][K] to ta[ty][tx]
    int r_a = block_row0 + ty;
    int c_a = k + tx;
    if (r_a < M && c_a < K) {
      ta[ty * tile_stride + tx] = A[r_a * K + c_a];
    } else {
      ta[ty * tile_stride + tx] = 0.f;
    }

    // load from  B[K][N] to tb[ty][tx]
    int brow = k + ty;
    int bcol = block_col0 + tx;
    if (brow < K && bcol < N) {
      tb[ty * tile_stride + tx] = B[brow * N + bcol];
    } else {
      tb[ty * tile_stride + tx] = 0.f;
    }

    // sync
    cg::sync(block);

    // accumulate
    for (size_t j = 0; j < Tile; j++) {
      int ta_c = j;
      int tb_r = j;
      acc += ta[ty * tile_stride + ta_c] * tb[tb_r * tile_stride + tx];
    }

    // sync
    cg::sync(block);
  }

  // store to C
  int r_c = block_row0 + ty;
  int c_c = block_col0 + tx;
  if (r_c < M && c_c < N) {
    C[r_c * N + c_c] = acc;
  }
}

template <int Tile>
__global__ void gemm_tiled_v5_B_column_major(const float *__restrict__ A,
                                             const float *__restrict__ B,
                                             float *__restrict__ C, int M,
                                             int N, int K) {
  constexpr int nb_cols_spanned_by_block = Tile;
  constexpr int nb_rows_spanned_by_block = Tile;
  constexpr int tile_stride = Tile + 1;
  __shared__ float ta[Tile * tile_stride];
  __shared__ float tb[Tile * tile_stride];

  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int bx = blockIdx.x;
  int by = blockIdx.y;

  int block_row0 = by * nb_rows_spanned_by_block;
  int block_col0 = bx * nb_cols_spanned_by_block;

  // phase from K/tile
  int nb_phases = (K + Tile - 1) / Tile;

  auto block = cg::this_thread_block();
  float acc = 0.f;

  for (size_t i = 0; i < nb_phases; i++) {
    // k from phase
    int k = i * Tile;
    // load from A[M][K] to ta[ty][tx]
    int r_a = block_row0 + ty;
    int c_a = k + tx;
    if (r_a < M && c_a < K) {
      ta[ty * tile_stride + tx] = A[r_a * K + c_a];
    } else {
      ta[ty * tile_stride + tx] = 0.f;
    }

    // load from column major B[K][N] to tb[tx][ty]
    // the index math is B[bcol * K + brow]
    int brow = tx + k;
    int bcol = block_col0 + ty;
    if (brow < K && bcol < N) {
      tb[tx * tile_stride + ty] = B[bcol * K + brow];
    } else {
      tb[tx * tile_stride + ty] = 0.f;
    }

    // sync
    cg::sync(block);

    // accumulate
    for (size_t j = 0; j < Tile; j++) {
      int ta_c = j;
      int tb_r = j;
      acc += ta[ty * tile_stride + ta_c] * tb[tb_r * tile_stride + tx];
    }

    // sync
    cg::sync(block);
  }

  // store to C
  int r_c = block_row0 + ty;
  int c_c = block_col0 + tx;
  if (r_c < M && c_c < N) {
    C[r_c * N + c_c] = acc;
  }
}

template <int Tile>
__global__ void gemm_tiled_v6(const float *__restrict__ A,
                              const float *__restrict__ B,
                              float *__restrict__ C, int M, int N, int K) {
  // shape of the algo
  constexpr int nb_rows_spanned_by_block = Tile;
  constexpr int nb_cols_spanned_by_block = Tile;

  // find output indices
  int by = blockIdx.y * nb_rows_spanned_by_block;
  int bx = blockIdx.x * nb_cols_spanned_by_block;

  int ty = threadIdx.y;
  int tx = threadIdx.x;

  int row = by + ty;
  int col = bx + tx;

  // find phases
  int nb_phases = (K + Tile - 1) / Tile;

  constexpr int tile_stride = Tile + 1;
  __shared__ float ta[Tile * tile_stride];
  __shared__ float tb[Tile * tile_stride];

  auto block = cg::this_thread_block();

  float s = 0.f;

  // iterate over phases of K
  for (int i = 0; i < nb_phases; i++) {
    int kstart = i * Tile;

    // load A[M][K] to ta[ty][tx+k]
    int r_a = row;
    int c_a = kstart + tx;
    if (r_a < M && c_a < K) {
      ta[ty * tile_stride + tx] = A[r_a * K + c_a];
    } else {
      ta[ty * tile_stride + tx] = 0.f;
    }
    // load B[K][N] to tb[ty+k][tx]
    int r_b = kstart + ty;
    int c_b = col;
    if (r_b < K && c_b < N) {
      tb[ty * tile_stride + tx] = B[r_b * N + c_b];
    } else {
      tb[ty * tile_stride + tx] = 0.f;
    }
    // sync
    cg::sync(block);

    // do the accumulation
    for (size_t j = 0; j < Tile; j++) {
      int r_ta = ty;
      int c_ta = j;
      int r_tb = j;
      int c_tb = tx;
      s += ta[r_ta * tile_stride + c_ta] * tb[r_tb * tile_stride + c_tb];
    }
    // sync
    cg::sync(block);
  }

  // store to C[M][N]
  if (row < M && col < N) {
    C[row * N + col] = s;
  }
}

// Launchers: one thread per element of C, one (Tile x Tile) block per C tile.
// grid.x walks the columns of C (N), grid.y walks the rows (M).
// Tile * Tile threads per block, so Tile <= 32.
#define GEMM_LAUNCH_SHAPE(Tile)                                                \
  static_assert(Tile * Tile <= 1024, "block would exceed 1024 threads");       \
  dim3 block(Tile, Tile);                                                      \
  dim3 grid((N + Tile - 1) / Tile, (M + Tile - 1) / Tile)

template <int Tile>
static void run_gemm_tiled(const float *A, const float *B, float *C, int M,
                           int N, int K) {
  GEMM_LAUNCH_SHAPE(Tile);
  gemm_tiled<Tile><<<grid, block>>>(A, B, C, M, N, K);
}

template <int Tile>
static void run_gemm_tiled_v3(const float *A, const float *B, float *C, int M,
                              int N, int K) {
  GEMM_LAUNCH_SHAPE(Tile);
  gemm_tiled_v3<Tile><<<grid, block>>>(A, B, C, M, N, K);
}

template <int Tile>
static void run_gemm_tiled_v4(const float *A, const float *B, float *C, int M,
                              int N, int K) {
  GEMM_LAUNCH_SHAPE(Tile);
  gemm_tiled_v4<Tile><<<grid, block>>>(A, B, C, M, N, K);
}

template <int Tile>
static void run_gemm_tiled_v6(const float *A, const float *B, float *C, int M,
                              int N, int K) {
  GEMM_LAUNCH_SHAPE(Tile);
  gemm_tiled_v6<Tile><<<grid, block>>>(A, B, C, M, N, K);
}

// B must be column-major (B[n * K + k]).
template <int Tile>
static void run_gemm_tiled_v5(const float *A, const float *B, float *C, int M,
                              int N, int K) {
  GEMM_LAUNCH_SHAPE(Tile);
  gemm_tiled_v5_B_column_major<Tile><<<grid, block>>>(A, B, C, M, N, K);
}

using GemmLauncher = void (*)(const float *, const float *, float *, int, int,
                              int);

// CPU reference, accumulated in double.
static void gemm_cpu(const std::vector<float> &A, const std::vector<float> &B,
                     std::vector<float> &C, int M, int N, int K) {
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      double s = 0;
      for (int k = 0; k < K; ++k)
        s += double(A[size_t(m) * K + k]) * B[size_t(k) * N + n];
      C[size_t(m) * N + n] = float(s);
    }
}

// Runs one shape on the GPU, compares with the CPU, returns true if it matches.
// If b_col_major, B is converted to column-major before the launch.
static bool check_shape(const char *name, GemmLauncher launch, bool b_col_major,
                        int M, int N, int K) {
  std::vector<float> hA(size_t(M) * K), hB(size_t(K) * N), hC(size_t(M) * N),
      want(size_t(M) * N);
  // Small integers: every product and partial sum is exact in float, so the
  // result can be compared exactly in any summation order.
  for (size_t i = 0; i < hA.size(); ++i)
    hA[i] = float(int(i % 5) - 2);
  for (size_t i = 0; i < hB.size(); ++i)
    hB[i] = float(int(i % 7) - 3);
  gemm_cpu(hA, hB, want, M, N, K);
  if (b_col_major) {
    std::vector<float> hB_cm(hB.size());
    for (int k = 0; k < K; ++k)
      for (int n = 0; n < N; ++n)
        hB_cm[size_t(n) * K + k] = hB[size_t(k) * N + n];
    hB = hB_cm;
  }

  float *dA, *dB, *dC;
  CHECK(cudaMalloc(&dA, hA.size() * sizeof(float)));
  CHECK(cudaMalloc(&dB, hB.size() * sizeof(float)));
  CHECK(cudaMalloc(&dC, hC.size() * sizeof(float)));
  CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(float),
                   cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(float),
                   cudaMemcpyHostToDevice));
  CHECK(cudaMemset(dC, 0xFF,
                   hC.size() * sizeof(float))); // NaN: unwritten cells show up
  launch(dA, dB, dC, M, N, K);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(hC.data(), dC, hC.size() * sizeof(float),
                   cudaMemcpyDeviceToHost));
  bool ok = true;
  for (size_t i = 0; i < hC.size(); ++i)
    ok &= hC[i] == want[i];
  std::printf("  %-6s %4d x %4d x %4d: %s\n", name, M, N, K,
              ok ? "ok" : "WRONG");
  CHECK(cudaFree(dA));
  CHECK(cudaFree(dB));
  CHECK(cudaFree(dC));
  return ok;
}

int main() {
  bool ok = true;
  // ragged in every direction, K not a multiple of Tile, and an exact fit
  const int shapes[][3] = {
      {70, 45, 33}, {1, 1, 1}, {64, 64, 64}, {100, 37, 129}};
  struct Version {
    const char *name;
    GemmLauncher launch;
    bool b_col_major;
  };
  const Version versions[] = {{"v1", run_gemm_tiled<32>, false},
                              {"v3", run_gemm_tiled_v3<32>, false},
                              {"v4", run_gemm_tiled_v4<32>, false},
                              {"v5", run_gemm_tiled_v5<32>, true},
                              {"v6", run_gemm_tiled_v6<32>, false}};
  for (const Version &v : versions)
    for (const auto &sh : shapes)
      ok &= check_shape(v.name, v.launch, v.b_col_major, sh[0], sh[1], sh[2]);

  // timing on a large square problem
  const int n = 1024;
  float *dA, *dB, *dC;
  CHECK(cudaMalloc(&dA, size_t(n) * n * sizeof(float)));
  CHECK(cudaMalloc(&dB, size_t(n) * n * sizeof(float)));
  CHECK(cudaMalloc(&dC, size_t(n) * n * sizeof(float)));
  CHECK(cudaMemset(dA, 0, size_t(n) * n * sizeof(float)));
  CHECK(cudaMemset(dB, 0, size_t(n) * n * sizeof(float)));
  run_gemm_tiled<32>(dA, dB, dC, n, n, n); // warm-up
  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  const int reps = 10;
  CHECK(cudaEventRecord(start));
  for (int r = 0; r < reps; ++r)
    run_gemm_tiled<32>(dA, dB, dC, n, n, n);
  CHECK(cudaEventRecord(stop));
  CHECK(cudaEventSynchronize(stop));
  CHECK(cudaGetLastError());
  float ms = 0;
  CHECK(cudaEventElapsedTime(&ms, start, stop));
  ms /= reps;
  std::printf("  %d^3 tiled: %.3f ms, %.0f GFLOP/s\n", n, ms,
              2.0 * n * n * n / (ms * 1e6));
  CHECK(cudaFree(dA));
  CHECK(cudaFree(dB));
  CHECK(cudaFree(dC));
  std::printf("%s\n", ok ? "gemm: all ok" : "gemm: FAILED");
  return ok ? 0 : 1;
}
