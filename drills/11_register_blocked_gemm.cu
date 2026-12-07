// 11 Register-blocked SGEMM: each thread computes a 4 x 4 block of C from
// registers
// ---------------------------------------------------------------------------
// WHY: In drill 10 every FMA still needs 2 shared-memory loads (one from A's
// tile, one from B's), and shared memory bandwidth becomes the limit. Give each
// thread a THREAD_ROWS x THREAD_COLS = 4 x 4 block of C:
//     per k: load 4 values of A and 4 of B into registers, do 4 x 4 = 16 FMAs
//     -> 8 shared loads per 16 FMAs (0.5) instead of 2 per 1 (2.0): 4x less
//     shared traffic
// The 16 accumulators live in registers, and the 16 FMAs are INDEPENDENT, so
// the scheduler can issue them back to back (instruction-level parallelism).
// That is why fast GEMMs run at low occupancy and still win (drill 05). Layout
// here: block tile 64 x 64, K_SLICE = 8, 256 threads as 16 x 16; thread
// (thread_col, thread_row) owns rows thread_row*4 .. +3 and columns
// thread_col*4 .. +3 of the tile. a_tile is stored TRANSPOSED, a_tile[k][row],
// so the 4 values a thread needs are contiguous. Next steps on a real GPU:
// float4 loads, double-buffered tiles, 8 x 8 per thread, warp tiling, then
// Tensor Cores (drill 18).
//
// TASK (the tile loads are given):
//   inner loop: for k in 0..K_SLICE-1:
//                 a_fragment[i] = a_tile[k][thread_row*THREAD_ROWS + i],
//                 b_fragment[j] = b_tile[k][thread_col*THREAD_COLS + j];
//                 accumulators[i][j] += a_fragment[i] * b_fragment[j]
//               (i, j in 0..3; fully unrolled with #pragma unroll)
//   store:      C[(block_row_start + thread_row*THREAD_ROWS + i)*N
//                 + block_col_start + thread_col*THREAD_COLS + j] =
//                 accumulators[i][j]
// SAY IT: "Register blocking makes each thread compute a small tile of C, so
// every value read from shared memory feeds several FMAs and the accumulators
// stay in registers. It trades occupancy for ILP, and it is the step between a
// tiled kernel and a Tensor Core kernel."
#include <cublas_v2.h>

#include "check.cuh"

// Block tile of C: BLOCK_ROWS x BLOCK_COLS. Each step along K consumes K_SLICE
// columns of A / rows of B. Each thread owns a THREAD_ROWS x THREAD_COLS
// sub-block of the block tile.
constexpr int BLOCK_ROWS = 64, BLOCK_COLS = 64, K_SLICE = 8;
constexpr int THREAD_ROWS = 4, THREAD_COLS = 4;
constexpr int THREADS_PER_ROW =
    BLOCK_COLS / THREAD_COLS; // 16 threads across the tile
constexpr int THREADS_PER_BLOCK =
    (BLOCK_ROWS / THREAD_ROWS) * THREADS_PER_ROW; // 256

__global__ void gemm_regblock(const float *A, const float *B, float *C, int M,
                              int N, int K) {
  __shared__ float a_tile[K_SLICE][BLOCK_ROWS]; // transposed: a_tile[k][row]
  __shared__ float b_tile[K_SLICE][BLOCK_COLS];
  const int thread_id = threadIdx.x;
  const int thread_col =
      thread_id % THREADS_PER_ROW; // which 4-column group of the tile
  const int thread_row =
      thread_id / THREADS_PER_ROW; // which 4-row group of the tile
  const int block_row_start =
      blockIdx.y * BLOCK_ROWS; // first row of C this block owns
  const int block_col_start =
      blockIdx.x * BLOCK_COLS; // first column of C this block owns
  float accumulators[THREAD_ROWS][THREAD_COLS] = {};
  float a_fragment[THREAD_ROWS], b_fragment[THREAD_COLS];
  for (int k_start = 0; k_start < K; k_start += K_SLICE) {
    for (int load_pass = 0; load_pass < 2;
         ++load_pass) { // 512 values of each tile, 2 per thread
      int load_index = thread_id + load_pass * THREADS_PER_BLOCK;
      int a_row = load_index / K_SLICE, a_k = load_index % K_SLICE;
      a_tile[a_k][a_row] = A[(block_row_start + a_row) * K + k_start + a_k];
      int b_k = load_index / BLOCK_COLS, b_col = load_index % BLOCK_COLS;
      b_tile[b_k][b_col] = B[(k_start + b_k) * N + block_col_start + b_col];
    }
    __syncthreads();
    // TODO: implement (see TASK in the header)
    // load tile to registers
#pragma unroll
    for (size_t i = 0; i < THREAD_ROWS; i++) {
      for (size_t j = 0; j < THREAD_COLS; j++) {

        a_fragment[i] = a_tile[k][thread_row * THREAD_ROWS + i];
        b_fragment[j] = b_tile[k][thread_col * THREAD_COLS + j];
        accumulators[i][j] += a_fragment[i] * b_fragment[j];
      }
    }
    __syncthreads();
  }
  // TODO: implement (see TASK in the header)
  // store from accumulators to C
  for (size_t i = 0; i < THREAD_ROWS; i++) {
    for (size_t j = 0; j < THREAD_COLS; j++) {
      float acc = accumulators[i][j];
      int mat_c_row = block_row_start + thread_row * THREAD_ROWS + i;
      int mat_c_col = block_col_start + thread_col * THREAD_COLS + j;
      C[mat_c_row * N + mat_c_col] = acc;
    }
  }
}

void launch(const float *A, const float *B, float *C, int M, int N, int K) {
  gemm_regblock<<<dim3(N / BLOCK_COLS, M / BLOCK_ROWS), THREADS_PER_BLOCK>>>(
      A, B, C, M, N, K);
}

int main() {
  cublasHandle_t h;
  cublasCreate(&h);
  const float one = 1.f, zero = 0.f;
  auto cublas = [&](const float *A, const float *B, float *C, int M, int N,
                    int K) {
    cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B, N, A, K, &zero,
                C, N);
  };
  {
    int M = 128, N = 192, K = 72; // not square, K not a multiple of 64
    auto A = random_vec(size_t(M) * K, 20), B = random_vec(size_t(K) * N, 21);
    Dev<float> dA(A), dB(B), dC(size_t(M) * N), dR(size_t(M) * N);
    dC.zero();
    cublas(dA.p, dB.p, dR.p, M, N, K);
    launch(dA.p, dB.p, dC.p, M, N, K);
    CUDA_OK(cudaGetLastError());
    CHECK(max_err(dC.down(), dR.down()) < 1e-4,
          "128 x 192 x 72 matches cuBLAS");
  }
  for (int n : {1024, 2048}) {
    auto A = random_vec(size_t(n) * n, 22), B = random_vec(size_t(n) * n, 23);
    Dev<float> dA(A), dB(B), dC(size_t(n) * n), dR(size_t(n) * n);
    float tb = time_ms([&] { cublas(dA.p, dB.p, dR.p, n, n, n); });
    float tr = time_ms([&] { launch(dA.p, dB.p, dC.p, n, n, n); });
    CUDA_OK(cudaGetLastError());
    CHECK(max_err(dC.down(), dR.down()) < 1e-3, "square GEMM matches cuBLAS");
    double gf = 2.0 * n * n * n / 1e6;
    std::printf("  %d^3: register-blocked %6.0f GFLOP/s, cuBLAS %6.0f GFLOP/s "
                "(%.0f%%)\n",
                n, gf / tr, gf / tb, 100 * tb / tr);
  }
  cudaFuncAttributes fa{};
  CUDA_OK(cudaFuncGetAttributes(&fa, gemm_regblock));
  std::printf("  gemm_regblock: %d registers per thread (make sass N=11 to see "
              "the FFMA block)\n",
              fa.numRegs);
  cublasDestroy(h);
  return report("11_register_blocked_gemm");
}
