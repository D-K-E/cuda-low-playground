// 10 Tiled SGEMM: reuse each loaded value TILE times from shared memory
// ---------------------------------------------------------------------------
// WHY: C = A B with A M x K, B K x N. The naive kernel (one thread per C element, reading
// its row of A and column of B from global memory) does 2 loads per FMA: arithmetic intensity
// 2 FLOP / 8 B = 0.25 FLOP/B, so it is memory-bound far below peak. Tiling: a block computes a
// TILE x TILE piece of C; per step it loads a TILE x TILE tile of A and of B into shared
// memory ONCE, and every value is then used TILE times:
//     global loads per FMA drop from 2 to 2 / TILE  (16 -> 8x fewer bytes per FLOP)
// Step k0 of the loop (TILE = 2 to see it):
//     As = A[rows of this block][k0 .. k0+1],  Bs = B[k0 .. k0+1][cols of this block]
//     __syncthreads();  acc += As[ty][0]*Bs[0][tx] + As[ty][1]*Bs[1][tx];  __syncthreads();
// The second __syncthreads stops a fast thread from overwriting the tile while others read it.
// Next step (drill 11): registers, so each value is reused again from a register.
//
// TASK: gemm_tiled(A, B, C, M, N, K) with TILE = 16, block (16, 16), grid (N/16, M/16);
//   M, N, K are multiples of 16. row = by*16 + ty, col = bx*16 + tx; acc = 0;
//   for k0 in 0, 16, ... < K:
//     As[ty][tx] = A[row*K + k0 + tx];  Bs[ty][tx] = B[(k0 + ty)*N + col];  __syncthreads();
//     for k in 0..15: acc += As[ty][k] * Bs[k][tx];  __syncthreads();
//   C[row*N + col] = acc.
// SAY IT: "Tiling raises arithmetic intensity: each element loaded into shared memory is reused
// TILE times, so global traffic per FLOP drops by TILE. Two barriers per step: after the load,
// and before the next load overwrites the tile."
#include <cublas_v2.h>

#include "check.cuh"

constexpr int TILE = 16;

// Given: one thread per C element, everything from global memory.
__global__ void gemm_naive(const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y, col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) return;
    float acc = 0.f;
    for (int k = 0; k < K; ++k) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
}

__global__ void gemm_tiled(const float* A, const float* B, float* C, int M, int N, int K) {
    // SOLUTION BEGIN
    __shared__ float As[TILE][TILE], Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty, col = blockIdx.x * TILE + tx;
    float acc = 0.f;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        As[ty][tx] = A[row * K + k0 + tx];
        Bs[ty][tx] = B[(k0 + ty) * N + col];
        __syncthreads();
        for (int k = 0; k < TILE; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    C[row * N + col] = acc;
    // SOLUTION END stub:
}

void cpu_gemm(const std::vector<float>& A, const std::vector<float>& B, std::vector<float>& C, int M, int N,
              int K) {
    for (int i = 0; i < M; ++i)
        for (int j = 0; j < N; ++j) {
            double acc = 0;
            for (int k = 0; k < K; ++k) acc += double(A[i * K + k]) * B[k * N + j];
            C[i * N + j] = float(acc);
        }
}

int main() {
    dim3 block(TILE, TILE);
    {
        int M = 128, N = 192, K = 80;
        auto A = random_vec(size_t(M) * K, 10), B = random_vec(size_t(K) * N, 11);
        std::vector<float> ref(size_t(M) * N);
        cpu_gemm(A, B, ref, M, N, K);
        Dev<float> dA(A), dB(B), dC(ref.size());
        dC.zero();
        gemm_tiled<<<dim3(N / TILE, M / TILE), block>>>(dA.p, dB.p, dC.p, M, N, K);
        CUDA_OK(cudaGetLastError());
        CHECK(max_err(dC.down(), ref) < 1e-4, "128 x 192 x 80 matches the CPU");
    }
    {
        int n = 1024;
        auto A = random_vec(size_t(n) * n, 12), B = random_vec(size_t(n) * n, 13);
        Dev<float> dA(A), dB(B), dC(size_t(n) * n);
        dim3 grid(n / TILE, n / TILE);
        cublasHandle_t h;
        cublasCreate(&h);
        const float one = 1.f, zero = 0.f;
        // row-major C = A B is column-major C^T = B^T A^T: swap the operands.
        float tb = time_ms([&] { cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, dB.p, n, dA.p, n, &zero, dC.p, n); });
        auto ref = dC.down();
        float tn = time_ms([&] { gemm_naive<<<grid, block>>>(dA.p, dB.p, dC.p, n, n, n); });
        float tt = time_ms([&] { gemm_tiled<<<grid, block>>>(dA.p, dB.p, dC.p, n, n, n); });
        CUDA_OK(cudaGetLastError());
        CHECK(max_err(dC.down(), ref) < 1e-3, "1024^3 matches cuBLAS");
        double gf = 2.0 * n * n * n / 1e6;
        std::printf("  1024^3 SGEMM: naive %6.0f GFLOP/s, tiled %6.0f GFLOP/s, cuBLAS %6.0f GFLOP/s (tiled = %.0f%%)\n",
                    gf / tn, gf / tt, gf / tb, 100 * tb / tt);
        cublasDestroy(h);
    }
    return report("10_tiled_gemm");
}
