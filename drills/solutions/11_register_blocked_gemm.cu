// 11 Register-blocked SGEMM: each thread computes a 4 x 4 block of C from registers
// ---------------------------------------------------------------------------
// WHY: In drill 10 every FMA still needs 2 shared-memory loads (As[ty][k], Bs[k][tx]), and
// shared memory bandwidth becomes the limit. Give each thread a TM x TN = 4 x 4 block of C:
//     per k: load 4 values of A and 4 of B into registers, do 4 x 4 = 16 FMAs
//     -> 8 shared loads per 16 FMAs (0.5) instead of 2 per 1 (2.0): 4x less shared traffic
// The 16 accumulators live in registers, and the 16 FMAs are INDEPENDENT, so the scheduler
// can issue them back to back (instruction-level parallelism). That is why fast GEMMs run at
// low occupancy and still win (drill 05). Layout here: block tile 64 x 64, BK = 8, 256 threads
// as 16 x 16; thread (tx, ty) owns rows ty*4 .. ty*4+3 and columns tx*4 .. tx*4+3 of the tile.
// As is stored TRANSPOSED, As[k][row], so the 4 values a thread needs are contiguous.
// Next steps on a real GPU: float4 loads, double-buffered tiles, 8 x 8 per thread, warp tiling,
// then Tensor Cores (drill 18).
//
// TASK (the tile loads are given):
//   inner loop: for kk in 0..BK-1: a[i] = As[kk][ty*TM + i], b[j] = Bs[kk][tx*TN + j];
//               acc[i][j] += a[i] * b[j]   (i, j in 0..3; fully unrolled with #pragma unroll)
//   store:      C[(bm + ty*TM + i)*N + bn + tx*TN + j] = acc[i][j]
// SAY IT: "Register blocking makes each thread compute a small tile of C, so every value read
// from shared memory feeds several FMAs and the accumulators stay in registers. It trades
// occupancy for ILP, and it is the step between a tiled kernel and a Tensor Core kernel."
#include <cublas_v2.h>

#include "check.cuh"

constexpr int BM = 64, BN = 64, BK = 8, TM = 4, TN = 4;  // 256 threads = (BM/TM) x (BN/TN)

__global__ void gemm_regblock(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[BK][BM];  // transposed: As[k][row]
    __shared__ float Bs[BK][BN];
    int tx = threadIdx.x % 16, ty = threadIdx.x / 16, t = threadIdx.x;
    int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
    float acc[TM][TN] = {};
    float a[TM], b[TN];
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int l = 0; l < 2; ++l) {  // 512 values of each tile, 2 per thread
            int idx = t + l * 256;
            int r = idx / BK, kk = idx % BK;
            As[kk][r] = A[(bm + r) * K + k0 + kk];
            int kb = idx / BN, c = idx % BN;
            Bs[kb][c] = B[(k0 + kb) * N + bn + c];
        }
        __syncthreads();
        // SOLUTION BEGIN
#pragma unroll
        for (int kk = 0; kk < BK; ++kk) {
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[kk][ty * TM + i];
#pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = Bs[kk][tx * TN + j];
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];
        }
        // SOLUTION END stub: (void)a; (void)b;
        __syncthreads();
    }
    // SOLUTION BEGIN
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) C[(bm + ty * TM + i) * N + bn + tx * TN + j] = acc[i][j];
    // SOLUTION END stub: (void)acc;
}

void launch(const float* A, const float* B, float* C, int M, int N, int K) {
    gemm_regblock<<<dim3(N / BN, M / BM), 256>>>(A, B, C, M, N, K);
}

int main() {
    cublasHandle_t h;
    cublasCreate(&h);
    const float one = 1.f, zero = 0.f;
    auto cublas = [&](const float* A, const float* B, float* C, int M, int N, int K) {
        cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, B, N, A, K, &zero, C, N);
    };
    {
        int M = 128, N = 192, K = 72;  // not square, K not a multiple of 64
        auto A = random_vec(size_t(M) * K, 20), B = random_vec(size_t(K) * N, 21);
        Dev<float> dA(A), dB(B), dC(size_t(M) * N), dR(size_t(M) * N);
        dC.zero();
        cublas(dA.p, dB.p, dR.p, M, N, K);
        launch(dA.p, dB.p, dC.p, M, N, K);
        CUDA_OK(cudaGetLastError());
        CHECK(max_err(dC.down(), dR.down()) < 1e-4, "128 x 192 x 72 matches cuBLAS");
    }
    for (int n : {1024, 2048}) {
        auto A = random_vec(size_t(n) * n, 22), B = random_vec(size_t(n) * n, 23);
        Dev<float> dA(A), dB(B), dC(size_t(n) * n), dR(size_t(n) * n);
        float tb = time_ms([&] { cublas(dA.p, dB.p, dR.p, n, n, n); });
        float tr = time_ms([&] { launch(dA.p, dB.p, dC.p, n, n, n); });
        CUDA_OK(cudaGetLastError());
        CHECK(max_err(dC.down(), dR.down()) < 1e-3, "square GEMM matches cuBLAS");
        double gf = 2.0 * n * n * n / 1e6;
        std::printf("  %d^3: register-blocked %6.0f GFLOP/s, cuBLAS %6.0f GFLOP/s (%.0f%%)\n", n, gf / tr, gf / tb,
                    100 * tb / tr);
    }
    cudaFuncAttributes fa{};
    CUDA_OK(cudaFuncGetAttributes(&fa, gemm_regblock));
    std::printf("  gemm_regblock: %d registers per thread (make sass N=11 to see the FFMA block)\n", fa.numRegs);
    cublasDestroy(h);
    return report("11_register_blocked_gemm");
}
