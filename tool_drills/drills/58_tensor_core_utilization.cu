// 58 Tensor-core utilization: reuse fragments across a 2 x 2 warp tile, measure against cuBLAS
// ---------------------------------------------------------------------------
// WHY: Drill 18 gives each warp ONE 16 x 16 tile of C: per k-step it loads an A and a B fragment
// (2 loads) for 1 mma_sync. Tensor cores are so fast that the loads, not the math, set the speed.
// Same fix as drill 11, one level up: give each warp a 32 x 32 tile = 2 x 2 fragments of C.
//     per k-step: load a[0], a[1], b[0], b[1] (4 loads) -> 4 mma_sync  (c[i][j] += a[i] b[j])
//     loads per mma: 2 -> 1; with 4 x 4 fragments it would be 0.5 (and 16 accumulators)
// "Utilization" is your FLOP/s as a fraction of what the hardware or the vendor library does:
// here cuBLAS GemmEx with fp16 inputs and fp32 compute (it uses the tensor cores). T4's fp16
// tensor peak is ~65 TFLOP/s; cuBLAS reaches a good part of it, a global-memory WMMA kernel a
// small part. The rest of the gap: staging tiles in shared memory (and cp.async on sm_80+),
// double buffering, bank-conflict-free layouts (ldmatrix): what CUTLASS / CuTe do.
// Requires sm_70+. M and N multiples of 32, K a multiple of 16.
//
// TASK: wmma_gemm_2x2(A, B, C, M, N, K), A M x K, B K x N half row-major, C M x N float:
//   warp = global tid / 32; tn = warp % (N/32), tm = warp / (N/32); return if tm >= M/32;
//   fragments a[2], b[2], c[2][2] (fill c with 0); for k = 0; k < K; k += 16:
//       a[i] from A + (tm*32 + i*16)*K + k (ld K); b[j] from B + k*N + tn*32 + j*16 (ld N);
//       mma_sync(c[i][j], a[i], b[j], c[i][j]) for i, j in {0, 1};
//   store c[i][j] to C + (tm*32 + i*16)*N + tn*32 + j*16 (ld N, mem_row_major).
// SAY IT: "Tensor cores make the math nearly free, so utilization is a data-movement problem: each
// warp computes several fragments so every loaded fragment feeds more than one mma, and real
// kernels stage tiles through shared memory. I report utilization against cuBLAS on the same
// shapes, not just a speed-up over my own baseline."
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <mma.h>

#include "check.cuh"

// Given: drill 18's kernel, one fragment per warp.
__global__ void wmma_gemm_1x1(const half* A, const half* B, float* C, int M, int N, int K) {
#if __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int tn = warp % (N / 16), tm = warp / (N / 16);
    if (tm >= M / 16) return;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
    wmma::fill_fragment(c, 0.f);
    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a, A + size_t(tm) * 16 * K + k, K);
        wmma::load_matrix_sync(b, B + size_t(k) * N + tn * 16, N);
        wmma::mma_sync(c, a, b, c);
    }
    wmma::store_matrix_sync(C + size_t(tm) * 16 * N + tn * 16, c, N, wmma::mem_row_major);
#endif
}

__global__ void wmma_gemm_2x2(const half* A, const half* B, float* C, int M, int N, int K) {
#if __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    // SOLUTION BEGIN
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int tn = warp % (N / 32), tm = warp / (N / 32);
    if (tm >= M / 32) return;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(c[i][j], 0.f);
    for (int k = 0; k < K; k += 16) {
#pragma unroll
        for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], A + size_t(tm * 32 + i * 16) * K + k, K);
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], B + size_t(k) * N + tn * 32 + j * 16, N);
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::mma_sync(c[i][j], a[i], b[j], c[i][j]);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(C + size_t(tm * 32 + i * 16) * N + tn * 32 + j * 16, c[i][j], N,
                                    wmma::mem_row_major);
    // SOLUTION END stub:
#endif
}

void launch_1x1(const half* A, const half* B, float* C, int M, int N, int K) {
    int warps = (M / 16) * (N / 16);
    wmma_gemm_1x1<<<ceil_div(warps * 32, 128), 128>>>(A, B, C, M, N, K);
}

void launch_2x2(const half* A, const half* B, float* C, int M, int N, int K) {
    int warps = (M / 32) * (N / 32);
    wmma_gemm_2x2<<<ceil_div(warps * 32, 128), 128>>>(A, B, C, M, N, K);
}

// Row-major C = A B through column-major cuBLAS: C^T = B^T A^T, so pass B first.
void launch_cublas(cublasHandle_t h, const half* A, const half* B, float* C, int M, int N, int K) {
    const float alpha = 1.f, beta = 0.f;
    cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, B, CUDA_R_16F, N, A, CUDA_R_16F,
                                     K, &beta, C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::printf("cuBLAS error %d\n", int(st));
        std::exit(2);
    }
}

std::vector<half> to_half(const std::vector<float>& v) {
    std::vector<half> h(v.size());
    for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half(v[i]);
    return h;
}

int main() {
    if (sm_version() < 70) return skip("58_tensor_core_utilization", "Tensor Cores need sm_70+");
    cublasHandle_t h;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) return 2;
    {
        int M = 64, N = 96, K = 48;
        auto hA = to_half(random_vec(size_t(M) * K, 580)), hB = to_half(random_vec(size_t(K) * N, 581));
        std::vector<float> ref(size_t(M) * N);
        for (int i = 0; i < M; ++i)
            for (int j = 0; j < N; ++j) {
                double s = 0;
                for (int k = 0; k < K; ++k) s += double(__half2float(hA[i * K + k])) * __half2float(hB[k * N + j]);
                ref[i * N + j] = float(s);
            }
        Dev<half> dA(hA), dB(hB);
        Dev<float> dC(ref.size()), dR(ref.size());
        dC.zero();
        launch_2x2(dA.p, dB.p, dC.p, M, N, K);
        launch_cublas(h, dA.p, dB.p, dR.p, M, N, K);
        CUDA_OK(cudaGetLastError());
        CHECK(max_err(dC.down(), ref) < 1e-4, "64 x 96 x 48: 2x2 warp tiles match the CPU");
        CHECK(max_err(dR.down(), ref) < 1e-4, "cuBLAS row-major call matches the CPU (sanity check)");
    }
    {
        int n = 4096;
        auto hA = to_half(random_vec(size_t(n) * n, 582)), hB = to_half(random_vec(size_t(n) * n, 583));
        Dev<half> dA(hA), dB(hB);
        Dev<float> d1(size_t(n) * n), d2(size_t(n) * n), dR(size_t(n) * n);
        float t1 = time_ms([&] { launch_1x1(dA.p, dB.p, d1.p, n, n, n); }, 5);
        float t2 = time_ms([&] { launch_2x2(dA.p, dB.p, d2.p, n, n, n); }, 5);
        float tc = time_ms([&] { launch_cublas(h, dA.p, dB.p, dR.p, n, n, n); }, 5);
        CUDA_OK(cudaGetLastError());
        auto r = dR.down();
        CHECK(max_err(d2.down(), r) < 1e-2, "4096^3: 2x2 matches cuBLAS");
        CHECK(max_err(d1.down(), r) < 1e-2, "4096^3: 1x1 matches cuBLAS");
        double gf = 2.0 * n * n * n / 1e6;
        std::printf("  4096^3 fp16 in, fp32 accumulate:\n");
        std::printf("    1x1 fragment per warp  %7.0f GFLOP/s  (%4.1f%% of cuBLAS)\n", gf / t1, 100 * tc / t1);
        std::printf("    2x2 fragments per warp %7.0f GFLOP/s  (%4.1f%% of cuBLAS)\n", gf / t2, 100 * tc / t2);
        std::printf("    cuBLAS GemmEx          %7.0f GFLOP/s\n", gf / tc);
    }
    cublasDestroy(h);
    return report("58_tensor_core_utilization");
}
