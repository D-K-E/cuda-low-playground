// 18 Tensor Cores with WMMA: one warp computes a 16 x 16 tile, fp16 in, fp32 accumulate
// ---------------------------------------------------------------------------
// WHY: Tensor Cores do a small matrix multiply-accumulate per instruction, D = A B + C on
// 16 x 16 x 16 fragments for the whole WARP at once, about 8x the fp32 SIMT FMA rate on a T4
// (65 TFLOP/s fp16 vs 8 fp32). The WMMA API hides which lane holds which element:
//     fragment<matrix_a, 16,16,16, half, row_major> a;   fragment<accumulator, 16,16,16, float> c;
//     fill_fragment(c, 0);  for k: load_matrix_sync(a, ptr, ld); ...; mma_sync(c, a, b, c);
//     store_matrix_sync(C_ptr, c, ldc, mem_row_major);
// "ld" is the leading dimension: the row stride in elements of the FULL matrix, not 16.
// Everything is _sync: all 32 lanes must call it together (no divergence around it).
// Using them well is a data-movement problem: this drill loads fragments straight from global
// memory; real kernels stage tiles in shared memory (cp.async on sm_80+), reuse each A fragment
// across several B fragments, and use mma.sync PTX or CUTLASS/CuTe for control of the layout.
// Requires sm_70+ (Volta); T4 (sm_75) is fine. Shapes must be multiples of 16; pad otherwise.
//
// TASK: wmma_gemm(A, B, C, M, N, K): one warp per 16 x 16 tile of C.
//   warp = global tid / 32; tn = warp % (N/16), tm = warp / (N/16); return if tm >= M/16;
//   fill_fragment(c, 0); for k = 0; k < K; k += 16:
//       load_matrix_sync(a, A + tm*16*K + k, K); load_matrix_sync(b, B + k*N + tn*16, N);
//       mma_sync(c, a, b, c);
//   store_matrix_sync(C + tm*16*N + tn*16, c, N, wmma::mem_row_major).
// SAY IT: "A Tensor Core instruction is a warp-wide 16 by 16 by 16 multiply-accumulate with fp16
// or bf16 inputs and fp32 accumulators. The math is no longer the limit; feeding it is, so the
// work is staging tiles through shared memory and reusing fragments."
#include <cuda_fp16.h>
#include <mma.h>

#include "check.cuh"

__global__ void wmma_gemm(const half* A, const half* B, float* C, int M, int N, int K) {
#if __CUDA_ARCH__ >= 700  // nvcuda::wmma only exists when compiling for sm_70+
    using namespace nvcuda;
    // SOLUTION BEGIN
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
    // SOLUTION END stub:
#endif
}

// Given: drill 10's fp32 tiled SGEMM for the comparison.
__global__ void gemm_tiled(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[16][16], Bs[16][16];
    int tx = threadIdx.x, ty = threadIdx.y, row = blockIdx.y * 16 + ty, col = blockIdx.x * 16 + tx;
    float acc = 0.f;
    for (int k0 = 0; k0 < K; k0 += 16) {
        As[ty][tx] = A[row * K + k0 + tx];
        Bs[ty][tx] = B[(k0 + ty) * N + col];
        __syncthreads();
        for (int k = 0; k < 16; ++k) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    C[row * N + col] = acc;
}

void launch_wmma(const half* A, const half* B, float* C, int M, int N, int K) {
    int warps = (M / 16) * (N / 16);
    wmma_gemm<<<ceil_div(warps * 32, 128), 128>>>(A, B, C, M, N, K);
}

int main() {
    if (sm_version() < 70) return skip("18_wmma_tensor_core", "Tensor Cores need sm_70+");
    {
        int M = 64, N = 96, K = 48;
        auto fA = random_vec(size_t(M) * K, 90), fB = random_vec(size_t(K) * N, 91);
        std::vector<half> hA(fA.size()), hB(fB.size());
        for (size_t i = 0; i < fA.size(); ++i) hA[i] = __float2half(fA[i]);
        for (size_t i = 0; i < fB.size(); ++i) hB[i] = __float2half(fB[i]);
        std::vector<float> ref(size_t(M) * N);
        for (int i = 0; i < M; ++i)
            for (int j = 0; j < N; ++j) {
                double s = 0;
                for (int k = 0; k < K; ++k) s += double(__half2float(hA[i * K + k])) * __half2float(hB[k * N + j]);
                ref[i * N + j] = float(s);
            }
        Dev<half> dA(hA), dB(hB);
        Dev<float> dC(ref.size());
        dC.zero();
        launch_wmma(dA.p, dB.p, dC.p, M, N, K);
        CUDA_OK(cudaGetLastError());
        CHECK(max_err(dC.down(), ref) < 1e-4, "64 x 96 x 48 fp16 in, fp32 accumulate: matches the CPU");
    }
    {
        int n = 2048;
        auto fA = random_vec(size_t(n) * n, 92), fB = random_vec(size_t(n) * n, 93);
        std::vector<half> hA(fA.size()), hB(fB.size());
        for (size_t i = 0; i < fA.size(); ++i) hA[i] = __float2half(fA[i]), hB[i] = __float2half(fB[i]);
        Dev<half> dA(hA), dB(hB);
        Dev<float> fdA(fA), fdB(fB), dC(size_t(n) * n), dF(size_t(n) * n);
        float tw = time_ms([&] { launch_wmma(dA.p, dB.p, dC.p, n, n, n); }, 5);
        float tf = time_ms([&] { gemm_tiled<<<dim3(n / 16, n / 16), dim3(16, 16)>>>(fdA.p, fdB.p, dF.p, n, n, n); }, 5);
        CUDA_OK(cudaGetLastError());
        CHECK(max_err(dC.down(), dF.down()) < 5e-2, "2048^3: WMMA ~ fp32 tiled (inputs rounded to fp16)");
        double gf = 2.0 * n * n * n / 1e6;
        std::printf("  2048^3: fp32 tiled SIMT %6.0f GFLOP/s, WMMA from global memory %6.0f GFLOP/s\n", gf / tf,
                    gf / tw);
    }
    return report("18_wmma_tensor_core");
}
