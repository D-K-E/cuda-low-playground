// 12 Fused epilogue: bias + ReLU applied in the GEMM's registers, not in two more kernels
// ---------------------------------------------------------------------------
// WHY: A linear layer is y = relu(x W + b). Run as three kernels:
//     gemm:  writes C               1 pass over the M x N output
//     bias:  reads C, writes C      2 passes
//     relu:  reads C, writes C      2 passes            -> 5 passes + 3 launches
// Fused, the GEMM adds the bias and clamps while the accumulator is still in a register and
// writes C once: 1 pass, 1 launch. For small layers (the "compact network" case) the extra
// passes and launches can cost more than the GEMM itself. This is what cuBLASLt epilogues
// (CUBLASLT_EPILOGUE_RELU_BIAS), CUTLASS epilogue visitors and TensorRT layer fusion do. The
// same idea at graph level: find GEMM -> add -> relu chains in the model graph (torch.fx,
// ONNX) and replace them with one fused op.
//
// TASK:
//   1. in gemm_bias_relu, replace the plain store with  C[row*N + col] = fmaxf(acc + bias[col], 0.f)
//   2. output_bytes(M, N, fused) -> bytes of C traffic: fused 1 pass, unfused 5 passes,
//      one pass = M * N * sizeof(float)  (ignore A, B and the bias).
// SAY IT: "Elementwise ops after a GEMM are free if they run in the epilogue on the
// accumulators: it removes two kernel launches and four passes over the output. I find these
// chains at graph level and replace them with one fused kernel."
#include "check.cuh"

constexpr int TILE = 16;

// Given (drill 10's kernel) with an epilogue to fill in.
__global__ void gemm_bias_relu(const float* A, const float* B, const float* bias, float* C, int M, int N, int K) {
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
    // SOLUTION BEGIN
    C[row * N + col] = fmaxf(acc + bias[col], 0.f);
    // SOLUTION END stub: C[row * N + col] = acc; (void)bias;
}

// Given: the same GEMM without an epilogue, plus the two elementwise kernels.
__global__ void gemm_plain(const float* A, const float* B, float* C, int M, int N, int K) {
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
}
__global__ void add_bias(float* C, const float* bias, int M, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < M * N) C[i] += bias[i % N];
}
__global__ void relu(float* C, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) C[i] = fmaxf(C[i], 0.f);
}

double output_bytes(int M, int N, bool fused) {
    // SOLUTION BEGIN
    double pass = double(M) * N * sizeof(float);
    return fused ? pass : 5 * pass;
    // SOLUTION END stub: return 0;
}

int main() {
    CHECK(output_bytes(64, 1024, true) == 262144.0, "fused: one pass over 64 x 1024 floats = 256 KB");
    CHECK(output_bytes(64, 1024, false) == 5 * 262144.0, "unfused: five passes");

    // A "compact network" layer: batch 64, 512 -> 1024.
    int M = 64, K = 512, N = 1024;
    auto A = random_vec(size_t(M) * K, 30), B = random_vec(size_t(K) * N, 31), bias = random_vec(N, 32);
    Dev<float> dA(A), dB(B), dbias(bias), dC(size_t(M) * N), dR(size_t(M) * N);
    dim3 block(TILE, TILE), grid(N / TILE, M / TILE);
    auto unfused = [&] {
        gemm_plain<<<grid, block>>>(dA.p, dB.p, dR.p, M, N, K);
        add_bias<<<ceil_div(M * N, 256), 256>>>(dR.p, dbias.p, M, N);
        relu<<<ceil_div(M * N, 256), 256>>>(dR.p, M * N);
    };
    auto fused = [&] { gemm_bias_relu<<<grid, block>>>(dA.p, dB.p, dbias.p, dC.p, M, N, K); };
    unfused();
    fused();
    CUDA_OK(cudaGetLastError());
    auto got = dC.down(), ref = dR.down();
    CHECK(max_err(got, ref) < 1e-5, "fused == gemm, then bias, then relu");
    int zeros = 0;
    for (float v : got) zeros += v == 0.f;
    CHECK(zeros > M * N / 4, "ReLU really clamped (about half the outputs are 0)");

    float tu = time_ms(unfused, 50), tf = time_ms(fused, 50);
    std::printf("  64 x 512 -> 1024: unfused (3 kernels) %.1f us, fused %.1f us\n", 1e3 * tu, 1e3 * tf);
    return report("12_fused_epilogue");
}
