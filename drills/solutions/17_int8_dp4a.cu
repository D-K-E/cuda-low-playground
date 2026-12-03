// 17 int8 quantized GEMV with __dp4a: 4x fewer bytes, integer accumulate, rescale at the end
// ---------------------------------------------------------------------------
// WHY: At batch 1 the time is the weight bytes (drill 13), so int8 weights are ~4x faster than
// fp32. Symmetric quantization, per output row r (per-channel) for W, per tensor for x:
//     scale_w[r] = max_k |W[r][k]| / 127,   q_w = round(W / scale_w)  in [-127, 127]
//     y[r] = sum_k W[r][k] x[k]  ~  scale_w[r] * scale_x * sum_k q_w[r][k] q_x[k]
// The inner sum is exact INTEGER arithmetic in int32 (no overflow: 127*127*K < 2^31 for
// K < 133,000). __dp4a(a, b, c) treats a and b as four packed int8 and returns
// c + a0*b0 + a1*b1 + a2*b2 + a3*b3: one instruction for 4 multiply-adds (sm_61+).
// Trace for one packed word: a = (2, -3, 5, 1), b = (4, 4, -1, 7), c = 10
//     10 + 8 - 12 - 5 + 7 = 8
// The error comes only from rounding to 255 levels: about 0.5 / 127 of the row's max per
// weight. Per-channel scales matter: one large weight in one row should not cost every row
// its precision. Outliers (LLM activations) are why per-token / SmoothQuant schemes exist.
//
// TASK:
//   quantize(v, scale) on the host: scale = max|v| / 127 (1 if all zero);
//       q[i] = clamp(lrintf(v[i] / scale), -127, 127) as int8.
//   gemv_int8(Wq, xq, sw, sx, y, M, K): one warp per row (as in drill 13), K % 4 == 0;
//       w4 = (const int*)(Wq + row*K), x4 = (const int*)xq; int acc = 0;
//       for i = lane; i < K/4; i += 32: acc = dot4(w4[i], x4[i], acc);
//       acc = warp_sum_int(acc); lane 0: y[row] = acc * sw[row] * sx.
// SAY IT: "I quantize weights per output channel and activations per tensor, accumulate the
// int8 products exactly in int32 with dp4a or int8 Tensor Cores, and apply both scales once at
// the end. At batch 1 that is a 4x bandwidth cut, so close to a 4x latency cut."
#include <cstdint>

#include "check.cuh"

__device__ int dot4(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const int8_t* p = reinterpret_cast<const int8_t*>(&a);
    const int8_t* q = reinterpret_cast<const int8_t*>(&b);
    return c + p[0] * q[0] + p[1] * q[1] + p[2] * q[2] + p[3] * q[3];
#endif
}
__device__ int warp_sum_int(int v) {
    for (int o = 16; o > 0; o /= 2) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
__device__ float warp_sum(float v) {
    for (int o = 16; o > 0; o /= 2) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

std::vector<int8_t> quantize(const std::vector<float>& v, float& scale) {
    // SOLUTION BEGIN
    float mx = 0.f;
    for (float f : v) mx = std::max(mx, std::fabs(f));
    scale = mx > 0.f ? mx / 127.f : 1.f;
    std::vector<int8_t> q(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        long r = lrintf(v[i] / scale);
        q[i] = int8_t(std::min(127L, std::max(-127L, r)));
    }
    return q;
    // SOLUTION END stub: scale = 1.f; return std::vector<int8_t>(v.size(), 0);
}

__global__ void gemv_int8(const int8_t* Wq, const int8_t* xq, const float* sw, float sx, float* y, int M, int K) {
    // SOLUTION BEGIN
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (row >= M) return;
    const int* w4 = reinterpret_cast<const int*>(Wq + size_t(row) * K);
    const int* x4 = reinterpret_cast<const int*>(xq);
    int acc = 0;
    for (int i = lane; i < K / 4; i += 32) acc = dot4(w4[i], x4[i], acc);
    acc = warp_sum_int(acc);
    if (lane == 0) y[row] = float(acc) * sw[row] * sx;
    // SOLUTION END stub:
}

// Given: drill 13's fp32 warp-per-row GEMV, for the timing comparison.
__global__ void gemv_f32(const float* W, const float* x, float* y, int M, int K) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (row >= M) return;
    const float4* w4 = reinterpret_cast<const float4*>(W + size_t(row) * K);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    float s = 0.f;
    for (int i = lane; i < K / 4; i += 32) {
        float4 a = w4[i], b = x4[i];
        s += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    s = warp_sum(s);
    if (lane == 0) y[row] = s;
}

int main() {
    {
        float sc = 0;
        auto q = quantize({0.5f, -1.27f, 0.f, 1.0f}, sc);
        CHECK_NEAR(sc, 0.01f, 1e-7, "quantize: scale = 1.27 / 127 = 0.01");
        CHECK(q[0] == 50 && q[1] == -127 && q[2] == 0 && q[3] == 100, "quantize: 0.5 -> 50, -1.27 -> -127");
    }
    const int M = 4096, K = 4096;
    auto W = random_vec(size_t(M) * K, 80), x = random_vec(K, 81);
    std::vector<int8_t> Wq(W.size());
    std::vector<float> sw(M);
    for (int r = 0; r < M; ++r) {  // per-row (per output channel) scales
        std::vector<float> row(W.begin() + size_t(r) * K, W.begin() + size_t(r + 1) * K);
        auto qr = quantize(row, sw[r]);
        std::copy(qr.begin(), qr.end(), Wq.begin() + size_t(r) * K);
    }
    float sx = 0;
    auto xq = quantize(x, sx);

    Dev<float> dW(W), dx(x), dsw(sw), dy(M), dr(M);
    Dev<int8_t> dWq(Wq), dxq(xq);
    dy.zero();
    int blocks = ceil_div(M, 8);
    gemv_f32<<<blocks, 256>>>(dW.p, dx.p, dr.p, M, K);
    gemv_int8<<<blocks, 256>>>(dWq.p, dxq.p, dsw.p, sx, dy.p, M, K);
    CUDA_OK(cudaGetLastError());
    auto got = dy.down(), ref = dr.down();
    double max_ref = 0, max_diff = 0;
    for (int r = 0; r < M; ++r) {
        max_ref = std::max(max_ref, double(std::fabs(ref[r])));
        max_diff = std::max(max_diff, double(std::fabs(got[r] - ref[r])));
    }
    CHECK(max_diff < 0.02 * max_ref, "int8 result within 2% of the largest fp32 output");
    CHECK(max_diff > 0, "and not bit-identical (it really is quantized)");

    float tf = time_ms([&] { gemv_f32<<<blocks, 256>>>(dW.p, dx.p, dr.p, M, K); });
    float ti = time_ms([&] { gemv_int8<<<blocks, 256>>>(dWq.p, dxq.p, dsw.p, sx, dy.p, M, K); });
    std::printf("  4096 x 4096: fp32 %.3f ms (64 MB), int8 %.3f ms (16 MB), %.1fx; max error %.3f of %.2f\n", tf,
                ti, tf / ti, max_diff, max_ref);
    if (sm_version() < 61) std::printf("  (this GPU has no __dp4a: the fallback does 4 scalar multiplies)\n");
    return report("17_int8_dp4a");
}
