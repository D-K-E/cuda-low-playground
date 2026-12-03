// 16 Mixed precision: store in fp16, ACCUMULATE in fp32
// ---------------------------------------------------------------------------
// WHY: fp16 halves the bytes (drill 13: at batch 1 that halves the time) and runs on Tensor
// Cores. But fp16 has an 11-bit significand: the spacing between neighbours is
//     2^(e - 10):  at 1 it is 0.001, at 512 it is 0.5, at 1024 it is 1; the max is 65504.
// A term smaller than HALF the spacing rounds away. Add 4096 products averaging 0.25 (real
// sum ~1024) in fp16: past 256 the spacing is 0.25, so small terms start to vanish; past 512
// the spacing is 0.5 and every term below 0.25 vanishes. The sum falls behind: ~925 instead of
// ~999 for the data below, 7% low ("stagnation"); fp32 accumulation of the SAME fp16 inputs
// is off by ~1e-7. The error grows with length: a longer sum stops growing altogether. bf16 keeps fp32's exponent range (no overflow at
// 65504) but has only 8 significand bits: even worse for accumulation, fine for storage.
// Rule: store weights/activations in fp16/bf16 (or int8, drill 17), accumulate in fp32,
// keep reductions (softmax sums, LayerNorm variance) in fp32. That is what Tensor Cores do
// with fp16 inputs and fp32 accumulators (drill 18).
//
// TASK: dot_mixed(a, b, n, out): ONE block of 256 threads, n even, a and b are __half:
//   a2 = (const __half2*)a, b2 = (const __half2*)b;  float acc = 0;
//   for i = tid; i < n/2; i += 256: float2 fa = __half22float2(a2[i]), fb = __half22float2(b2[i]);
//                                   acc += fa.x * fb.x + fa.y * fb.y;
//   acc = block_sum(acc) (given); thread 0 writes *out = acc.
// SAY IT: "fp16 has about three decimal digits, so a long fp16 accumulation stagnates once the
// sum is large compared to the terms. I keep storage in fp16 or bf16 for bandwidth and Tensor
// Cores, but accumulate and reduce in fp32."
#include <cuda_fp16.h>

#include "check.cuh"

__device__ float warp_sum(float v) {
    for (int o = 16; o > 0; o /= 2) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}
__device__ float block_sum(float v) {
    __shared__ float part[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    v = threadIdx.x < blockDim.x / 32 ? part[lane] : 0.f;
    return warp_sum(v);  // meaningful in warp 0
}

// Given: what NOT to do. One thread, fp16 accumulator.
__global__ void dot_fp16_acc(const __half* a, const __half* b, int n, float* out) {
    __half acc = __float2half(0.f);
    for (int i = 0; i < n; ++i) acc = __hadd(acc, __hmul(a[i], b[i]));
    *out = __half2float(acc);
}

__global__ void dot_mixed(const __half* a, const __half* b, int n, float* out) {
    // SOLUTION BEGIN
    const __half2* a2 = reinterpret_cast<const __half2*>(a);
    const __half2* b2 = reinterpret_cast<const __half2*>(b);
    float acc = 0.f;
    for (int i = threadIdx.x; i < n / 2; i += blockDim.x) {
        float2 fa = __half22float2(a2[i]), fb = __half22float2(b2[i]);
        acc += fa.x * fb.x + fa.y * fb.y;
    }
    acc = block_sum(acc);
    if (threadIdx.x == 0) *out = acc;
    // SOLUTION END stub:
}

int main() {
    const int n = 4096;
    auto fa = random_vec(n, 70, 0.f, 1.f), fb = random_vec(n, 71, 0.f, 1.f);
    std::vector<__half> ha(n), hb(n);
    double exact = 0;  // exact dot of the fp16-ROUNDED inputs, so only accumulation error remains
    for (int i = 0; i < n; ++i) {
        ha[i] = __float2half(fa[i]);
        hb[i] = __float2half(fb[i]);
        exact += double(__half2float(ha[i])) * __half2float(hb[i]);
    }
    Dev<__half> da(ha), db(hb);
    Dev<float> out(1);
    out.zero();
    dot_mixed<<<1, 256>>>(da.p, db.p, n, out.p);
    CUDA_OK(cudaGetLastError());
    double mixed = out.down()[0];
    dot_fp16_acc<<<1, 1>>>(da.p, db.p, n, out.p);
    CUDA_OK(cudaGetLastError());
    double h16 = out.down()[0];

    double rel_mixed = std::fabs(mixed - exact) / exact, rel_h16 = std::fabs(h16 - exact) / exact;
    CHECK(rel_mixed < 1e-5, "fp16 inputs, fp32 accumulation: relative error < 1e-5");
    CHECK(rel_h16 > 1e-3, "fp16 accumulation really is worse (sanity check of the demo)");
    std::printf("  exact %.4f | fp32 accumulate %.4f (rel err %.1e) | fp16 accumulate %.4f (rel err %.1e)\n",
                exact, mixed, rel_mixed, h16, rel_h16);
    std::printf("  fp16 spacing at 1024 is %.3f; at 2048 it is %.3f\n",
                __half2float(__float2half(1025.f)) - 1024.f, __half2float(__float2half(2050.f)) - 2048.f);
    return report("16_mixed_precision");
}
