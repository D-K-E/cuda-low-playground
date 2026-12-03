// 57 Numerical methods: Kahan (compensated) summation keeps the bits fp32 throws away
// ---------------------------------------------------------------------------
// WHY: fp32 has 24 bits of mantissa. Adding a small number to a large running total rounds the
// small one to the total's grid: at s = 2^20 the spacing (ulp) is 0.125, so adding 0.03 does
// NOTHING, every time:
//     s = 1048576 + 0.03 -> 1048576     (x 16383 values of ~0.03: ~490 silently lost)
// Kahan keeps the lost low part in a second float c and feeds it back:
//     y = x - c;  t = s + y;  c = (t - s) - y;  s = t;
// (t - s) is what actually got added; minus y leaves minus the part that was lost. Once the
// lost pieces add up to more than half an ulp, they enter s. Error: O(1) ulps instead of O(n).
// Where it matters on a GPU: any long SEQUENTIAL per-thread accumulation (a thread summing a
// long chunk, a running state over time like drill 21, PnL / risk totals). A tree reduction
// (drill 03) is already pairwise: error grows with log n, not n. And fp64 on a T4 runs at
// 1/32 of the fp32 rate, so Kahan in fp32 is usually cheaper than switching to double.
// Don't compile it with flags that reassociate floating point (it relies on the exact order).
//
// TASK: sum_kahan(x, out, T, L): thread tid < T sums x[k * T + tid] for k < L (interleaved, so
//       the warp's loads are coalesced) with Kahan as above; out[tid] = s.
//       sum_naive (given) is the same loop with s += x.
// SAY IT: "Long sequential sums in fp32 lose small terms once the total is large: the error grows
// with n. I use Kahan compensation, which carries the rounding error in a second float, or
// restructure the sum pairwise as a tree. It's cheaper than fp64 on most GPUs."
#include "check.cuh"

// Given: plain running sum.
__global__ void sum_naive(const float* x, float* out, int T, int L) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= T) return;
    float s = 0.f;
    for (int k = 0; k < L; ++k) s += x[size_t(k) * T + tid];
    out[tid] = s;
}

__global__ void sum_kahan(const float* x, float* out, int T, int L) {
    // SOLUTION BEGIN
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= T) return;
    float s = 0.f, c = 0.f;
    for (int k = 0; k < L; ++k) {
        float y = x[size_t(k) * T + tid] - c;
        float t = s + y;
        c = (t - s) - y;
        s = t;
    }
    out[tid] = s;
    // SOLUTION END stub:
}

int main() {
    const int T = 1024, L = 16384;
    // Each thread's series: one large value (2^20) first, then many small ones in [0.01, 0.05].
    auto x = random_vec(size_t(T) * L, 570, 0.01f, 0.05f);
    for (int t = 0; t < T; ++t) x[t] = 1048576.f;  // k = 0 row
    std::vector<double> ref(T, 0.0);
    for (int k = 0; k < L; ++k)
        for (int t = 0; t < T; ++t) ref[t] += x[size_t(k) * T + t];
    Dev<float> dx(x), dn(T), dk(T);
    dk.zero();
    sum_naive<<<ceil_div(T, 256), 256>>>(dx.p, dn.p, T, L);
    sum_kahan<<<ceil_div(T, 256), 256>>>(dx.p, dk.p, T, L);
    CUDA_OK(cudaGetLastError());
    auto n = dn.down(), k = dk.down();
    double en = 0, ek = 0;
    for (int t = 0; t < T; ++t) {
        en = std::max(en, std::fabs(n[t] - ref[t]) / ref[t]);
        ek = std::max(ek, std::fabs(k[t] - ref[t]) / ref[t]);
    }
    CHECK(en > 1e-4, "the given naive sum really does lose the small terms (sanity check of the data)");
    CHECK(ek < 1e-6, "Kahan: relative error at the fp32 rounding level");
    float tn = time_ms([&] { sum_naive<<<ceil_div(T, 256), 256>>>(dx.p, dn.p, T, L); });
    float tk = time_ms([&] { sum_kahan<<<ceil_div(T, 256), 256>>>(dx.p, dk.p, T, L); });
    std::printf("  %d threads x %d terms, 2^20 then small values: max relative error\n", T, L);
    std::printf("    naive %.2e (%.3f ms)   Kahan %.2e (%.3f ms)\n", en, tn, ek, tk);
    return report("57_compensated_sum");
}
