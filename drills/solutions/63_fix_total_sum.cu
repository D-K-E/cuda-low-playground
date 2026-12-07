// 63 Fix it: sum of a large array (this works, but it's slow)
// ---------------------------------------------------------------------------
// WHY: Same method as drill 62: floor first (bytes / peak), then a written guess, then one
// change at a time, measuring each. This one is a classic "why is this so slow" question: the
// code is short, obviously correct, and far from the floor.
//
// TASK: total_sum / launch_total_sum start as a copy of the baseline. Make them at least 10x
//   faster, same result (within float rounding). *out is zeroed before each call by the caller.
//   You may change the kernel, the launch configuration and the number of blocks. Keep the
//   signatures. Fill in NOTES first. Hints at the bottom, only after 15 minutes stuck.
// NOTES (yours): floor = ___ ms;  slow because ___;  plan: ___;  result: ___ ms (___x)
// SAY IT: "Every element did an atomicAdd on the same address, so sixteen million updates were
// serialised on one memory location. I reduce inside each warp with shuffles, then inside the
// block, and do one atomic per block, with a grid-stride loop so a few blocks per SM cover the
// array. Note the result can differ in the last bits between runs: atomics change the order."
#include "check.cuh"

// Given: the original code.
__global__ void total_sum_baseline(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(out, x[i]);
}

void launch_total_sum_baseline(const float* x, float* out, int n) {
    total_sum_baseline<<<ceil_div(n, 256), 256>>>(x, out, n);
}

// SOLUTION BEGIN
__global__ void total_sum(const float* x, float* out, int n) {
    __shared__ float warp_sums[32];
    float s = 0.f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) s += x[i];
    for (int o = 16; o > 0; o /= 2) s += __shfl_down_sync(0xffffffffu, s, o);
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (lane == 0) warp_sums[warp] = s;
    __syncthreads();
    if (warp == 0) {
        s = lane < int(blockDim.x) / 32 ? warp_sums[lane] : 0.f;
        for (int o = 16; o > 0; o /= 2) s += __shfl_down_sync(0xffffffffu, s, o);
        if (lane == 0) atomicAdd(out, s);  // one atomic per block
    }
}

void launch_total_sum(const float* x, float* out, int n) {
    int sms = 0;
    CUDA_OK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    int blocks = std::min(ceil_div(n, 256), sms * 8);  // a few blocks per SM, grid-stride for the rest
    total_sum<<<blocks, 256>>>(x, out, n);
}
// SOLUTION ELSE
__global__ void total_sum(const float* x, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(out, x[i]);
}

void launch_total_sum(const float* x, float* out, int n) {
    total_sum<<<ceil_div(n, 256), 256>>>(x, out, n);
}
// SOLUTION END

float run(void (*f)(const float*, float*, int), const float* x, Dev<float>& out, int n) {
    out.zero();
    f(x, out.p, n);
    CUDA_OK(cudaGetLastError());
    return out.down()[0];
}

int main() {
    for (int n : {1, 1000, 123457}) {
        auto h = random_vec(n, 630 + n);
        double ref = 0, mag = 0;
        for (float v : h) ref += v, mag += std::fabs(v);
        Dev<float> x(h), out(1);
        float got = run(launch_total_sum, x.p, out, n);
        CHECK(std::fabs(got - ref) <= 1e-5 * mag + 1e-6, "small sizes match the CPU (1, 1000, 123457)");
    }
    {
        int n = 1 << 24;
        auto h = random_vec(n, 631);
        double ref = 0, mag = 0;
        for (float v : h) ref += v, mag += std::fabs(v);
        Dev<float> x(h), out(1);
        float got = run(launch_total_sum, x.p, out, n);
        CHECK(std::fabs(got - ref) <= 1e-5 * mag, "2^24 elements: matches the CPU");
        float tb = time_ms([&] { out.zero(); launch_total_sum_baseline(x.p, out.p, n); }, 5);
        float tm = time_ms([&] { out.zero(); launch_total_sum(x.p, out.p, n); }, 5);
        CUDA_OK(cudaGetLastError());
        double bytes = double(n) * 4, peak = peak_dram_gbs();
        std::printf("  2^24 floats (%.0f MB). Floor at peak %.0f GB/s: %.3f ms\n", bytes / 1e6, peak,
                    bytes / peak / 1e6);
        std::printf("  baseline %8.3f ms  %6.1f GB/s\n", tb, bytes / tb / 1e6);
        std::printf("  yours    %8.3f ms  %6.1f GB/s  (%.1fx)\n", tm, bytes / tm / 1e6, tb / tm);
        CHECK(tb / tm >= 10.0, "at least 10x faster than the baseline");
    }
    return report("63_fix_total_sum");
}

// HINTS (only after 15 minutes stuck)
// 1. How many threads update the SAME address? What does the hardware have to do with them?
// 2. Let each thread first add up many elements in a register (a grid-stride loop), so there
//    are far fewer partial sums than elements.
// 3. Combine the 32 partial sums of a warp with __shfl_down_sync (drill 03), then the warps of a
//    block through a small __shared__ array, then ONE atomicAdd per block.
// 4. With a grid-stride loop you choose the grid: a few blocks per SM (cudaDevAttrMultiProcessorCount).
