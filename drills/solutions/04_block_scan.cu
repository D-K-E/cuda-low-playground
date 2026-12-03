// 04 Inclusive scan (prefix sum) in a block: warp shuffles, then the warp totals
// ---------------------------------------------------------------------------
// WHY: Scan turns "each element depends on the previous one" into log-depth parallel work.
// You need it for stream compaction (where does my output go?), sorting, histograms, sparse
// row pointers, and recurrences (drill 22: the Mamba / SSM scan is a scan with a different
// operator). Warp level, Hillis-Steele with __shfl_up_sync:
//     for o in 1, 2, 4, 8, 16:  t = shfl_up(v, o);  if lane >= o: v += t
// Trace with 8 lanes holding 1 each (offsets 1, 2, 4):
//     start   1 1 1 1 1 1 1 1
//     o = 1   1 2 2 2 2 2 2 2
//     o = 2   1 2 3 4 4 4 4 4
//     o = 4   1 2 3 4 5 6 7 8      (lane i holds the sum of lanes 0..i)
// Block level: (1) scan inside each warp; (2) lane 31 writes its warp's TOTAL to shared[warp];
// (3) warp 0 scans those totals; (4) every thread in warp w > 0 adds the scanned total of
// warp w-1. That is the whole pattern; CUB's BlockScan is the production version.
//
// TASK:
//   warp_inclusive_scan(v): the loop above with __shfl_up_sync(0xffffffff, v, o) and lane = tid % 32.
//   block_inclusive_scan(v): __shared__ float tot[32];
//       v = warp_inclusive_scan(v); if lane == 31: tot[warp] = v; __syncthreads();
//       if warp == 0: t = lane < nwarps ? tot[lane] : 0; t = warp_inclusive_scan(t); tot[lane] = t;
//       __syncthreads(); if warp > 0: v += tot[warp - 1]; return v.
// SAY IT: "A warp scans in five shuffle steps; the block scans the 32 warp totals with one more
// warp and adds each warp's prefix back. The same skeleton works for any associative operator,
// which is how a linear recurrence becomes a parallel scan."
#include "check.cuh"

__device__ float warp_inclusive_scan(float v) {
    // SOLUTION BEGIN
    int lane = threadIdx.x % 32;
    for (int o = 1; o < 32; o *= 2) {
        float t = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += t;
    }
    return v;
    // SOLUTION END stub: return 0.f;
}

// blockDim.x must be a multiple of 32.
__device__ float block_inclusive_scan(float v) {
    // SOLUTION BEGIN
    __shared__ float tot[32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, nwarps = blockDim.x / 32;
    v = warp_inclusive_scan(v);
    if (lane == 31) tot[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = lane < nwarps ? tot[lane] : 0.f;
        t = warp_inclusive_scan(t);
        tot[lane] = t;
    }
    __syncthreads();
    if (warp > 0) v += tot[warp - 1];
    return v;
    // SOLUTION END stub: return 0.f;
}

// Given: each block scans its own segment of blockDim.x elements (segmented scan).
__global__ void scan_segments(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = i < n ? x[i] : 0.f;
    v = block_inclusive_scan(v);
    if (i < n) y[i] = v;
}

int main() {
    for (int threads : {32, 256, 1024}) {
        int n = threads * 5 - 3;  // last segment is ragged
        std::vector<float> h(n);
        for (int i = 0; i < n; ++i) h[i] = float(i % 7);  // small ints: float sums are exact
        Dev<float> x(h), y(n);
        y.zero();
        scan_segments<<<ceil_div(n, threads), threads>>>(x.p, y.p, n);
        CUDA_OK(cudaGetLastError());
        auto got = y.down();
        std::vector<float> ref(n);
        for (int i = 0; i < n; ++i) ref[i] = (i % threads ? ref[i - 1] : 0.f) + h[i];
        char msg[96];
        std::snprintf(msg, sizeof msg, "segments of %d: inclusive prefix sums exact", threads);
        CHECK(got == ref, msg);
    }
    return report("04_block_scan");
}
