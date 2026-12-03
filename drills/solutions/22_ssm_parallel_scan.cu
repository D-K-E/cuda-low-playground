// 22 The SSM recurrence as a parallel scan: an associative operator on (a, b) pairs
// ---------------------------------------------------------------------------
// WHY: With few channels and a long sequence, drill 21's one-thread-per-channel loop leaves
// most of the GPU idle. The step h -> a*h + b is an affine map, and composing two of them is
// again one (first (a1, b1), then (a2, b2)):
//     h -> a2*(a1*h + b1) + b2 = (a1*a2)*h + (a2*b1 + b2)
//     so  (a1, b1) . (a2, b2) = (a1*a2, a2*b1 + b2)       associative -> any scan works (drill 04)
// Trace: steps (0.5, 1), (0.5, 2) from h = 0:
//     sequential: h1 = 1, h2 = 0.5*1 + 2 = 2.5
//     composed:   (0.25, 0.5*1 + 2) = (0.25, 2.5)  ->  h2 = 0.25*0 + 2.5 = 2.5
// One warp per channel, T = 32*k, lane l owns steps [l*k, (l+1)*k):
//   1. each lane composes its own k steps into one pair (A, B)      (sequential, k steps)
//   2. warp inclusive scan of the pairs with the operator above     (5 shuffle steps)
//      -> lane l's B is h at the END of its chunk (starting from h = 0)
//   3. carry-in = lane l-1's scanned B (0 for lane 0)
//   4. each lane reruns its k steps from the carry-in and writes h  (sequential, k steps)
// Work is ~2x the sequential loop, depth is 2k + 5 instead of T. Mamba's kernel does this with
// the chunk in shared memory and the scan over a block. Numerics: products of many a < 1
// underflow toward 0, which is harmless here; log-space is the fix when it isn't.
//
// TASK:
//   combine(A, B, Ap, Bp) for "(Ap, Bp) first, then (A, B)": B = A*Bp + B; A = A*Ap (this order!).
//   ssm_scan_warp(a, b, h, T, C), layout channel-major [C][T]: warp w = channel (return if >= C);
//     k = T/32, base = c*T + lane*k;
//     step 1: A = 1, B = 0; for j < k: B = a[base+j]*B + b[base+j]; A = a[base+j]*A;
//     step 2: for o = 1, 2, 4, 8, 16: Ap = shfl_up(A, o), Bp = shfl_up(B, o); if lane >= o: combine(A, B, Ap, Bp);
//     step 3: carry = shfl_up(B, 1); if lane == 0: carry = 0;
//     step 4: s = carry; for j < k: s = a[base+j]*s + b[base+j]; h[base+j] = s.
// SAY IT: "Composing two affine steps gives another affine step, so the recurrence is a scan with
// operator (a1, b1) then (a2, b2) = (a1 a2, a2 b1 + b2). Each lane composes its chunk, the warp
// scans the chunk summaries, and each lane replays its chunk from the carried-in state."
#include "check.cuh"

__device__ void combine(float& A, float& B, float Ap, float Bp) {
    // SOLUTION BEGIN
    B = A * Bp + B;
    A = A * Ap;
    // SOLUTION END stub:
}

__global__ void ssm_scan_warp(const float* a, const float* b, float* h, int T, int C) {
    // SOLUTION BEGIN
    int c = (blockIdx.x * blockDim.x + threadIdx.x) / 32, lane = threadIdx.x % 32;
    if (c >= C) return;
    int k = T / 32;
    size_t base = size_t(c) * T + size_t(lane) * k;
    float A = 1.f, B = 0.f;
    for (int j = 0; j < k; ++j) {
        B = a[base + j] * B + b[base + j];
        A = a[base + j] * A;
    }
    for (int o = 1; o < 32; o *= 2) {
        float Ap = __shfl_up_sync(0xffffffffu, A, o);
        float Bp = __shfl_up_sync(0xffffffffu, B, o);
        if (lane >= o) combine(A, B, Ap, Bp);
    }
    float carry = __shfl_up_sync(0xffffffffu, B, 1);
    if (lane == 0) carry = 0.f;
    float s = carry;
    for (int j = 0; j < k; ++j) {
        s = a[base + j] * s + b[base + j];
        h[base + j] = s;
    }
    // SOLUTION END stub:
}

// Given: drill 21's sequential loop, channel-major.
__global__ void ssm_sequential(const float* a, const float* b, float* h, int T, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s = 0.f;
    for (int t = 0; t < T; ++t) {
        s = a[size_t(c) * T + t] * s + b[size_t(c) * T + t];
        h[size_t(c) * T + t] = s;
    }
}

std::vector<float> cpu_ref(const std::vector<float>& a, const std::vector<float>& b, int T, int C) {
    std::vector<float> h(a.size());
    for (int c = 0; c < C; ++c) {
        double s = 0;
        for (int t = 0; t < T; ++t) {
            s = double(a[size_t(c) * T + t]) * s + b[size_t(c) * T + t];
            h[size_t(c) * T + t] = float(s);
        }
    }
    return h;
}

void launch_scan(const float* a, const float* b, float* h, int T, int C) {
    ssm_scan_warp<<<ceil_div(C * 32, 128), 128>>>(a, b, h, T, C);
}

int main() {
    {   // the trace: two steps per lane would need T = 64; check the first two outputs
        int T = 64, C = 1;
        std::vector<float> a(T, 0.5f), b(T, 0.f);
        b[0] = 1.f, b[1] = 2.f;
        Dev<float> da(a), db(b), dh(T);
        dh.zero();
        launch_scan(da.p, db.p, dh.p, T, C);
        CUDA_OK(cudaGetLastError());
        auto h = dh.down();
        CHECK(h[0] == 1.f && h[1] == 2.5f && h[2] == 1.25f, "trace: h = 1, 2.5, 1.25, ...");
    }
    for (int T : {96, 4096}) {
        int C = 48;
        auto a = random_vec(size_t(T) * C, 130 + T, 0.9f, 1.0f), b = random_vec(size_t(T) * C, 131 + T);
        Dev<float> da(a), db(b), dh(a.size());
        dh.zero();
        launch_scan(da.p, db.p, dh.p, T, C);
        CUDA_OK(cudaGetLastError());
        char msg[64];
        std::snprintf(msg, sizeof msg, "T = %d, 48 channels: scan == sequential reference", T);
        CHECK(max_err(dh.down(), cpu_ref(a, b, T, C)) < 1e-4, msg);
    }
    {   // few channels, long sequence: where the scan pays off
        int T = 32768, C = 64;
        auto a = random_vec(size_t(T) * C, 140, 0.9f, 1.0f), b = random_vec(size_t(T) * C, 141);
        Dev<float> da(a), db(b), dh(a.size()), dr(a.size());
        float ts = time_ms([&] { ssm_sequential<<<1, C>>>(da.p, db.p, dr.p, T, C); }, 5);
        float tp = time_ms([&] { launch_scan(da.p, db.p, dh.p, T, C); }, 5);
        CUDA_OK(cudaGetLastError());
        CHECK(max_err(dh.down(), dr.down()) < 1e-4, "T = 32768: scan == sequential kernel");
        std::printf("  T = %d, C = %d: sequential (64 threads) %.3f ms, warp scan (2048 threads) %.3f ms\n", T, C,
                    ts, tp);
    }
    return report("22_ssm_parallel_scan");
}
