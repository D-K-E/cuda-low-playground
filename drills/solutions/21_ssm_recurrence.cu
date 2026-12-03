// 21 State space models (Mamba): the linear recurrence, parallel over channels, sequential in time
// ---------------------------------------------------------------------------
// WHY: A diagonal SSM layer (S4D, Mamba's selective scan) runs, per channel c (for Mamba: per
// (batch, d_inner, d_state) triple, so thousands of channels):
//     h_t = a_t * h_{t-1} + b_t          a_t = exp(dt_t * A) in (0, 1),  b_t = dt_t * B_t * x_t
//     y_t = C_t . h_t  (here y_t = h_t to keep the drill small)
// Channels are independent, so the easy parallelism is one thread per channel with a loop over
// time. Then the LAYOUT must put channels next to each other: time-major [T][C], so at step t
// the warp reads a[t*C + c .. c+31], one coalesced line. Channel-major [C][T] makes the same
// warp read 32 addresses T floats apart.
// Inference has two modes:
//   - prefill (a whole sequence): this loop, or drill 22's parallel scan when T is long and
//     there are too few channels to fill the GPU;
//   - decode (one new token): ONE step h = a*h + b per channel with the state kept on the GPU
//     between calls: O(1) per token, unlike attention's growing KV cache. It is a tiny,
//     memory-bound kernel: launch overhead (drill 06) and state layout dominate.
//
// TASK: ssm_time_major(a, b, h, T, C): c = global tid; return if c >= C; float s = 0;
//   for t < T: s = a[t*C + c] * s + b[t*C + c]; h[t*C + c] = s.
// SAY IT: "The SSM recurrence is independent per channel, so I parallelise over channels and
// loop over time, with a time-major layout so each step is a coalesced read. For decode it is a
// single state update per token; for long prefill with few channels I switch to a parallel scan."
#include "check.cuh"

__global__ void ssm_time_major(const float* a, const float* b, float* h, int T, int C) {
    // SOLUTION BEGIN
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s = 0.f;
    for (int t = 0; t < T; ++t) {
        s = a[size_t(t) * C + c] * s + b[size_t(t) * C + c];
        h[size_t(t) * C + c] = s;
    }
    // SOLUTION END stub:
}

// Given: channel-major layout [C][T].
__global__ void ssm_channel_major(const float* a, const float* b, float* h, int T, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s = 0.f;
    for (int t = 0; t < T; ++t) {
        s = a[size_t(c) * T + t] * s + b[size_t(c) * T + t];
        h[size_t(c) * T + t] = s;
    }
}

int main() {
    const int T = 1024, C = 8192;
    auto a = random_vec(size_t(T) * C, 120, 0.9f, 1.0f), b = random_vec(size_t(T) * C, 121);
    std::vector<float> ref(a.size());
    for (int c = 0; c < C; ++c) {
        double s = 0;
        for (int t = 0; t < T; ++t) {
            s = double(a[size_t(t) * C + c]) * s + b[size_t(t) * C + c];
            ref[size_t(t) * C + c] = float(s);
        }
    }
    std::vector<float> aT(a.size()), bT(b.size());  // channel-major copies
    for (int t = 0; t < T; ++t)
        for (int c = 0; c < C; ++c) aT[size_t(c) * T + t] = a[size_t(t) * C + c], bT[size_t(c) * T + t] = b[size_t(t) * C + c];

    Dev<float> da(a), db(b), dh(a.size()), daT(aT), dbT(bT), dhT(a.size());
    dh.zero();
    auto tm = [&] { ssm_time_major<<<ceil_div(C, 128), 128>>>(da.p, db.p, dh.p, T, C); };
    auto cm = [&] { ssm_channel_major<<<ceil_div(C, 128), 128>>>(daT.p, dbT.p, dhT.p, T, C); };
    tm();
    CUDA_OK(cudaGetLastError());
    CHECK(max_err(dh.down(), ref) < 1e-4, "time-major recurrence matches the CPU (double) reference");

    float t1 = time_ms(tm, 10), t2 = time_ms(cm, 10);
    double bytes = 3.0 * T * C * 4;
    std::printf("  T = %d, C = %d: channel-major %.3f ms, time-major %.3f ms (%.0f GB/s)\n", T, C, t2, t1,
                bytes / t1 / 1e6);
    return report("21_ssm_recurrence");
}
