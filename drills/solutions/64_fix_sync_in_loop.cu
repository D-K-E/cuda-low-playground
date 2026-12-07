// 64 Fix it: a time-stepping loop that waits for the GPU every step (this works, but it's slow)
// ---------------------------------------------------------------------------
// WHY: Not every slow program has a slow kernel. Here each step's kernel takes a few
// microseconds, but the host loop copies one number back after every step to check for NaN, and
// a device-to-host copy waits for the GPU to finish. So the CPU and GPU take turns idling:
// launch, wait, copy, check, launch... A profiler timeline (nsys) shows it as tiny kernels with
// gaps between them; without a profiler, compare the loop's time with (steps x kernel time).
//
// TASK: run() starts as a copy of run_baseline(). Make it at least 2x faster for 1000 steps of
//   n = 4096. Rules, as a real system would have them:
//     - the final x must be the same as the baseline's;
//     - it returns the number of steps actually executed;
//     - if x[0] becomes NaN or infinite, it must stop within 50 steps of that happening.
//   step_kernel is fine as it is. Fill in NOTES first. Hints at the bottom.
// NOTES (yours): kernel time ___ us x 1000 = ___ ms;  loop takes ___ ms because ___;  plan: ___
// SAY IT: "The kernels were tiny but the loop synchronised every step to check for divergence,
// so the GPU sat idle between launches. I check every N steps instead, which keeps the launches
// queued, and bound how late a NaN is detected. If the step is fixed, capturing the N steps in
// a CUDA graph removes most of the remaining launch cost."
#include "check.cuh"

__global__ void step_kernel(float* x, int n, float a, float b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = a * x[i] + b;
}

// Given: the original loop.
int run_baseline(float* d_x, int n, int steps) {
    for (int s = 0; s < steps; ++s) {
        step_kernel<<<ceil_div(n, 256), 256>>>(d_x, n, 0.999f, 0.001f);
        float probe;
        CUDA_OK(cudaMemcpy(&probe, d_x, sizeof(float), cudaMemcpyDeviceToHost));  // waits for the GPU
        if (!std::isfinite(probe)) return s + 1;
    }
    return steps;
}

// SOLUTION BEGIN
int run(float* d_x, int n, int steps) {
    const int every = 50;  // detect a NaN at most 50 steps late
    for (int s = 0; s < steps; ++s) {
        step_kernel<<<ceil_div(n, 256), 256>>>(d_x, n, 0.999f, 0.001f);
        if ((s + 1) % every == 0 || s + 1 == steps) {
            float probe;
            CUDA_OK(cudaMemcpy(&probe, d_x, sizeof(float), cudaMemcpyDeviceToHost));
            if (!std::isfinite(probe)) return s + 1;
        }
    }
    return steps;
}
// SOLUTION ELSE
int run(float* d_x, int n, int steps) {
    for (int s = 0; s < steps; ++s) {
        step_kernel<<<ceil_div(n, 256), 256>>>(d_x, n, 0.999f, 0.001f);
        float probe;
        CUDA_OK(cudaMemcpy(&probe, d_x, sizeof(float), cudaMemcpyDeviceToHost));
        if (!std::isfinite(probe)) return s + 1;
    }
    return steps;
}
// SOLUTION END

int main() {
    const int n = 4096, steps = 1000;
    auto h = random_vec(n, 640);
    {
        Dev<float> a(h), b(h);
        int sa = run_baseline(a.p, n, steps), sb = run(b.p, n, steps);
        CUDA_OK(cudaGetLastError());
        CHECK(sb == steps && sa == steps, "a normal run executes all 1000 steps");
        CHECK(max_err(b.down(), a.down()) == 0, "same final x as the baseline");
    }
    {
        auto bad = h;
        bad[0] = NAN;
        Dev<float> x(bad);
        int s = run(x.p, n, steps);
        CUDA_OK(cudaGetLastError());
        CHECK(s >= 1 && s <= 50, "x[0] is NaN from the start: must stop within 50 steps");
        std::printf("  NaN from step 1: stopped after %d steps\n", s);
    }
    {
        Dev<float> x(h);
        float tk = time_ms([&] { step_kernel<<<ceil_div(n, 256), 256>>>(x.p, n, 0.999f, 0.001f); }, 200);
        float tb = time_ms([&] { run_baseline(x.p, n, steps); }, 3);
        float tm = time_ms([&] { run(x.p, n, steps); }, 3);
        CUDA_OK(cudaGetLastError());
        std::printf("  one step kernel %.1f us -> 1000 steps of pure kernel time: %.2f ms\n", 1e3 * tk, tk * steps);
        std::printf("  baseline loop %7.2f ms\n", tb);
        std::printf("  your loop     %7.2f ms  (%.1fx)\n", tm, tb / tm);
        CHECK(tb / tm >= 2.0, "at least 2x faster than the baseline");
    }
    return report("64_fix_sync_in_loop");
}

// HINTS (only after 15 minutes stuck)
// 1. Which line makes the CPU wait for the GPU? (A device-to-host cudaMemcpy synchronises.)
// 2. Kernel launches on one stream run in order, so you don't need to wait between them.
// 3. The rule only says "within 50 steps": check every 50 steps (and at the last step).
// 4. Further: capture 50 steps in a CUDA graph (drill 06) and launch the graph 20 times.
