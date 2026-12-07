// 66 Fix it: refactor a three-kernel layer into one (it works, but it's slow and wasteful)
// ---------------------------------------------------------------------------
// WHY: Code that grew step by step: someone added an affine kernel, then a ReLU kernel, then a
// scale kernel, each with its own temporary buffer, and allocates the temporaries on every
// call. Each kernel is "fine" on its own; together they move 3x the bytes they need and pay for
// cudaMalloc/cudaFree each time. This is half refactoring, half optimization: the result must
// be simpler AND faster. Floor: one read of x and one write of y.
//
// TASK: forward() starts as a copy of forward_baseline(). Make it at least 2.5x faster, same result:
//   y = scale * max(x * a + b, 0). Keep forward's signature. When you're done, forward should
//   have no temporary buffers and no cudaMalloc/cudaFree. Fill in NOTES first. Hints at the bottom.
// NOTES (yours): floor = ___ ms;  baseline moves ___ bytes and also ___;  plan: ___;  result: ___
// SAY IT: "The layer was three elementwise kernels with temporaries allocated on every call, so it
// moved three times the bytes and paid for allocation each time. I fused it into one kernel that
// reads x once and writes y once, with no temporaries. Elementwise chains are memory-bound, so
// the time follows the bytes; it's the same idea as a fused GEMM epilogue."
#include "check.cuh"

struct Params {
    float a, b, scale;
};

__global__ void affine_kernel(const float* x, float* t, int n, float a, float b) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) t[i] = x[i] * a + b;
}
__global__ void relu_kernel(const float* t, float* u, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) u[i] = fmaxf(t[i], 0.f);
}
__global__ void scale_kernel(const float* u, float* y, int n, float s) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = u[i] * s;
}

// Given: the original code.
void forward_baseline(const float* x, float* y, int n, Params p) {
    float *t, *u;
    CUDA_OK(cudaMalloc(&t, size_t(n) * sizeof(float)));
    CUDA_OK(cudaMalloc(&u, size_t(n) * sizeof(float)));
    affine_kernel<<<ceil_div(n, 256), 256>>>(x, t, n, p.a, p.b);
    relu_kernel<<<ceil_div(n, 256), 256>>>(t, u, n);
    scale_kernel<<<ceil_div(n, 256), 256>>>(u, y, n, p.scale);
    CUDA_OK(cudaFree(t));
    CUDA_OK(cudaFree(u));
}

// SOLUTION BEGIN
__global__ void fused_kernel(const float* x, float* y, int n, Params p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float t = x[i] * p.a + p.b;  // same operations, same order as the three kernels
        y[i] = fmaxf(t, 0.f) * p.scale;
    }
}

void forward(const float* x, float* y, int n, Params p) {
    fused_kernel<<<ceil_div(n, 256), 256>>>(x, y, n, p);
}
// SOLUTION ELSE
void forward(const float* x, float* y, int n, Params p) {
    float *t, *u;
    CUDA_OK(cudaMalloc(&t, size_t(n) * sizeof(float)));
    CUDA_OK(cudaMalloc(&u, size_t(n) * sizeof(float)));
    affine_kernel<<<ceil_div(n, 256), 256>>>(x, t, n, p.a, p.b);
    relu_kernel<<<ceil_div(n, 256), 256>>>(t, u, n);
    scale_kernel<<<ceil_div(n, 256), 256>>>(u, y, n, p.scale);
    CUDA_OK(cudaFree(t));
    CUDA_OK(cudaFree(u));
}
// SOLUTION END

int main() {
    Params p{1.5f, -0.25f, 2.0f};
    {
        int n = 100003;
        auto h = random_vec(n, 660);
        std::vector<float> ref(n);
        for (int i = 0; i < n; ++i) ref[i] = std::max(h[i] * p.a + p.b, 0.f) * p.scale;
        Dev<float> x(h), y(n);
        y.zero();
        forward(x.p, y.p, n, p);
        CUDA_OK(cudaGetLastError());
        CHECK(max_err(y.down(), ref) < 1e-6, "100003 elements: y = scale * max(x*a + b, 0)");
    }
    {
        int n = 1 << 24;
        auto h = random_vec(n, 661);
        Dev<float> x(h), y0(n), y1(n);
        float tb = time_ms([&] { forward_baseline(x.p, y0.p, n, p); }, 10);
        float tm = time_ms([&] { forward(x.p, y1.p, n, p); }, 10);
        CUDA_OK(cudaGetLastError());
        CHECK(max_err(y1.down(), y0.down()) < 1e-6, "2^24 elements: same result as the baseline");
        double bytes = 2.0 * n * 4, peak = peak_dram_gbs();
        std::printf("  2^24 floats. Floor (read x + write y at %.0f GB/s): %.3f ms\n", peak, bytes / peak / 1e6);
        std::printf("  baseline %7.3f ms\n", tb);
        std::printf("  yours    %7.3f ms  (%.1fx, %.0f%% of the floor)\n", tm, tb / tm, 100 * bytes / peak / 1e6 / tm);
        CHECK(tb / tm >= 2.5, "at least 2.5x faster than the baseline");
    }
    return report("66_fix_fuse_elementwise");
}

// HINTS (only after 15 minutes stuck)
// 1. Count bytes: each kernel reads one array and writes one. How many arrays of n floats cross
//    DRAM in total, versus the minimum (read x, write y)?
// 2. What do cudaMalloc and cudaFree cost, and do they synchronise? (They're slow; time one.)
// 3. Do all three operations on the value while it's in a register: one kernel, no temporaries.
// 4. Afterwards, affine/relu/scale kernels are unused: say what you'd do with them in a real repo.
