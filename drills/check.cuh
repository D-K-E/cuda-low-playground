// Tiny test + timing helper shared by every drill. main() runs CHECKs and calls report().
#pragma once
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

// Wrap every CUDA runtime call. After a launch: CUDA_OK(cudaGetLastError()).
#define CUDA_OK(call)                                                             \
    do {                                                                          \
        cudaError_t e_ = (call);                                                  \
        if (e_ != cudaSuccess) {                                                  \
            std::printf("CUDA error %s:%d: %s\n", __FILE__, __LINE__,             \
                        cudaGetErrorString(e_));                                  \
            std::exit(2);                                                         \
        }                                                                         \
    } while (0)

inline int g_fail = 0, g_total = 0;

#define CHECK(cond, msg)                                                          \
    do {                                                                          \
        ++g_total;                                                                \
        if (!(cond)) {                                                            \
            ++g_fail;                                                             \
            std::printf("  FAIL line %d: %s\n", __LINE__, msg);                  \
        }                                                                         \
    } while (0)

#define CHECK_NEAR(a, b, tol, msg) CHECK(std::fabs((a) - (b)) <= (tol), msg)

inline int report(const char* name) {
    if (g_fail) std::printf("%s: %d of %d checks FAILED\n", name, g_fail, g_total);
    else std::printf("%s: all %d checks passed\n", name, g_total);
    return g_fail ? 1 : 0;
}

// A drill that needs a newer GPU prints this and exits 0 (verify.sh counts it as skipped).
inline int skip(const char* name, const char* why) {
    std::printf("%s: SKIPPED (%s)\n", name, why);
    return 0;
}

inline int sm_version(int dev = 0) {
    cudaDeviceProp p{};
    CUDA_OK(cudaGetDeviceProperties(&p, dev));
    return p.major * 10 + p.minor;
}

// Peak DRAM bandwidth in GB/s: memory clock (kHz) x 2 (DDR) x bus width (bits) / 8.
inline double peak_dram_gbs(int dev = 0) {
    int clock_khz = 0, bus_bits = 0;
    CUDA_OK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrMemoryClockRate, dev));
    CUDA_OK(cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev));
    return 2.0 * clock_khz * 1e3 * (bus_bits / 8.0) / 1e9;
}

// Average milliseconds per call of f(), measured with CUDA events on stream s.
// One warm-up call first (first launch pays module loading).
template <class F>
float time_ms(F&& f, int reps = 20, cudaStream_t s = 0) {
    f();
    CUDA_OK(cudaStreamSynchronize(s));
    cudaEvent_t a, b;
    CUDA_OK(cudaEventCreate(&a));
    CUDA_OK(cudaEventCreate(&b));
    CUDA_OK(cudaEventRecord(a, s));
    for (int i = 0; i < reps; ++i) f();
    CUDA_OK(cudaEventRecord(b, s));
    CUDA_OK(cudaEventSynchronize(b));
    float ms = 0;
    CUDA_OK(cudaEventElapsedTime(&ms, a, b));
    CUDA_OK(cudaEventDestroy(a));
    CUDA_OK(cudaEventDestroy(b));
    return ms / reps;
}

inline std::vector<float> random_vec(size_t n, unsigned seed, float lo = -1.f, float hi = 1.f) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (auto& x : v) x = d(g);
    return v;
}

// max |a - b| / (1 + |b|): relative for large values, absolute near zero.
inline double max_err(const std::vector<float>& a, const std::vector<float>& b) {
    double m = 0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i)
        m = std::max(m, std::fabs(double(a[i]) - b[i]) / (1.0 + std::fabs(double(b[i]))));
    return a.size() == b.size() ? m : 1e30;
}

// Device buffer that frees itself. up() copies host -> device, down() device -> host.
template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t n_) : n(n_) { CUDA_OK(cudaMalloc(&p, n * sizeof(T))); }
    explicit Dev(const std::vector<T>& h) : Dev(h.size()) { up(h); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void up(const std::vector<T>& h) {
        CUDA_OK(cudaMemcpy(p, h.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> down() const {
        std::vector<T> h(n);
        CUDA_OK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
    void zero() { CUDA_OK(cudaMemset(p, 0, n * sizeof(T))); }
};

inline int ceil_div(long long a, long long b) { return int((a + b - 1) / b); }
