#pragma once
// Small helpers shared by the test harnesses: random data, device upload,
// correctness check against a CPU reference, and timing.
#include "check.cuh"
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <random>
#include <vector>

// number of timed launches; override with `REPS=1 ./prog` (useful under ncu)
inline int default_reps() {
  const char *e = std::getenv("REPS");
  return e ? std::atoi(e) : 20;
}

inline std::vector<float> random_vec(size_t n, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> d(-1.f, 1.f);
  std::vector<float> v(n);
  for (auto &x : v) x = d(rng);
  return v;
}

inline float *to_device(const std::vector<float> &h) {
  float *d = nullptr;
  CHECK(cudaMalloc(&d, h.size() * sizeof(float)));
  CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
  return d;
}

inline float *device_alloc(size_t n) {
  float *d = nullptr;
  CHECK(cudaMalloc(&d, n * sizeof(float)));
  return d;
}

// average ms per launch (one warm-up launch first)
template <typename F> float time_ms(F launch, int reps = -1) {
  if (reps < 0) reps = default_reps();
  launch();
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  cudaEvent_t a, b;
  CHECK(cudaEventCreate(&a));
  CHECK(cudaEventCreate(&b));
  CHECK(cudaEventRecord(a));
  for (int i = 0; i < reps; i++) launch();
  CHECK(cudaEventRecord(b));
  CHECK(cudaEventSynchronize(b));
  CHECK(cudaGetLastError());
  float ms = 0.f;
  CHECK(cudaEventElapsedTime(&ms, a, b));
  CHECK(cudaEventDestroy(a));
  CHECK(cudaEventDestroy(b));
  return ms / reps;
}

// Fill d_out with `poison_byte` (0xFF -> NaN floats, so cells a kernel forgets to
// write are caught; 0x00 for kernels that only write the interior), run once,
// compare with `ref`, then time. Returns true when every element is within
// 1e-4 + 1e-4*|ref| (NaN counts as a mismatch).
template <typename F>
bool check_and_time(const char *name, float *d_out, const std::vector<float> &ref,
                    double flops, double bytes, int poison_byte, F launch) {
  const size_t n = ref.size();
  CHECK(cudaMemset(d_out, poison_byte, n * sizeof(float)));
  launch();
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  std::vector<float> got(n);
  CHECK(cudaMemcpy(got.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
  size_t bad = n, nbad = 0;
  for (size_t i = 0; i < n; i++) {
    float e = std::fabs(got[i] - ref[i]);
    if (!(e <= 1e-4f + 1e-4f * std::fabs(ref[i]))) {
      if (bad == n) bad = i;
      nbad++;
    }
  }
  if (bad != n) {
    std::printf("%-34s FAIL  %zu/%zu wrong, first at %zu: got %g want %g\n", name,
                nbad, n, bad, got[bad], ref[bad]);
    return false;
  }
  float ms = time_ms(launch);
  std::printf("%-34s ok    %8.3f ms  %8.1f GFLOP/s  %7.1f GB/s\n", name, ms,
              flops / (ms * 1e-3) / 1e9, bytes / (ms * 1e-3) / 1e9);
  return true;
}
