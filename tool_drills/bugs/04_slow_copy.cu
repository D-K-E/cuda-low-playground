// Problem 4 (performance): add a per-column bias to a 4096 x 4096 row-major matrix.
// Correct, but far below the memory-bandwidth limit printed at the top.
//   ncu with the MemoryWorkloadAnalysis section and the sectors/requests metrics
// TASK: use the profiler, not intuition: what do "sectors per request" and the L1/L2 hit rates
// say? Change ONE thing, re-run, and compare GB/s. Target: within 2x of the peak.
#include "../common/bench.cuh"
#include <cstdio>

__global__ void add_bias(const float *in, const float *bias, float *out, int R, int C) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  int c = blockIdx.y * blockDim.y + threadIdx.y;
  if (r < R && c < C) out[(size_t)r * C + c] = in[(size_t)r * C + c] + bias[c];
}

__global__ void add_bias_solution(const float *in, const float *bias, float *out, int R, int C) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int r = blockIdx.y * blockDim.y + threadIdx.y;
  if (r < R && c < C) out[(size_t)r * C + c] = in[(size_t)r * C + c] + bias[c];
}

int main() {
  const int R = 4096, C = 4096;
  auto in = random_vec((size_t)R * C, 1), bias = random_vec(C, 2);
  float *d_in = to_device(in), *d_bias = to_device(bias), *d_out = device_alloc((size_t)R * C);
  dim3 block(32, 8), grid((R + 31) / 32, (C + 7) / 8);
  auto launch = [&] { add_bias<<<grid, block>>>(d_in, d_bias, d_out, R, C); };
  float ms = time_ms(launch);
  std::vector<float> got((size_t)R * C);
  CHECK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
  long bad = 0;
  for (int r = 0; r < R; r++)
    for (int c = 0; c < C; c++)
      if (got[(size_t)r * C + c] != in[(size_t)r * C + c] + bias[c]) bad++;
  double gbs = 2.0 * R * C * sizeof(float) / (ms * 1e-3) / 1e9;
  std::printf("peak DRAM %.1f GB/s | %.3f ms  %.1f GB/s  %s\n", peak_dram_gbs(), ms, gbs,
              bad ? "FAIL" : "ok");
  return bad ? 1 : 0;
}
