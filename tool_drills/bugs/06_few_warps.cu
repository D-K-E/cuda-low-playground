// Problem 6 (performance): a plain neighbour-copy inside each block of 128 floats. It is correct
// and should run near the bandwidth limit, but the profile shows the SMs mostly idle.
//   nvcc --resource-usage -cubin ...   -> registers / shared memory per kernel
//   ncu --section LaunchStats --section Occupancy   -> theoretical vs achieved occupancy
// TASK: name the resource that limits blocks per SM, compute theoretical occupancy by hand
// (drills/05_occupancy.cu has the formula), fix it, and compare with the profiler's number.
#include "../common/bench.cuh"
#include <cstdio>

constexpr int B = 128;

__global__ void rotate_in_block(const float *in, float *out, int n) {
  __shared__ float scratch[12 * 1024];
  int i = blockIdx.x * B + threadIdx.x;
  scratch[threadIdx.x] = in[i];
  __syncthreads();
  out[i] = scratch[(threadIdx.x + 1) % B];
}

__global__ void rotate_in_block_solution(const float *in, float *out, int n) {
  __shared__ float scratch[12 * B];
  int i = blockIdx.x * B + threadIdx.x;
  scratch[threadIdx.x] = in[i];
  __syncthreads();
  out[i] = scratch[(threadIdx.x + 1) % B];
}

int main() {
  const int n = 1 << 25; // a multiple of B
  auto in = random_vec(n, 1);
  float *d_in = to_device(in), *d_out = device_alloc(n);
  auto launch = [&] { rotate_in_block<<<n / B, B>>>(d_in, d_out, n); };
  float ms = time_ms(launch);
  std::vector<float> got(n);
  CHECK(cudaMemcpy(got.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
  long bad = 0;
  for (int b = 0; b < n / B; b++)
    for (int t = 0; t < B; t++)
      if (got[b * B + t] != in[b * B + (t + 1) % B]) bad++;
  double gbs = 2.0 * n * sizeof(float) / (ms * 1e-3) / 1e9;
  std::printf("peak DRAM %.1f GB/s | %.3f ms  %.1f GB/s  %s\n", peak_dram_gbs(), ms, gbs,
              bad ? "FAIL" : "ok");
  return bad ? 1 : 0;
}
