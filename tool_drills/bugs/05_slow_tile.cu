// Problem 5 (performance): transpose a 4096 x 4096 matrix through a 32 x 32 shared-memory tile.
// Correct, and the global accesses are coalesced, yet it is slower than it should be.
//   ncu with the l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_{ld,st}.sum metrics
// TASK: find the metric that is not zero, say which line causes it and why, fix it with one
// small change, and compare time and metric before/after.
#include "../common/bench.cuh"
#include <cstdio>

__global__ void transpose32(const float *in, float *out, int N) {
  __shared__ float t[32][32];
  int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 32 + threadIdx.y;
  t[threadIdx.y][threadIdx.x] = in[(size_t)y * N + x];
  __syncthreads();
  int ox = blockIdx.y * 32 + threadIdx.x, oy = blockIdx.x * 32 + threadIdx.y;
  out[(size_t)oy * N + ox] = t[threadIdx.x][threadIdx.y];
}
__global__ void transpose32_solution(const float *in, float *out, int N) {
  __shared__ float t[32][33];
  int x = blockIdx.x * 32 + threadIdx.x, y = blockIdx.y * 32 + threadIdx.y;
  t[threadIdx.y][threadIdx.x] = in[(size_t)y * N + x];
  __syncthreads();
  int ox = blockIdx.y * 32 + threadIdx.x, oy = blockIdx.x * 32 + threadIdx.y;
  out[(size_t)oy * N + ox] = t[threadIdx.x][threadIdx.y];
}

int main() {
  const int N = 4096;
  auto in = random_vec((size_t)N * N, 1);
  float *d_in = to_device(in), *d_out = device_alloc((size_t)N * N);
  dim3 block(32, 32), grid(N / 32, N / 32);
  auto launch = [&] { transpose32<<<grid, block>>>(d_in, d_out, N); };
  float ms = time_ms(launch);
  std::vector<float> got((size_t)N * N);
  CHECK(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
  long bad = 0;
  for (int r = 0; r < N; r++)
    for (int c = 0; c < N; c++)
      if (got[(size_t)c * N + r] != in[(size_t)r * N + c]) bad++;
  double gbs = 2.0 * N * N * sizeof(float) / (ms * 1e-3) / 1e9;
  std::printf("peak DRAM %.1f GB/s | %.3f ms  %.1f GB/s  %s\n", peak_dram_gbs(), ms, gbs,
              bad ? "FAIL" : "ok");
  return bad ? 1 : 0;
}
