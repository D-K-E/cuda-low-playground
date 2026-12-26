// Problem 2: reverse each block's chunk of 128 floats through shared memory.
// It prints PASS or FAIL depending on the run; it is wrong either way.
//   compute-sanitizer --tool racecheck <binary>
// TASK: read the hazard report (which two accesses? write-after-read or
// read-after-write?), fix it, and confirm racecheck is clean.
#include "../common/check.cuh"
#include <cstdio>
#include <vector>

constexpr int B = 128;

__global__ void reverse_blocks(const float *in, float *out, int n) {
  __shared__ float s[B];
  int i = blockIdx.x * B + threadIdx.x;
  s[threadIdx.x] = in[i];
  out[i] = s[B - 1 - threadIdx.x];
}
__global__ void reverse_blocks_solution(const float *in, float *out, int n) {
  __shared__ float s[B];
  int i = blockIdx.x * B + threadIdx.x;
  s[threadIdx.x] = in[i];
  __syncthreads();
  out[i] = s[B - 1 - threadIdx.x];
}

int main() {
  const int n = 1 << 20; // a multiple of B
  std::vector<float> h(n), got(n);
  for (int i = 0; i < n; i++)
    h[i] = float(i);
  float *din, *dout;
  CHECK(cudaMalloc(&din, n * sizeof(float)));
  CHECK(cudaMalloc(&dout, n * sizeof(float)));
  CHECK(cudaMemcpy(din, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  reverse_blocks<<<n / B, B>>>(din, dout, n);
  CHECK(cudaGetLastError());
  CHECK(
      cudaMemcpy(got.data(), dout, n * sizeof(float), cudaMemcpyDeviceToHost));
  long bad = 0;
  for (int b = 0; b < n / B; b++)
    for (int t = 0; t < B; t++)
      if (got[b * B + t] != h[b * B + (B - 1 - t)])
        bad++;
  std::printf(bad ? "FAIL (%ld wrong)\n" : "PASS\n", bad);
  return bad ? 1 : 0;
}
