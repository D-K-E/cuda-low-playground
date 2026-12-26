// Problem 3: per-block sums with a warp-shuffle reduction. The answer is right
// when the lucky leftover bytes in shared memory happen to be zero.
//   compute-sanitizer --tool initcheck <binary>
// TASK: the tool names a line and "uninitialized __shared__". Explain which
// elements and why nobody wrote them, fix it, and re-run until clean.
#include "../common/check.cuh"
#include <cmath>
#include <cstdio>
#include <vector>

__global__ void block_sums(const float *in, float *out, int n) {
  __shared__ float warp_sums[32];
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int i = blockIdx.x * blockDim.x + tid;
  float v = i < n ? in[i] : 0.f;
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, o);
  if (lane == 0)
    warp_sums[warp] = v;
  __syncthreads();
  if (warp == 0) {
    float s = warp_sums[lane];
    for (int o = 16; o > 0; o >>= 1)
      s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0)
      out[blockIdx.x] = s;
  }
}

__global__ void block_sums_solution(const float *in, float *out, int n) {
  constexpr int warp_size = 32;
  __shared__ float warp_sums[warp_size];
  int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int i = blockIdx.x * blockDim.x + tid;
  float v = i < n ? in[i] : 0.f;
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_down_sync(0xffffffffu, v, o);
  if (lane == 0)
    warp_sums[warp] = v;
  __syncthreads();
  if (warp == 0) {
    int nb_warps_per_block = blockDim.x / warp_size;
    if (lane < nb_warps_per_block) {
      float s = warp_sums[lane];
      for (int o = 16; o > 0; o >>= 1)
        s += __shfl_down_sync(0xffffffffu, s, o);
      if (lane == 0)
        out[blockIdx.x] = s;
    }
  }
}

int main() {
  const int block = 256, blocks = 1000, n = block * blocks;
  std::vector<float> h(n), got(blocks);
  for (int i = 0; i < n; i++)
    h[i] = float((i * 37) % 11) / 10.f;
  float *din, *dout;
  CHECK(cudaMalloc(&din, n * sizeof(float)));
  CHECK(cudaMalloc(&dout, blocks * sizeof(float)));
  CHECK(cudaMemcpy(din, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  block_sums<<<blocks, block>>>(din, dout, n);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(got.data(), dout, blocks * sizeof(float),
                   cudaMemcpyDeviceToHost));
  int bad = 0;
  for (int b = 0; b < blocks; b++) {
    double want = 0;
    for (int t = 0; t < block; t++)
      want += h[b * block + t];
    if (std::fabs(got[b] - want) > 1e-3 * (1 + std::fabs(want)))
      bad++;
  }
  std::printf(bad ? "FAIL (%d blocks wrong)\n" : "PASS\n", bad);
  return bad ? 1 : 0;
}

int main_solution() {
  const int block = 256, blocks = 1000, n = block * blocks;
  constexpr int nb_warps_size = 32;
  std::vector<float> h(n), got(blocks);
  for (int i = 0; i < n; i++)
    h[i] = float((i * 37) % 11) / 10.f;
  float *din, *dout;
  CHECK(cudaMalloc(&din, n * sizeof(float)));
  CHECK(cudaMalloc(&dout, blocks * sizeof(float)));
  CHECK(cudaMemcpy(din, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  block_sums<<<(n + block - 1) / block, block>>>(din, dout, n);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(got.data(), dout, blocks * sizeof(float),
                   cudaMemcpyDeviceToHost));
  int bad = 0;
  for (int b = 0; b < blocks; b++) {
    double want = 0;
    for (int t = 0; t < block; t++)
      want += h[b * block + t];
    if (std::fabs(got[b] - want) > 1e-3 * (1 + std::fabs(want)))
      bad++;
  }
  std::printf(bad ? "FAIL (%d blocks wrong)\n" : "PASS\n", bad);
  return bad ? 1 : 0;
}
