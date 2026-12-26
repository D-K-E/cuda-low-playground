// Problem 1: "it passes". Run it, then run it under a tool that proves it is
// still wrong.
//   build it, run it (prints PASS), then run it under: compute-sanitizer --tool
//   memcheck
// TASK: find the bug with the tool's report (read the line it points at), fix
// it, and re-run the tool until it is clean. Write down: which thread / which
// address did the tool name?
#include "../common/check.cuh"
#include <cstdio>
#include <vector>

__global__ void saxpy(const float *x, float *y, float a, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  y[i] = a * x[i] + y[i];
}
__global__ void saxpy_solution(const float *__restrict__ x,
                               float *__restrict__ y, float a, int n) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  for (size_t i = tid; i < n; i += stride) {
    y[i] += a * x[i];
  }
}

int main() {
  const int n = 1000;
  std::vector<float> hx(n), hy(n), want(n);
  for (int i = 0; i < n; i++) {
    hx[i] = float(i % 7);
    hy[i] = float(i % 5);
    want[i] = 2.f * hx[i] + hy[i];
  }
  float *dx, *dy;
  CHECK(cudaMalloc(&dx, n * sizeof(float)));
  CHECK(cudaMalloc(&dy, n * sizeof(float)));
  CHECK(cudaMemcpy(dx, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dy, hy.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  saxpy<<<(n + 255) / 256, 256>>>(dx, dy, 2.f, n);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaMemcpy(hy.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost));
  cudaFree(dx);
  cudaFree(dy);
  bool ok = true;
  for (int i = 0; i < n; i++)
    ok &= (hy[i] == want[i]);
  std::printf(ok ? "PASS\n" : "FAIL\n");
  return ok ? 0 : 1;
}
