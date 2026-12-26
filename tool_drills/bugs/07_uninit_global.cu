// Problem 7: what compute-sanitizer initcheck targets for certain: GLOBAL memory that nobody wrote.
//   ./bugs07 a   : the kernel reads the tail of an input buffer that was only partly copied
//   ./bugs07 b   : the kernel fills only part of the output, then the whole buffer is copied back
//   compute-sanitizer --tool initcheck ./bugs07 a
//   compute-sanitizer --tool initcheck ./bugs07 b
// TASK: read each report (which kind of access, which kernel or API call, which address and size),
// fix the bug, and re-run until clean. Then compare with a plain run: does the program notice?
#include "../common/check.cuh"
#include <cstdio>
#include <cstring>
#include <vector>

__global__ void add_one(const float *in, float *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = in[i] + 1.f;
}

int main(int argc, char **argv) {
  const char mode = argc > 1 ? argv[1][0] : 'a';
  const int n = 1024, part = n * 3 / 4;
  std::vector<float> h(n, 1.f), got(n, -1.f);
  float *din, *dout;
  CHECK(cudaMalloc(&din, n * sizeof(float)));
  CHECK(cudaMalloc(&dout, n * sizeof(float)));

  if (mode == 'a') {
    // bug a: only the first 3/4 of the input reaches the device, but the kernel reads all of it
    CHECK(cudaMemcpy(din, h.data(), part * sizeof(float), cudaMemcpyHostToDevice));
    add_one<<<(n + 255) / 256, 256>>>(din, dout, n);
  } else {
    // bug b: the whole input is there, but the kernel only fills 3/4 of the output
    CHECK(cudaMemcpy(din, h.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    add_one<<<(part + 255) / 256, 256>>>(din, dout, part);
  }
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(got.data(), dout, n * sizeof(float), cudaMemcpyDeviceToHost));

  double sum = 0;
  for (float v : got) sum += v;
  std::printf("sum = %.1f (a clean run gives %d)\n", sum, 2 * n);
  CHECK(cudaFree(din));
  CHECK(cudaFree(dout));
  return 0;
}
