#include "../../common/check.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

// vector addition with vector loads
__global__ void addVector(const float *__restrict__ a,
                          const float *__restrict__ b, float *__restrict__ c,
                          int n) {
  //
  int remaining = n % 4;
  int multiple = n - remaining;
  int nb_phase = multiple / 4;
  const float4 *a4 = reinterpret_cast<const float4 *>(a);
  const float4 *b4 = reinterpret_cast<const float4 *>(b);
  float4 *c4 = reinterpret_cast<float4 *>(c);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  for (int i = tid; i < nb_phase; i += stride) {
    float4 a4i = a4[i];
    float4 b4i = b4[i];
    c4[i] =
        make_float4(a4i.x + b4i.x, a4i.y + b4i.y, a4i.z + b4i.z, a4i.w + b4i.w);
  }
  for (int i = tid + multiple; i < n; i += stride) {
    c[i] = a[i] + b[i];
  }
}

// grid_cap > 0 forces a small grid so the grid-stride loops actually iterate.
static void launch(const float *a, const float *b, float *c, int n,
                   int grid_cap) {
  const int threads = 256;
  int blocks = std::max(1, (n / 4 + threads - 1) / threads);
  if (grid_cap > 0) blocks = std::min(blocks, grid_cap);
  addVector<<<blocks, threads>>>(a, b, c, n);
  CHECK(cudaGetLastError());
}

// Returns true on pass. c has GUARD extra floats after n, filled with a
// sentinel, so an overrun write shows up as a changed sentinel.
static bool check_size(int n, int grid_cap) {
  const int GUARD = 16;
  const float SENT = -777.f;
  std::vector<float> ha(n), hb(n), hc(n + GUARD, SENT);
  for (int i = 0; i < n; ++i) {
    ha[i] = 0.5f * i;
    hb[i] = 100.f - i;
  }

  float *da, *db, *dc;
  CHECK(cudaMalloc(&da, (n + GUARD) * sizeof(float)));  // cudaMalloc is 256B aligned
  CHECK(cudaMalloc(&db, (n + GUARD) * sizeof(float)));
  CHECK(cudaMalloc(&dc, (n + GUARD) * sizeof(float)));
  CHECK(cudaMemcpy(da, ha.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(db, hb.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dc, hc.data(), (n + GUARD) * sizeof(float),
                   cudaMemcpyHostToDevice));

  launch(da, db, dc, n, grid_cap);
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaMemcpy(hc.data(), dc, (n + GUARD) * sizeof(float),
                   cudaMemcpyDeviceToHost));

  bool ok = true;
  for (int i = 0; i < n && ok; ++i) {
    float want = ha[i] + hb[i];
    if (std::fabs(hc[i] - want) > 1e-5f) {
      std::printf("  n=%d cap=%d: c[%d]=%f want %f\n", n, grid_cap, i, hc[i],
                  want);
      ok = false;
    }
  }
  for (int i = n; i < n + GUARD && ok; ++i) {
    if (hc[i] != SENT) {
      std::printf("  n=%d cap=%d: wrote past end at c[%d]\n", n, grid_cap, i);
      ok = false;
    }
  }
  CHECK(cudaFree(da));
  CHECK(cudaFree(db));
  CHECK(cudaFree(dc));
  return ok;
}

int main() {
  // Ragged sizes: below one vector, around multiples of 4, around block edges.
  const int sizes[] = {1, 2, 3, 4, 5, 7, 8, 1023, 1024, 1025, 4097, 1000003};
  const int caps[] = {0, 1, 3};  // 0 = full grid; 1 and 3 force strided loops
  bool all = true;
  for (int n : sizes) {
    for (int cap : caps) {
      bool ok = check_size(n, cap);
      std::printf("n=%-8d grid_cap=%d : %s\n", n, cap, ok ? "ok" : "FAIL");
      all &= ok;
    }
  }
  std::printf(all ? "ALL PASS\n" : "SOME FAILED\n");
  return all ? 0 : 1;
}
