// 13 Batch-1 inference is GEMV: memory-bound, so read the weights as fast as
// possible
// ---------------------------------------------------------------------------
// WHY: At batch 1 a linear layer is y = W x with W M x K. Each weight is used
// ONCE:
//     FLOPs = 2 M K,  bytes = 4 M K  ->  0.5 FLOP/B
// A T4 does ~8 TFLOP/s fp32 over ~300 GB/s: it needs ~27 FLOP/B to be
// compute-bound. GEMV sits far below that, so the only number that matters is
// GB/s against peak, and Tensor Cores don't help. What does help:
//   - one WARP per row: the 32 lanes read consecutive weights (coalesced), then
//   warp_sum;
//     one THREAD per row reads addresses K floats apart (drill 01's bad case);
//   - float4 loads: 16 B per lane per instruction, fewer load instructions;
//   - fewer bytes: fp16 weights halve the time, int8 quarter it (drills 16,
//   17). At batch 1
//     lower precision is a latency win because it is a BANDWIDTH win;
//   - batch more requests together if latency allows: batch B reuses each
//   weight B times.
//
// TASK: gemv_warp(W, x, y, M, K), K % 4 == 0, 256 threads per block (8 warps, 8
// rows):
//   warp = global thread id / 32, lane = tid % 32; if warp >= M return (the
//   whole warp); w4 = (const float4*)(W + warp*K), x4 = (const float4*)x; for i
//   = lane; i < K/4; i += 32: s += w4[i].x*x4[i].x + ... (.y .z .w); s =
//   warp_sum(s); lane 0 writes y[warp].
// SAY IT: "At batch 1 a layer is a GEMV with half a FLOP per byte, so it is
// bandwidth-bound: I give each row to a warp with vectorised coalesced loads
// and measure GB/s against peak. After that the lever is bytes: fp16 or int8
// weights, or batching requests."
#include "check.cuh"

__device__ float warp_sum(float v) {
  for (int o = 16; o > 0; o /= 2)
    v += __shfl_down_sync(0xffffffffu, v, o);
  return v;
}

// Given: one thread per row. Neighbouring threads read addresses K floats
// apart.
__global__ void gemv_thread(const float *W, const float *x, float *y, int M,
                            int K) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= M)
    return;
  float s = 0.f;
  for (int k = 0; k < K; ++k)
    s += W[size_t(r) * K + k] * x[k];
  y[r] = s;
}

__global__ void gemv_warp(const float *W, const float *x, float *y, int M,
                          int K) {
  // TODO: implement (see TASK in the header)
  constexpr int threads_per_block = 256; // 8 warps, 8 rows
  constexpr int warp_size = 32;
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int warp_id = tid / warp_size;
  if (warp_id >= M) {
    return;
  }
  int lane = tid % warp_size;

  // we load float* as float4* because it means fewer load instructions
  const float4 *w4 = reinterpret_cast<const float4 *>(W);
  const float4 *x4 = reinterpret_cast<const float4 *>(X);

  float s = 0.f;
  // we do warp stride and because each item becomes float4* instead of float*
  // we use K/4
  for (size_t i = lane; i < K / 4; i += warp_size) {
    // we will accumulate w4 x x4 into scalar and do warp sum
    auto w = w4[i];
    auto x = x4[i];
    s += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
  }
  s = warp_sum(s);
  if (lane == 0) {
    y[warp_id] = s;
  }
}

void launch_warp(const float *W, const float *x, float *y, int M, int K) {
  gemv_warp<<<ceil_div(M, 8), 256>>>(W, x, y, M, K);
}

int main() {
  {
    int M = 300, K = 1000;
    auto W = random_vec(size_t(M) * K, 40), x = random_vec(K, 41);
    std::vector<float> ref(M);
    for (int r = 0; r < M; ++r) {
      double s = 0;
      for (int k = 0; k < K; ++k)
        s += double(W[size_t(r) * K + k]) * x[k];
      ref[r] = float(s);
    }
    Dev<float> dW(W), dx(x), dy(M);
    dy.zero();
    launch_warp(dW.p, dx.p, dy.p, M, K);
    CUDA_OK(cudaGetLastError());
    CHECK(max_err(dy.down(), ref) < 1e-4, "300 x 1000: matches the CPU");
  }
  {
    int M = 4096, K = 4096;
    auto W = random_vec(size_t(M) * K, 42), x = random_vec(K, 43);
    Dev<float> dW(W), dx(x), dy(M), dr(M);
    float tt = time_ms([&] {
      gemv_thread<<<ceil_div(M, 256), 256>>>(dW.p, dx.p, dr.p, M, K);
    });
    float tw = time_ms([&] { launch_warp(dW.p, dx.p, dy.p, M, K); });
    CUDA_OK(cudaGetLastError());
    CHECK(max_err(dy.down(), dr.down()) < 1e-4,
          "4096^2: warp version == thread version");
    double bytes = double(M) * K * 4, peak = peak_dram_gbs();
    std::printf("  4096 x 4096 fp32 (64 MB of weights), peak %.0f GB/s\n",
                peak);
    std::printf("  thread per row %7.3f ms  %6.1f GB/s\n", tt,
                bytes / tt / 1e6);
    std::printf("  warp per row   %7.3f ms  %6.1f GB/s (%.0f%% of peak)\n", tw,
                bytes / tw / 1e6, 100 * bytes / tw / 1e6 / peak);
  }
  return report("13_gemv_batch1");
}
