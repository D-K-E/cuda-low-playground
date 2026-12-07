// 56 Latency vs throughput: batching B requests reuses each weight B times,
// almost for free
// ---------------------------------------------------------------------------
// WHY: Drill 13: a batch-1 layer reads every weight once for 2 FLOPs, so it is
// bandwidth-bound. With B requests in one kernel, each weight loaded from DRAM
// serves B dot products:
//     bytes ~ 4 M K (the weights; the B inputs are small and stay in cache)
//     FLOPs = 2 M K B   ->  intensity = B / 2 FLOP/byte
// A T4 needs ~27 FLOP/B to become compute-bound, so in theory up to B ~ 50 the
// kernel takes about as long as B = 1: LATENCY stays flat while THROUGHPUT
// (requests per ms) grows ~B x. In practice registers (B accumulators per lane)
// and the input reads bend the curve earlier; the sweep shows where. This is
// the trade a serving system makes: wait to fill a batch (latency up) or run
// each request alone (throughput down). For a latency-critical step you batch
// only what is already waiting, never wait for more.
//
// TASK: gemv_batched<B>(W, X, Y, M, K): W is M x K, X is B x K, Y is B x M, all
// row-major.
//   One warp per row r of W (warp = global tid / 32, lane = tid % 32; return if
//   warp >= M): float acc[B] = {0}; for k = lane; k < K; k += 32: w = W[r*K +
//   k] (read ONCE);
//       for b < B: acc[b] += w * X[b*K + k];
//   then for b < B: s = warp_sum(acc[b]); lane 0 writes Y[b*M + r] = s.
//   (#pragma unroll on the b loops keeps acc[] in registers.)
// SAY IT: "Batching turns a GEMV into a skinny GEMM: every weight read from
// memory is reused for each request in the batch, so latency barely moves while
// throughput scales, until the kernel becomes compute- or register-bound. For a
// latency-critical path I batch what is already waiting, and I measure where
// the curve bends."
#include "check.cuh"

__device__ float warp_sum(float v) {
  for (int o = 16; o > 0; o /= 2)
    v += __shfl_down_sync(0xffffffffu, v, o);
  return v;
}

template <int B>
__global__ void gemv_batched(const float *W, const float *X, float *Y, int M,
                             int K) {
  // TODO: implement (see TASK in the header)
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  constexpr int warp_size = 32;
  int warp_id = tid / warp_size;
  if (warp_id >= M) {
    return;
  }
  int lane = tid % warp_size;
  float acc[B] = {0.f};

  // warp stride over batches
  for (size_t k = lane; k < K; k += warp_size) {

    // read weight once
    w = W[warp_id * K + k];

    // accumulate over batches
    for (size_t b = 0; b < B; b++) {
      acc[b] += w * X[b * K + k];
    }
  }

  // do the warp sum of accumulation and write at lane 0
#pragma unroll
  for (size_t i = 0; i < B; i++) {
    float s = warp_sum(acc[b]);
    if (lane == 0) {
      Y[b * M + warp_id] = s;
    }
  }
}

void launch(int B, const float *W, const float *X, float *Y, int M, int K) {
  int blocks = ceil_div(M, 8); // 8 warps (rows) per 256-thread block
  switch (B) {
  case 1:
    gemv_batched<1><<<blocks, 256>>>(W, X, Y, M, K);
    break;
  case 2:
    gemv_batched<2><<<blocks, 256>>>(W, X, Y, M, K);
    break;
  case 4:
    gemv_batched<4><<<blocks, 256>>>(W, X, Y, M, K);
    break;
  case 8:
    gemv_batched<8><<<blocks, 256>>>(W, X, Y, M, K);
    break;
  case 16:
    gemv_batched<16><<<blocks, 256>>>(W, X, Y, M, K);
    break;
  case 32:
    gemv_batched<32><<<blocks, 256>>>(W, X, Y, M, K);
    break;
  }
}

int main() {
  {
    int M = 300, K = 1000;
    auto W = random_vec(size_t(M) * K, 560);
    for (int B : {1, 8}) {
      auto X = random_vec(size_t(B) * K, 561 + B);
      std::vector<float> ref(size_t(B) * M);
      for (int b = 0; b < B; ++b)
        for (int r = 0; r < M; ++r) {
          double s = 0;
          for (int k = 0; k < K; ++k)
            s += double(W[size_t(r) * K + k]) * X[size_t(b) * K + k];
          ref[size_t(b) * M + r] = float(s);
        }
      Dev<float> dW(W), dX(X), dY(ref.size());
      dY.zero();
      launch(B, dW.p, dX.p, dY.p, M, K);
      CUDA_OK(cudaGetLastError());
      CHECK(max_err(dY.down(), ref) < 1e-4,
            B == 1 ? "B = 1 matches the CPU" : "B = 8 matches the CPU");
    }
  }
  {
    int M = 4096, K = 4096;
    auto W = random_vec(size_t(M) * K, 562),
         X = random_vec(size_t(32) * K, 563);
    Dev<float> dW(W), dX(X), dY(size_t(32) * M);
    double peak = peak_dram_gbs();
    std::printf("  4096 x 4096 fp32 layer (64 MB of weights), peak %.0f GB/s\n",
                peak);
    std::printf("   B   latency ms   requests/ms   GFLOP/s   weight GB/s\n");
    float t1 = 0;
    for (int B : {1, 2, 4, 8, 16, 32}) {
      float t = time_ms([&] { launch(B, dW.p, dX.p, dY.p, M, K); }, 10);
      CUDA_OK(cudaGetLastError());
      if (B == 1)
        t1 = t;
      std::printf("  %2d   %9.3f   %11.1f   %7.0f   %9.0f\n", B, t, B / t,
                  2.0 * M * K * B / t / 1e6, 4.0 * M * K / t / 1e6);
    }
    std::printf("  (running B=1 B times would take B x %.3f ms)\n", t1);
  }
  return report("56_batch_latency_throughput");
}
