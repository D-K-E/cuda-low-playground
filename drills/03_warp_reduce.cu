// 03 Reduction with warp shuffles: registers instead of shared memory
// ---------------------------------------------------------------------------
// WHY: Sum, max, norm, softmax denominators, LayerNorm statistics: reductions
// are everywhere in inference. Inside a warp, lanes can read each other's
// registers with __shfl_down_sync, so a 32-value sum takes 5 steps with no
// shared memory and no __syncthreads:
//     offset 16: lane i += lane i+16      (lanes 0..15 now hold pairs)
//     offset  8: lane i += lane i+8
//     offset 4, 2, 1  ->  lane 0 holds the warp's sum
// Trace with 8 lanes holding 1..8 (offsets 4, 2, 1):
//     start      1  2  3  4  5  6  7  8
//     offset 4   6  8 10 12  .  .  .  .     (1+5, 2+6, 3+7, 4+8)
//     offset 2  16 20  .  .                 (6+10, 8+12)
//     offset 1  36                          = 1+...+8
// A block: every warp reduces, lane 0 writes its warp's sum to shared[warp],
// one warp reduces those (at most 32). The grid: each thread first sums many
// elements (grid-stride loop), and each block does ONE atomicAdd. Note: float
// atomics land in a different order every run, so the last bits change between
// runs. If you need bitwise reproducibility, write per-block partial sums and
// reduce them in a second, fixed-order pass.
//
// TASK:
//   warp_sum(v): for (o = 16; o > 0; o /= 2) v += __shfl_down_sync(0xffffffff,
//   v, o); return v; block_sum(v): __shared__ float part[32]; lane = tid % 32,
//   warp = tid / 32;
//       v = warp_sum(v); if lane == 0: part[warp] = v; __syncthreads();
//       warp 0: v = (lane < blockDim.x / 32) ? part[lane] : 0; v = warp_sum(v);
//       return v (valid in thread 0).
//   (sum_kernel, which uses them, is given.)
// SAY IT: "Within a warp I reduce with shuffles in log2 32 = 5 steps, then one
// warp reduces the per-warp partials from shared memory, and each block issues
// a single atomic. If the result must be deterministic I do a fixed-order
// second pass instead of atomics."
#include "check.cuh"
#include <cooperative_groups.h>

namespace cg = cooperative_groups;

__device__ float _warp_sum(float v) {
  // TODO: implement (see TASK in the header)
  float s = v;
  auto block = cg::this_thread_block();
  constexpr int warp_size = 32;
  auto warp_tile = cg::tiled_partition<warp_size>(block);
  for (size_t warp_offset = warp_size / 2; warp_offset > 0; warp_offset /= 2) {
    v += warp_tile.shfl_down(v, warp_offset);
  }
  return v;
}

static const int TILE_SIZE = 32;
__device__ float warp_sum(float v) {
  float s = v;
  auto block = cg::this_thread_block();
  auto g = cg::tiled_partition<TILE_SIZE>(block);
  for (size_t warp_offset = TILE_SIZE / 2; warp_offset > 0; warp_offset /= 2) {
    s += g.shfl_down(s, warp_offset);
  }
  return s;
}

// Requires blockDim.x to be a multiple of 32 (at most 1024). The result is
// valid in thread 0.
__device__ float _block_sum(float v) {
  // TODO: implement (see TASK in the header)
  constexpr int max_number_of_threads_per_block = 1024;
  constexpr int warp_size = 32;
  constexpr int max_nb_warps_per_block =
      max_number_of_threads_per_block / warp_size;
  __shared__ float warp_sums[max_nb_warps_per_block];

  //
  int warp_id = threadIdx.x / warp_size;
  int lane_id = threadIdx.x % warp_size;
  v = warp_sum(v);
  if (lane_id == 0) {
    warp_sums[warp_id] = v;
  }

  // sync
  auto block = cg::this_thread_block();
  cg::sync(block);

  // now merge all warp sums into one sum
  // assuming warp size = nb lanes = max_number_of_threads_per_block

  // block stride
  float bsum = 0.f;
  const int num_warps = blockDim.x / warp_size;
  for (size_t i = lane_id; i < num_warps; i += warp_size) {
    bsum += warp_sums[i];
  }
  bsum = warp_sum(bsum);
  return bsum;
}

__device__ float block_sum(float v) {
  // shape of the algorithm

  auto block = cg::this_thread_block();

  // these are assumptions
  constexpr int warp_size = TILE_SIZE;
  constexpr int max_number_of_warps_per_block = TILE_SIZE;

  // do warp sum and store it to first lane
  v = warp_sum(v);

  // store first lane to shared memory
  const int warp_id = threadIdx.x / warp_size;
  const int lane_id = threadIdx.x % warp_size;

  __shared__ float warp_sums[max_number_of_warps_per_block];
  if (lane_id == 0) {
    warp_sums[warp_id] = v;
  }
  // sync
  cg::sync(block);
  // sum elements of shared memory
  float bsum = 0.f;
  const int number_of_warps_per_block = blockDim.x / warp_size;
  for (size_t i = lane_id; i < number_of_warps_per_block; i += warp_size) {
    bsum += warp_sums[i];
  }
  v = warp_sum(bsum);
  return v;
}

// Given: grid-stride accumulate, block reduce, one atomic per block.
__global__ void sum_kernel(const float *x, int n, float *out) {
  float v = 0.f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n;
       i += gridDim.x * blockDim.x)
    v += x[i];
  v = block_sum(v);
  if (threadIdx.x == 0)
    atomicAdd(out, v);
}

__global__ void warp_sum_test(const float *x, float *out) { // one warp
  float v = warp_sum(x[threadIdx.x]);
  if (threadIdx.x == 0)
    *out = v;
}

float gpu_sum(const Dev<float> &x, int blocks, int threads) {
  Dev<float> out(1);
  out.zero();
  sum_kernel<<<blocks, threads>>>(x.p, int(x.n), out.p);
  CUDA_OK(cudaGetLastError());
  return out.down()[0];
}

int main() {
  {
    std::vector<float> h(32);
    for (int i = 0; i < 32; ++i)
      h[i] = float(i + 1);
    Dev<float> x(h), out(1);
    warp_sum_test<<<1, 32>>>(x.p, out.p);
    CUDA_OK(cudaGetLastError());
    CHECK(out.down()[0] == 528.f, "warp_sum(1..32) == 528");
  }
  { // odd size, several block shapes
    int n = 1000003;
    auto h = random_vec(n, 5, 0.f, 1.f);
    double ref = 0;
    for (float v : h)
      ref += v;
    Dev<float> x(h);
    CHECK_NEAR(gpu_sum(x, 1, 32), ref, 1e-4 * ref, "1 block of 32 threads");
    CHECK_NEAR(gpu_sum(x, 80, 256), ref, 1e-4 * ref, "80 blocks of 256");
    CHECK_NEAR(gpu_sum(x, 7, 1024), ref, 1e-4 * ref, "7 blocks of 1024");
  }
  {
    int n = 1 << 26; // 256 MB
    auto h = random_vec(n, 6, 0.f, 1.f);
    Dev<float> x(h), out(1);
    int sms = 0;
    CUDA_OK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    float t = time_ms([&] { sum_kernel<<<sms * 4, 256>>>(x.p, n, out.p); });
    CUDA_OK(cudaGetLastError());
    double gbs = n * 4.0 / t / 1e6;
    std::printf(
        "  2^26 floats: %.3f ms, %.0f GB/s = %.0f%% of peak %.0f GB/s\n", t,
        gbs, 100 * gbs / peak_dram_gbs(), peak_dram_gbs());
  }
  return report("03_warp_reduce");
}
