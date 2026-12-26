// reduce: sum n floats; every version is checked against a CPU sum and timed.
// Usage: ./reduce [n]   (default 2^24; REPS=n sets the timed launches)
#include "../common/bench.cuh"
#include <algorithm>
#include <cooperative_groups.h>
#include <cstdlib>
#include <vector>

namespace cg = cooperative_groups;

// v0: one atomicAdd per element. Correct and slow: the baseline.
__global__ void reduce_v0(const float *in, float *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    atomicAdd(out, in[i]);
}

template <size_t Shared>
__global__ void reduce_v1(const float *in, float *out, int n) {
  int gtid = blockIdx.x * blockDim.x + threadIdx.x;
  int tid = threadIdx.x;
  __shared__ float shared[Shared];
  if (gtid < n) {
    shared[tid] = in[gtid];
  } else {
    shared[tid] = 0.f;
  }
  __syncthreads();

  //
  for (size_t step = 1; step < blockDim.x; step *= 2) {
    if (tid % (2 * step) == 0) {
      shared[tid] += shared[tid + step];
    }
    __syncthreads();
  }
  if (tid == 0) {
    atomicAdd(out, shared[0]); // or out[blockIdx.x] = shared[0] for a partial sum
  }
}

template <size_t Shared>
__global__ void reduce_v3(const float *in, float *out, int n) {
  int gtid = blockIdx.x * blockDim.x + threadIdx.x;
  int tid = threadIdx.x;
  __shared__ float shared[Shared];
  if (gtid < n) {
    shared[tid] = in[gtid];
  } else {
    shared[tid] = 0.f;
  }
  __syncthreads();

  //
  for (size_t step = blockDim.x / 2; step > 0; step /= 2) {
    if (tid < step) {
      shared[tid] += shared[tid + step];
    }
    __syncthreads();
  }
  if (tid == 0) {
    atomicAdd(out, shared[0]); // or out[blockIdx.x] = shared[0] for a partial sum
  }
}

template <size_t MaxNbWarpsPerBlock>
__global__ void reduce_v6(const float *in, float *out, int n) {
  int gtid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x; // cover whole grid
  float s = 0.f;
  for (size_t i = gtid; i < n; i += stride) {
    s += in[i];
  }

  // warp level sum, so that we have 1 atomic add per warp instead of per thread
  // idea is if we can sum all lanes inside a warp, we reduce the number of
  // ops to do sum
  auto g = cg::tiled_partition<32>(cg::this_thread_block());
  for (int off = 16; off > 0; off /= 2) {
    s += g.shfl_down(s, off);
  }
  if (g.thread_rank() == 0) {
    atomicAdd(out, s);
  }
}

template <size_t NbWarpPerBlock>
__global__ void reduce_v7(const float *in, float *out, int n) {
  constexpr int warp_size = 32;
  static_assert(NbWarpPerBlock >= 1 && NbWarpPerBlock <= warp_size,
                "block must be 1..32 warps (max 1024 threads)");
  // shape of this algorithm is the following

  // grid stride sum accumulates elements across stride to a thread **register**
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  float s = 0.f;
  for (int i = tid; i < n; i += stride) {
    s += in[i];
  }

  // then we accumulate each thread register to warp leader (first
  // lane/thread)
  auto tg = cg::this_thread_block();
  auto tiled = cg::tiled_partition<warp_size>(tg);

  // reduce
  for (int warp_offset = warp_size / 2; warp_offset > 0; warp_offset /= 2) {
    s += tiled.shfl_down(s, warp_offset);
  }

  // then we store each warp leader value to shared memory
  // shared memory size is equal to the number of warps per block
  // so each warp leader has a slot there
  __shared__ float warp_sums[NbWarpPerBlock];
  int lane = tiled.thread_rank();
  const int warp_id = threadIdx.x / warp_size;
  if (lane == 0) {
    warp_sums[warp_id] = s;
  }
  cg::sync(tg);

  // then reduce values accumulated in the shared memory into a single
  // value, at this point the value represents the whole block
  // that value is the first warp
  if (warp_id == 0) {
    float wsum = 0.f;
    for (size_t k = lane; k < NbWarpPerBlock; k += warp_size) {
      wsum += warp_sums[k];
    }
    for (size_t i = warp_size / 2; i > 0; i /= 2) {
      wsum += tiled.shfl_down(wsum, i);
    }
    // then we add that value representing the block to out via atomicAdd
    if (lane == 0) {
      atomicAdd(out, wsum);
    }
  }
}

template <size_t MaxWarp>
__global__ void reduce_v8(const float *in, float *out, int n) {
  // shape of the algorithm

  // grid stride to store values to registers
  size_t gid = blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = blockDim.x * gridDim.x;

  float s = 0.f;
  for (size_t i = gid; i < n; i += stride) {
    s += in[i];
  }

  // move values from registers to first lane of warp
  auto block = cg::this_thread_block();
  __syncwarp();
  auto active = cg::coalesced_threads();
  const int warp_size = 32;
  for (size_t warp_offset = warp_size / 2; warp_offset > 0; warp_offset /= 2) {
    s += active.shfl_down(s, warp_offset);
  }

  // move from first lane to shared memory. Memory size is number of warps per
  // block
  const int warp_id = threadIdx.x / warp_size;
  int lane = active.thread_rank();
  __shared__ float warp_sums[MaxWarp];
  if (lane == 0) {
    warp_sums[warp_id] = s;
  }
  cg::sync(block);

  // now move sums inside shared memory to the first warp_id
  if (warp_id == 0) {
    const int num_warps = (blockDim.x + warp_size - 1) / warp_size;
    float bsum = 0.f;
    for (size_t i = lane; i < num_warps; i += warp_size) {
      bsum += warp_sums[i];
    }
    auto g = cg::coalesced_threads();
    for (size_t i = warp_size / 2; i > 0; i /= 2) {
      bsum += g.shfl_down(bsum, i);
    }
    if (lane == 0) {
      atomicAdd(out, bsum);
    }
  }
}

template <size_t NbWarpPerBlock>
__global__ void reduce_v8b(const float *in, float *out, int n) {
  // shape of the algorithm
  const int warp_size = 32;
  static_assert(NbWarpPerBlock >= 1 && NbWarpPerBlock <= warp_size,
                "block must be 1..32 warps (max 1024 threads)");

  // load to registers with grid stride
  int tid = blockDim.x * blockIdx.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  float s = 0.f;
  for (size_t i = tid; i < n; i += stride) {
    s += in[i];
  }

  // sum register values at the warp level
  auto block = cg::this_thread_block();
  auto g = cg::tiled_partition<warp_size>(block);
  for (size_t warp_offset = warp_size / 2; warp_offset > 0; warp_offset /= 2) {
    s += g.shfl_down(s, warp_offset);
  }

  // assign warp sum to a shared buffer that can be accessed by each block's
  // warps
  __shared__ float warp_sums[NbWarpPerBlock];
  int lane = g.thread_rank();
  int warp_id = threadIdx.x / warp_size;
  if (lane == 0) {
    warp_sums[warp_id] = s;
  }
  cg::sync(block);

  // sum the values in shared buffer
  if (warp_id == 0) {
    float bsum = 0.f;
    int stride = warp_size;
    int warp_nb = (blockDim.x + warp_size - 1) / warp_size;

    // each warp lane contains the partial sum
    for (size_t woffset = lane; woffset < warp_nb; woffset += stride) {
      bsum += warp_sums[woffset];
    }

    for (size_t i = warp_size / 2; i > 0; i /= 2) {
      bsum += g.shfl_down(bsum, i);
    }

    // sum the warp lanes again
    if (lane == 0) {
      atomicAdd(out, bsum);
    }
  }

  // write it per block
}

template <size_t NbWarpPerBlock>
__global__ void reduce_v8c(const float *in, float *out, int n) {
  // shape of the kernel
  const int warp_size = 32;
  static_assert(warp_size == NbWarpPerBlock,
                "number of warps in a block should match the number of threads "
                "inside a warp");

  // grid stride to load to registers of each warp
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  float s = 0.f;
  for (int i = tid; i < n; i += stride) {
    s += in[i];
  }

  // from warp to lead lane
  auto tg = cg::this_thread_block();
  auto g = cg::tiled_partition<warp_size>(tg);
  for (size_t warp_offset = warp_size / 2; warp_offset > 0; warp_offset /= 2) {
    s += g.shfl_down(s, warp_offset);
  }

  // from lead lane to shared memory so that threads in the block can access
  // it
  __shared__ float warp_sums[NbWarpPerBlock];
  int lane = threadIdx.x % warp_size;
  const int warp_id = threadIdx.x / warp_size;
  if (lane == 0) {
    warp_sums[warp_id] = s;
  }

  // sync
  cg::sync(tg);

  // access to shared memory per lane
  // lane in
  if (warp_id == 0) {
    float bsum = 0.f;
    int nb_warps = blockDim.x / warp_size;
    int warp_stride = warp_size;
    for (size_t i = lane; i < nb_warps; i += warp_stride) {
      bsum += warp_sums[i];
    }

    // now move bsum to lead lane
    for (int warp_offset = warp_size / 2; warp_offset > 0; warp_offset /= 2) {
      bsum += g.shfl_down(bsum, warp_offset);
    }

    // store to out
    if (lane == 0) {
      atomicAdd(out, bsum); // or out[blockIdx.x] = bsum for a partial sum
    }
  }
}

template <size_t NbWarpPerBlock>
__global__ void reduce_v8d(const float *in, float *out, int n) {
  // shape of the algorithm
  // assuming nb warp per block matches to nb lanes in a warp
  const int warp_size = 32;
  static_assert(warp_size == NbWarpPerBlock);

  // grid stride to load data to warps
  int tid = blockDim.x * blockIdx.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  float s = 0.f;
  for (size_t i = tid; i < n; i += stride) {
    s += in[i];
  }

  // sum the warp and shuffle the result to first lane
  auto block = cg::this_thread_block();
  auto g = cg::tiled_partition<warp_size>(block);
  for (size_t warp_offset = warp_size / 2; warp_offset > 0; warp_offset /= 2) {
    s += g.shfl_down(s, warp_offset);
  }

  // assign warp's sum to shared memory
  __shared__ float warp_sums[NbWarpPerBlock];
  int lane = g.thread_rank();
  int warp_id = threadIdx.x / warp_size;
  if (lane == 0) {
    warp_sums[warp_id] = s;
  }

  // sync
  cg::sync(block);

  // use the lane index to access shared memory using block stride
  if (warp_id == 0) {

    float bsum = 0.f;
    int stride = warp_size;
    int warp_nb = (blockDim.x + warp_size - 1) / warp_size;

    for (size_t j = lane; j < warp_nb; j += stride) {
      bsum += warp_sums[j];
    }

    for (size_t i = warp_size / 2; i > 0; i /= 2) {
      bsum += g.shfl_down(bsum, i);
    }
    if (lane == 0) {
      atomicAdd(out, bsum);

      // or if out is block sized
      // out[blockIdx.x] = bsum
    }
  }

  // assign to out
}

template <size_t MaxNbWarpsPerBlock>
__global__ void reduce_v8e(const float *__restrict__ in,
                           float *__restrict__ out, int n) {
  // shape of the algorithm

  // grid stride to fill the warp
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;
  float s = 0.f;
  for (size_t i = tid; i < n; i += stride) {
    s += in[i];
  }

  auto block = cg::this_thread_block();
  constexpr int warp_size = 32;
  auto g = cg::tiled_partition<warp_size>(block);

  // accumulate warp into lane 0
  for (size_t i = warp_size / 2; i > 0; i /= 2) {
    s += g.shfl_down(s, i);
  }

  // accumulate all warps in a shared memory assuming nb lane in warp =
  // size of shared memory
  __shared__ float warp_sums[MaxNbWarpsPerBlock];

  const int warp_id = threadIdx.x / warp_size;
  const int lane = threadIdx.x % warp_size;
  if (lane == 0) {
    warp_sums[warp_id] = s;
  }

  // sync
  cg::sync(block);

  // accumulate all members of shared memory into lane 0 using first warp
  if (warp_id == 0) {
    int nb_warps = blockDim.x / warp_size;

    float bsum = 0.f;
    // warp stride
    for (size_t warp_idx = lane; warp_idx < nb_warps; warp_idx += warp_size) {
      bsum += warp_sums[warp_idx];
    }

    for (size_t i = warp_size / 2; i > 0; i /= 2) {
      bsum += g.shfl_down(bsum, i);
    }

    if (lane == 0) {
      atomicAdd(out, bsum);

      // if it is partial block sum
      // out[blockIdx.x] = bsum;
    }
  }
}

static int cdiv(int a, int b) { return (a + b - 1) / b; }
static int grid_for(int n, int block, int cap) { return std::min(cdiv(n, block), cap); }

int main(int argc, char **argv) {
  int n = argc > 1 ? std::atoi(argv[1]) : 1 << 24;

  // Values -3..3 repeating: every partial sum is a small integer, so float
  // addition is exact in any order and the result can be compared exactly.
  std::vector<float> h(n);
  double want = 0;
  for (int i = 0; i < n; ++i) {
    h[i] = float(i % 7) - 3.0f;
    want += h[i];
  }
  std::vector<float> ref(1, float(want));

  float *d_in = to_device(h), *d_out = device_alloc(1);
  const double bytes = 4.0 * n;
  std::printf("n = %d, peak %.1f GB/s\n", n, peak_dram_gbs());
  bool all = true;
  auto run = [&](const char *name, auto launch) {
    all &= check_and_time(name, d_out, ref, 0, bytes, 0x00, launch);
  };

  // one block per 256 elements, no grid stride
  run("v0 atomic per element", [&] { reduce_v0<<<cdiv(n, 256), 256>>>(d_in, d_out, n); });
  run("v1 shared tree (interleaved)", [&] { reduce_v1<256><<<cdiv(n, 256), 256>>>(d_in, d_out, n); });
  run("v3 shared tree (sequential)", [&] { reduce_v3<256><<<cdiv(n, 256), 256>>>(d_in, d_out, n); });
  // grid-stride versions: capped grid, 256 threads = 8 warps
  const int g256 = grid_for(n, 256, 1024);
  run("v6 warp shuffle, atomic/warp", [&] { reduce_v6<8><<<g256, 256>>>(d_in, d_out, n); });
  run("v7 shuffle + shared", [&] { reduce_v7<8><<<g256, 256>>>(d_in, d_out, n); });
  run("v8 coalesced_threads", [&] { reduce_v8<8><<<g256, 256>>>(d_in, d_out, n); });
  run("v8b", [&] { reduce_v8b<8><<<g256, 256>>>(d_in, d_out, n); });
  run("v8e", [&] { reduce_v8e<8><<<g256, 256>>>(d_in, d_out, n); });
  // v8c and v8d require 32 warps per block (static_assert), so 1024 threads
  const int g1024 = grid_for(n, 1024, 512);
  run("v8c (32 warps)", [&] { reduce_v8c<32><<<g1024, 1024>>>(d_in, d_out, n); });
  run("v8d (32 warps)", [&] { reduce_v8d<32><<<g1024, 1024>>>(d_in, d_out, n); });

  CHECK(cudaFree(d_in));
  CHECK(cudaFree(d_out));
  std::printf(all ? "ALL PASS\n" : "SOME FAILED\n");
  return all ? 0 : 1;
}
