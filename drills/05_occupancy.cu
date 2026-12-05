// 05 Occupancy by hand: which resource limits the blocks per SM?
// ---------------------------------------------------------------------------
// WHY: An SM hides memory latency by switching between resident warps. How many
// blocks fit at once is the MINIMUM over four limits:
//     threads:  max_threads_per_SM / threads_per_block
//     registers: registers are given out per warp, rounded up to 256:
//                regs_per_warp = roundup(regs_per_thread * 32, 256)
//                warps that fit = regs_per_SM / regs_per_warp;  blocks = that /
//                warps_per_block
//     shared:   smem_per_SM / roundup(smem_per_block + reserved_per_block, 128)
//     blocks:   a hard cap per SM (16 on Turing, 32 on Ampere)
// occupancy = resident warps / max warps per SM. Example on T4 (1024 threads,
// 64K regs): 256 threads at 128 regs -> 4096 regs per warp -> 16 warps -> 2
// blocks -> 16/32 = 50%. Higher occupancy is NOT always faster: a GEMM that
// keeps a 8x8 tile in registers runs at 25% occupancy and wins, because it
// hides latency with independent instructions (ILP) instead of more warps.
// Occupancy is a tool to explain a number, not a goal.
//
// TASK: blocks_per_sm(sm, threads, regs_per_thread, smem_per_block) -> int,
// exactly the model
//   above (warps_per_block = ceil(threads / 32); skip the shared-memory limit
//   when smem_per_block + reserved == 0). Integer division everywhere.
// SAY IT: "Blocks per SM is the minimum of the thread, register, shared-memory
// and block-count limits. I check which one binds with the occupancy API or
// Nsight Compute, and I only chase occupancy when the kernel is latency-bound
// and has no ILP to fall back on."
#include "check.cuh"

struct SmLimits {
  int max_threads, max_blocks, regs, smem, reserved_smem;
};

int roundup(int x, int g) { return (x + g - 1) / g * g; }

int blocks_per_sm(SmLimits sm, int threads, int regs_per_thread,
                  int smem_per_block) {
  // TODO: implement (see TASK in the header)
  auto nb_blocks_per_sm_by_threads = sm.max_threads / threads;
  constexpr int warp_size = 32;
  auto regs_per_warp = roundup(regs_per_thread * warp_size, 8 * warp_size);
  auto nb_warps_per_sm = static_cast<int>(sm.regs / regs_per_warp);
  auto warps_per_block =
      static_cast<int>((threads + warp_size - 1) / warp_size);
  auto nb_blocks_per_sm_by_warps =
      static_cast<int>(nb_warps_per_sm / warps_per_block);
  auto nb_blocks_per_sm = std::min(
      {nb_blocks_per_sm_by_threads, nb_blocks_per_sm_by_warps, sm.max_blocks});

  // if there is any shared memory block
  auto used_shared_mem = smem_per_block + sm.reserved_smem;
  if (used_shared_mem > 0) {
    used_shared_mem = roundup(used_shared_mem, 128);
    auto nb_blocks_per_sm_by_shared_memory =
        static_cast<int>(sm.smem / used_shared_mem);
    nb_blocks_per_sm =
        std::min({nb_blocks_per_sm, nb_blocks_per_sm_by_shared_memory});
  }
  return nb_blocks_per_sm;
}

double occupancy(SmLimits sm, int threads, int blocks) {
  return double(blocks * ((threads + 31) / 32)) / (sm.max_threads / 32);
}

// A kernel to ask the real API about: 8 KB of static shared memory.
__global__ void some_kernel(float *x) {
  __shared__ float buf[2048];
  buf[threadIdx.x] = x[threadIdx.x];
  __syncthreads();
  x[threadIdx.x] = buf[(threadIdx.x + 1) % blockDim.x] * 2.f;
}

int main() {
  SmLimits t4{1024, 16, 65536, 65536, 0};       // Turing sm_75
  SmLimits a100{2048, 32, 65536, 167936, 1024}; // Ampere sm_80
  CHECK(blocks_per_sm(t4, 256, 32, 0) == 4,
        "T4 256 thr, 32 regs: thread-limited, 4 blocks");
  CHECK(blocks_per_sm(t4, 256, 128, 0) == 2,
        "T4 256 thr, 128 regs: register-limited, 2 blocks");
  CHECK(blocks_per_sm(t4, 128, 32, 20480) == 3,
        "T4 128 thr, 20 KB smem: smem-limited, 3 blocks");
  CHECK(blocks_per_sm(t4, 32, 16, 0) == 16,
        "T4 32 thr: block-cap-limited, 16 blocks");
  CHECK(blocks_per_sm(a100, 256, 40, 0) == 6,
        "A100 256 thr, 40 regs: 1280 regs/warp -> 51 warps -> 6");
  CHECK(blocks_per_sm(a100, 96, 32, 0) == 21,
        "A100 96 thr (3 warps): 2048/96 = 21 blocks");
  CHECK_NEAR(occupancy(t4, 256, blocks_per_sm(t4, 256, 128, 0)), 0.5, 1e-9,
             "T4 128 regs -> 50%");

  // Compare the model with the runtime on this GPU.
  cudaDeviceProp p{};
  CUDA_OK(cudaGetDeviceProperties(&p, 0));
  SmLimits me{p.maxThreadsPerMultiProcessor, p.maxBlocksPerMultiProcessor,
              p.regsPerMultiprocessor, int(p.sharedMemPerMultiprocessor),
              int(p.reservedSharedMemPerBlock)};
  cudaFuncAttributes fa{};
  CUDA_OK(cudaFuncGetAttributes(&fa, some_kernel));
  std::printf("  %s (sm_%d%d): some_kernel uses %d regs, %zu B static smem\n",
              p.name, p.major, p.minor, fa.numRegs, fa.sharedSizeBytes);
  for (int threads : {64, 256, 1024}) {
    int api = 0;
    CUDA_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&api, some_kernel,
                                                          threads, 0));
    int mine = blocks_per_sm(me, threads, fa.numRegs, int(fa.sharedSizeBytes));
    std::printf(
        "  %4d threads: model %2d blocks, API %2d blocks, occupancy %3.0f%%\n",
        threads, mine, api, 100 * occupancy(me, threads, api));
  }
  return report("05_occupancy");
}
