//
#include <cooperative_groups.h>
#include <cuda/atomic>

#include "../../common/check.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace cg = cooperative_groups;

// basic kernel
// quite slow due to atomic contention
__global__ void basic_histogram_kernel(unsigned char *__restrict__ image,
                                       unsigned int *__restrict__ bins,
                                       size_t width, size_t height) {
  //
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t imsize = width * height;
  if (i < imsize) {
    unsigned char px = image[i];

    // create an atomic reference
    // says the subject of atomic operation is an unsigned int
    // simultaneous access by threads are to be serialized
    cuda::atomic_ref<unsigned int, cuda::thread_scope_device> bin_ref(bins[px]);
    // increment the reference using read-modify-write instruction
    // memory_order_* indicates what additional restrictions compiler should
    // apply when doing the read-modify-write, and by _relaxed we say nothing
    // other than what is already present at the instructional level
    bin_ref.fetch_add(1, cuda::memory_order_relaxed);
  }
}

// for each thread block we get a private bin
template <size_t NumBins = 256>
__global__ void histogram_kernel_private_bins(
    unsigned char *__restrict__ image, unsigned int *__restrict__ bins,
    unsigned int *__restrict__ bins_pool, size_t width, size_t height) {
  int tx = threadIdx.x;
  int pool_index = blockIdx.x * NumBins;
  int imsize = width * height;
  int tid = blockIdx.x * blockDim.x + tx;

  unsigned int *priv_bins = &bins_pool[pool_index];
  // update bins_pool
  if (tid < imsize) {
    unsigned char px = image[tid];
    cuda::atomic_ref<unsigned int, cuda::thread_scope_device> b_ref(
        priv_bins[px]);
    b_ref.fetch_add(1, cuda::memory_order_relaxed);
  }
  // sync
  auto block = cg::this_thread_block();
  cg::sync(block);

  // update bins from bin pool
  for (size_t i = tx; i < NumBins; i += blockDim.x) {
    if (priv_bins[i] > 0) {

      cuda::atomic_ref<unsigned int, cuda::thread_scope_device> b_ref(bins[i]);
      b_ref.fetch_add(priv_bins[i], cuda::memory_order_relaxed);
    }
  }
}

template <size_t NumBins = 256>
__global__ void
histogram_kernel_tiled_private_bins(unsigned char *__restrict__ image,
                                    unsigned int *__restrict__ bins,
                                    size_t width, size_t height) {
  __shared__ unsigned int bins_pool[NumBins];
  int tid = blockDim.x * blockIdx.x + threadIdx.x;
  int imsize = width * height;

  // block stride and fill the pool
  for (size_t i = threadIdx.x; i < NumBins; i += blockDim.x) {
    bins_pool[i] = 0;
  }
  auto block = cg::this_thread_block();
  cg::sync(block);

  if (tid < imsize) {
    unsigned char px = image[tid];
    cuda::atomic_ref<unsigned int, cuda::thread_scope_device> b_ref(
        bins_pool[px]);
    b_ref.fetch_add(1, cuda::memory_order_relaxed);
  }

  cg::sync(block);

  //
  for (size_t i = threadIdx.x; i < NumBins; i += blockDim.x) {
    if (bins_pool[i] > 0) {
      cuda::atomic_ref<unsigned int, cuda::thread_scope_device> b_ref(bins[i]);
      b_ref.fetch_add(bins_pool[i], cuda::memory_order_relaxed);
    }
  }
}

template <size_t NumBins = 256, size_t CoarseFactor = 3>
__global__ void histogram_kernel_tiled_private_bins_with_coarsening(
    unsigned char *__restrict__ image, unsigned int *__restrict__ bins,
    size_t width, size_t height) {
  __shared__ unsigned int bins_pool[NumBins];

  // block stride
  for (size_t i = threadIdx.x; i < NumBins; i += blockDim.x) {
    bins_pool[i] = 0;
  }
  auto block = cg::this_thread_block();
  cg::sync(block);

  //
  // each block does CoarseFactor times more work so
  int work_chunk = blockDim.x;
  int work_size = work_chunk * CoarseFactor;
  int imsize = width * height;

  //
  int work_start = blockIdx.x * work_size;
  for (size_t c = 0; c < CoarseFactor; c++) {
    int segment = work_start + c * work_chunk + threadIdx.x;
    if (segment < imsize) {
      unsigned char px = image[segment];
      cuda::atomic_ref<unsigned int, cuda::thread_scope_device> b_ref(
          bins_pool[px]);
      b_ref.fetch_add(1, cuda::memory_order_relaxed);
    }
  }

  cg::sync(block);

  for (size_t i = threadIdx.x; i < NumBins; i += blockDim.x) {
    if (bins_pool[i] > 0) {
      cuda::atomic_ref<unsigned int, cuda::thread_scope_device> b_ref(bins[i]);
      b_ref.fetch_add(bins_pool[i], cuda::memory_order_relaxed);
    }
  }
}

// ---------------------------------------------------------------------------
// Host harness: ./histogram [n_pixels=16777216] [uniform|skewed|const] [iters=20]
// All kernels are instantiated with 256 bins so the pixel value is the bin.
// ---------------------------------------------------------------------------
constexpr size_t kBins = 256;
constexpr size_t kCoarse = 4;
constexpr int kBlock = 256;

static bool bench(const char *name, const std::vector<unsigned> &ref,
                  size_t nbytes, const unsigned *d_bins, int iters,
                  const std::function<void()> &reset,
                  const std::function<void()> &launch) {
  // correctness run (doubles as warm-up)
  reset();
  launch();
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  std::vector<unsigned> got(kBins);
  CHECK(cudaMemcpy(got.data(), d_bins, kBins * sizeof(unsigned),
                   cudaMemcpyDeviceToHost));
  bool ok = (got == ref);

  cudaEvent_t t0, t1;
  CHECK(cudaEventCreate(&t0));
  CHECK(cudaEventCreate(&t1));
  float total_ms = 0.f;
  for (int i = 0; i < iters; i++) {
    reset(); // outside the timed region
    CHECK(cudaEventRecord(t0));
    launch();
    CHECK(cudaEventRecord(t1));
    CHECK(cudaEventSynchronize(t1));
    float ms = 0.f;
    CHECK(cudaEventElapsedTime(&ms, t0, t1));
    total_ms += ms;
  }
  CHECK(cudaGetLastError());
  float ms = total_ms / iters;
  double gbs = nbytes / (ms * 1e-3) / 1e9;
  std::printf("%-34s %s  %8.3f ms  %7.1f GB/s read\n", name,
              ok ? "ok  " : "FAIL", ms, gbs);
  CHECK(cudaEventDestroy(t0));
  CHECK(cudaEventDestroy(t1));
  return ok;
}

int main(int argc, char **argv) {
  size_t n = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : (1u << 24);
  const char *mode = argc > 2 ? argv[2] : "uniform";
  int iters = argc > 3 ? std::atoi(argv[3]) : 20;

  // host image + CPU reference
  std::vector<unsigned char> img(n);
  std::mt19937 rng(123);
  std::uniform_int_distribution<int> any(0, 255), coin(0, 99);
  for (size_t i = 0; i < n; i++) {
    if (!std::strcmp(mode, "const"))
      img[i] = 7;
    else if (!std::strcmp(mode, "skewed")) // 90% of pixels hit one bin
      img[i] = coin(rng) < 90 ? 7 : any(rng);
    else
      img[i] = any(rng);
  }
  std::vector<unsigned> ref(kBins, 0);
  for (size_t i = 0; i < n; i++) ref[img[i]]++;

  // device buffers
  unsigned char *d_img;
  unsigned *d_bins, *d_pool;
  size_t grid = (n + kBlock - 1) / kBlock;
  size_t grid_c = (n + kBlock * kCoarse - 1) / (kBlock * kCoarse);
  CHECK(cudaMalloc(&d_img, n));
  CHECK(cudaMalloc(&d_bins, kBins * sizeof(unsigned)));
  CHECK(cudaMalloc(&d_pool, grid * kBins * sizeof(unsigned)));
  CHECK(cudaMemcpy(d_img, img.data(), n, cudaMemcpyHostToDevice));

  auto reset = [&] {
    CHECK(cudaMemset(d_bins, 0, kBins * sizeof(unsigned)));
    CHECK(cudaMemset(d_pool, 0, grid * kBins * sizeof(unsigned)));
  };

  std::printf("n=%zu mode=%s block=%d peak DRAM %.1f GB/s\n", n, mode, kBlock,
              peak_dram_gbs());

  // image is treated as a 1-row image: width = n, height = 1
  bool all = true;
  all &= bench("basic (global atomics)", ref, n, d_bins, iters, reset, [&] {
    basic_histogram_kernel<<<grid, kBlock>>>(d_img, d_bins, n, 1);
  });
  all &= bench("private bins in global pool", ref, n, d_bins, iters, reset, [&] {
    histogram_kernel_private_bins<kBins>
        <<<grid, kBlock>>>(d_img, d_bins, d_pool, n, 1);
  });
  all &= bench("shared-memory private bins", ref, n, d_bins, iters, reset, [&] {
    histogram_kernel_tiled_private_bins<kBins>
        <<<grid, kBlock>>>(d_img, d_bins, n, 1);
  });
  all &= bench("shared bins + coarsening (x4)", ref, n, d_bins, iters, reset,
               [&] {
                 histogram_kernel_tiled_private_bins_with_coarsening<kBins,
                                                                     kCoarse>
                     <<<grid_c, kBlock>>>(d_img, d_bins, n, 1);
               });

  std::printf(all ? "ALL PASS\n" : "SOME FAILED\n");
  CHECK(cudaFree(d_img));
  CHECK(cudaFree(d_bins));
  CHECK(cudaFree(d_pool));
  return all ? 0 : 1;
}
