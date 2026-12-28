// from bevfusion/ops/bev_pool

/*
from:
https://github.com/open-mmlab/mmdetection3d/blob/v1.4.0/projects/BEVFusion/bevfusion/ops/bev_pool/src/bev_pool_cuda.cu
repository at commit fe25f7a51d36e37
 */

#include <stdio.h>
#include <stdlib.h>

#include "../common/bench.cuh"
#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

/*
  Function: pillar pooling
  Args:
    b                : batch size
    d                : depth of the feature map
    h                : height of pooled feature map
    w                : width of pooled feature map
    n                : number of input points
    c                : number of channels
    n_intervals      : number of unique points
    x                : input features, FloatTensor[n, c]
    geom_feats       : input coordinates, IntTensor[n, 4]
    interval_lengths : starting position for pooled point,
  IntTensor[n_intervals] interval_starts  : how many points in each pooled
  point, IntTensor[n_intervals] out              : output features,
  FloatTensor[b, d, h, w, c]
*/
__global__ void bev_pool_kernel(int b, int d, int h, int w, int n, int c,
                                int n_intervals, const float *__restrict__ x,
                                const int *__restrict__ geom_feats,
                                const int *__restrict__ interval_starts,
                                const int *__restrict__ interval_lengths,
                                float *__restrict__ out) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int index = idx / c;
  int cur_c = idx % c;
  if (index >= n_intervals)
    return;
  int interval_start = interval_starts[index];
  int interval_length = interval_lengths[index];
  const int *cur_geom_feats = geom_feats + interval_start * 4;
  const float *cur_x = x + interval_start * c + cur_c;
  float *cur_out = out + cur_geom_feats[3] * d * h * w * c +
                   cur_geom_feats[2] * h * w * c + cur_geom_feats[0] * w * c +
                   cur_geom_feats[1] * c + cur_c;
  float psum = 0;
  for (int i = 0; i < interval_length; i++) {
    psum += cur_x[i * c];
  }
  *cur_out = psum;
}

__global__ void bev_pool_kernel_v2(int b, int d, int h, int w, int n, int c,
                                   int dhwc, int hwc, int wc, int n_intervals,
                                   const float *__restrict__ x,
                                   const int *__restrict__ geom_feats,
                                   const int *__restrict__ interval_starts,
                                   const int *__restrict__ interval_lengths,
                                   float *__restrict__ out) {
  int index = blockIdx.x;
  int cur_c = threadIdx.x;
  if (index >= n_intervals)
    return;
  int interval_start = interval_starts[index];
  int interval_length = interval_lengths[index];
  const int4 *geom_feats4 = reinterpret_cast<const int4 *>(geom_feats);
  const int4 cur_geom_feats = geom_feats4[interval_start];
  const float *cur_x = x + interval_start * c + cur_c;
  int w_term = cur_geom_feats.w * dhwc;
  int z_term = cur_geom_feats.z * hwc;
  int x_term = cur_geom_feats.x * wc;
  int y_term = cur_geom_feats.y * c;
  float *cur_out = out + w_term + z_term + x_term + y_term + cur_c;
  float psum = 0;
  for (size_t i = 0; i < interval_length; i++) {
    psum += cur_x[i * c];
  }
  *cur_out = psum;
}

__global__ void bev_pool_kernel_v3(int b, int d, int h, int w, int n, int c,
                                   int dhwc, int hwc, int wc, int n_intervals,
                                   const float *__restrict__ x,
                                   const int *__restrict__ geom_feats,
                                   const int *__restrict__ interval_starts,
                                   const int *__restrict__ interval_lengths,
                                   float *__restrict__ out) {
  int index = blockIdx.x;
  if (index >= n_intervals)
    return;
  int interval_start = interval_starts[index];
  int interval_length = interval_lengths[index];
  const int4 *geom_feats4 = reinterpret_cast<const int4 *>(geom_feats);
  const int4 cur_geom_feats = geom_feats4[interval_start];
  int x_start = interval_start * c;
  for (int cur_c = threadIdx.x; cur_c < c; cur_c += blockDim.x) {
    const float *cur_x = x + x_start + cur_c;
    int w_term = cur_geom_feats.w * dhwc;
    int z_term = cur_geom_feats.z * hwc;
    int x_term = cur_geom_feats.x * wc;
    int y_term = cur_geom_feats.y * c;
    float *cur_out = out + w_term + z_term + x_term + y_term + cur_c;
    float psum = 0;
    for (size_t i = 0; i < interval_length; i++) {
      psum += cur_x[i * c];
    }
    *cur_out = psum;
  }
}

// v4: v2's per-thread work, but the launch no longer needs c to be a good block
// size.
//   block = (tx, ty): tx threads cover a tile of channels, ty intervals share
//   the block grid  = (ceil(n_intervals / ty), ceil(c / tx)): grid.y walks the
//   channel tiles
// So c > 1024 works, small c packs several intervals into one block (no 1-warp
// blocks), and every warp stays inside one interval (tx is a multiple of 32),
// so its lanes share a trip count.
__global__ void bev_pool_kernel_v4(int b, int d, int h, int w, int n, int c,
                                   long long dhwc, long long hwc, long long wc,
                                   int n_intervals, const float *__restrict__ x,
                                   const int *__restrict__ geom_feats,
                                   const int *__restrict__ interval_starts,
                                   const int *__restrict__ interval_lengths,
                                   float *__restrict__ out) {
  int index = blockIdx.x * blockDim.y + threadIdx.y;
  int cur_c = blockIdx.y * blockDim.x + threadIdx.x;
  if (index >= n_intervals || cur_c >= c)
    return;
  int interval_start = interval_starts[index];
  int interval_length = interval_lengths[index];
  const int4 g = reinterpret_cast<const int4 *>(geom_feats)[interval_start];
  const float *cur_x = x + (size_t)interval_start * c + cur_c;
  long long out_offset = (long long)g.w * dhwc + (long long)g.z * hwc +
                         (long long)g.x * wc + (long long)g.y * c + cur_c;
  float psum = 0;
  for (int i = 0; i < interval_length; i++) {
    psum += cur_x[(size_t)i * c];
  }
  out[out_offset] = psum;
}

/*
  Function: pillar pooling backward
  Args:
    b                : batch size
    d                : depth of the feature map
    h                : height of pooled feature map
    w                : width of pooled feature map
    n                : number of input points
    c                : number of channels
    n_intervals      : number of unique points
    out_grad         : gradient of the BEV fmap from top, FloatTensor[b, d, h,
  w, c] geom_feats       : input coordinates, IntTensor[n, 4] interval_lengths :
  starting position for pooled point, IntTensor[n_intervals] interval_starts  :
  how many points in each pooled point, IntTensor[n_intervals] x_grad : gradient
  of the image fmap, FloatTensor
*/
__global__ void bev_pool_grad_kernel(int b, int d, int h, int w, int n, int c,
                                     int n_intervals,
                                     const float *__restrict__ out_grad,
                                     const int *__restrict__ geom_feats,
                                     const int *__restrict__ interval_starts,
                                     const int *__restrict__ interval_lengths,
                                     float *__restrict__ x_grad) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int index = idx / c;
  int cur_c = idx % c;
  if (index >= n_intervals)
    return;
  int interval_start = interval_starts[index];
  int interval_length = interval_lengths[index];

  const int *cur_geom_feats = geom_feats + interval_start * 4;
  float *cur_x_grad = x_grad + interval_start * c + cur_c;

  const float *cur_out_grad = out_grad + cur_geom_feats[3] * d * h * w * c +
                              cur_geom_feats[2] * h * w * c +
                              cur_geom_feats[0] * w * c +
                              cur_geom_feats[1] * c + cur_c;
  for (int i = 0; i < interval_length; i++) {
    cur_x_grad[i * c] = *cur_out_grad;
  }
}

void bev_pool(int b, int d, int h, int w, int n, int c, int n_intervals,
              const float *x, const int *geom_feats, const int *interval_starts,
              const int *interval_lengths, float *out) {
  bev_pool_kernel<<<(int)ceil(((double)n_intervals * c / 256)), 256>>>(
      b, d, h, w, n, c, n_intervals, x, geom_feats, interval_starts,
      interval_lengths, out);
}

void bev_pool_v2(int b, int d, int h, int w, int n, int c, int n_intervals,
                 const float *x, const int *geom_feats,
                 const int *interval_starts, const int *interval_lengths,
                 float *out) {
  const int nb_threads = c;
  dim3 block(nb_threads, 1, 1);
  int nb_blocks = (n_intervals * c + nb_threads - 1) / nb_threads;
  dim3 grid(nb_blocks, 1, 1);
  int dhwc = d * h * w * c;
  int hwc = h * w * c;
  int wc = w * c;
  bev_pool_kernel_v2<<<grid, block>>>(b, d, h, w, n, c, dhwc, hwc, wc,
                                      n_intervals, x, geom_feats,
                                      interval_starts, interval_lengths, out);
}

void bev_pool_v3(int b, int d, int h, int w, int n, int c, int n_intervals,
                 const float *x, const int *geom_feats,
                 const int *interval_starts, const int *interval_lengths,
                 float *out) {
  const int nb_threads = c > 256 ? 256 : c;
  dim3 block(nb_threads, 1, 1);
  int nb_blocks = (n_intervals * c + nb_threads - 1) / nb_threads;
  dim3 grid(nb_blocks, 1, 1);
  int dhwc = d * h * w * c;
  int hwc = h * w * c;
  int wc = w * c;
  bev_pool_kernel_v3<<<grid, block>>>(b, d, h, w, n, c, dhwc, hwc, wc,
                                      n_intervals, x, geom_feats,
                                      interval_starts, interval_lengths, out);
}

void bev_pool_v4(int b, int d, int h, int w, int n, int c, int n_intervals,
                 const float *x, const int *geom_feats,
                 const int *interval_starts, const int *interval_lengths,
                 float *out) {
  // channel tile: the largest of 256/128/64/32 that divides c, so no lane idles
  // in the last tile; otherwise round c up to a multiple of 32 (capped at 256)
  // and guard the tail
  int tx;
  if (c % 256 == 0)
    tx = 256;
  else if (c % 128 == 0)
    tx = 128;
  else if (c % 64 == 0)
    tx = 64;
  else if (c % 32 == 0)
    tx = 32;
  else
    tx = std::min(256, (c + 31) / 32 * 32);
  int ty =
      std::max(1, 256 / tx); // pack intervals so a block has about 256 threads
  dim3 block(tx, ty, 1);
  dim3 grid((n_intervals + ty - 1) / ty, (c + tx - 1) / tx, 1);
  long long wc = (long long)w * c;
  long long hwc = (long long)h * wc;
  long long dhwc = (long long)d * hwc;
  bev_pool_kernel_v4<<<grid, block>>>(b, d, h, w, n, c, dhwc, hwc, wc,
                                      n_intervals, x, geom_feats,
                                      interval_starts, interval_lengths, out);
}

void bev_pool_grad(int b, int d, int h, int w, int n, int c, int n_intervals,
                   const float *out_grad, const int *geom_feats,
                   const int *interval_starts, const int *interval_lengths,
                   float *x_grad) {
  bev_pool_grad_kernel<<<(int)ceil(((double)n_intervals * c / 256)), 256>>>(
      b, d, h, w, n, c, n_intervals, out_grad, geom_feats, interval_starts,
      interval_lengths, x_grad);
}

// ---------------------------------------------------------------------------
// Host harness: ./bev_pool [h=w=128] [b=2] [occupancy_pct=50] [max_len=8]
// (REPS=n for timed launches) A synthetic point cloud: the (b, d=1, h, w) cells
// that are occupied each get 1..max_len points, stored sorted by cell so every
// interval is contiguous. Both kernels are checked against a CPU sum in the
// same order and timed for several channel counts c (the block size of v2).
// Layout: geom_feats[k] = {row (h), col (w), z (d), batch}; out is [b, d, h, w,
// c].
// ---------------------------------------------------------------------------
struct Problem {
  int b, d, h, w, c, n, n_intervals;
  std::vector<float> x;
  std::vector<int> geom, starts, lens;
};

static Problem make_problem(int b, int d, int h, int w, int c, double occupancy,
                            int max_len, unsigned seed) {
  Problem p{b, d, h, w, c, 0, 0, {}, {}, {}, {}};
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> u(0.0, 1.0);
  std::uniform_int_distribution<int> len(1, max_len);
  for (int bi = 0; bi < b; bi++)
    for (int zi = 0; zi < d; zi++)
      for (int hi = 0; hi < h; hi++)
        for (int wi = 0; wi < w; wi++) {
          if (u(rng) >= occupancy)
            continue;
          int L = len(rng);
          p.starts.push_back(p.n);
          p.lens.push_back(L);
          for (int k = 0; k < L; k++) {
            p.geom.insert(p.geom.end(), {hi, wi, zi, bi});
            p.n++;
          }
        }
  p.n_intervals = (int)p.starts.size();
  p.x = random_vec((size_t)p.n * c, seed + 1);
  return p;
}

static void bev_pool_cpu(const Problem &p, std::vector<float> &out) {
  const size_t wc = (size_t)p.w * p.c, hwc = (size_t)p.h * wc,
               dhwc = (size_t)p.d * hwc;
  for (int k = 0; k < p.n_intervals; k++) {
    const int s = p.starts[k], L = p.lens[k];
    const int *g = &p.geom[(size_t)s * 4];
    const size_t base = (size_t)g[3] * dhwc + (size_t)g[2] * hwc +
                        (size_t)g[0] * wc + (size_t)g[1] * p.c;
    for (int ch = 0; ch < p.c; ch++) {
      float sum = 0.f;
      for (int i = 0; i < L; i++)
        sum += p.x[(size_t)(s + i) * p.c + ch];
      out[base + ch] = sum;
    }
  }
}

static int *int_to_device(const std::vector<int> &h) {
  int *d = nullptr;
  CHECK(cudaMalloc(&d, h.size() * sizeof(int)));
  CHECK(
      cudaMemcpy(d, h.data(), h.size() * sizeof(int), cudaMemcpyHostToDevice));
  return d;
}

int main(int argc, char **argv) {
  const int hw = argc > 1 ? std::atoi(argv[1]) : 128;
  const int b = argc > 2 ? std::atoi(argv[2]) : 2;
  const double occ = (argc > 3 ? std::atoi(argv[3]) : 50) / 100.0;
  const int max_len = argc > 4 ? std::atoi(argv[4]) : 8;
  const int d = 1;
  std::printf("peak DRAM %.1f GB/s\n", peak_dram_gbs());

  // c is the block size of v2: 7 is ragged, 32 is one warp, 80 is the usual
  // BEVFusion width
  const int cs[] = {7, 32, 64, 80, 128, 256, 1024, 1100};
  bool all = true;
  for (int c : cs) {
    Problem p = make_problem(b, d, hw, hw, c, occ, max_len, 1234);
    const size_t out_n = (size_t)b * d * hw * hw * c;
    std::vector<float> ref(out_n, 0.f);
    bev_pool_cpu(p, ref);

    float *d_x = to_device(p.x), *d_out = device_alloc(out_n);
    int *d_geom = int_to_device(p.geom), *d_starts = int_to_device(p.starts),
        *d_lens = int_to_device(p.lens);
    const double flops = (double)p.n * c;
    const double bytes = ((double)p.n * c + (double)p.n_intervals * c) * 4 +
                         (double)p.n_intervals * (16 + 8);
    std::printf("-- c=%d  b=%d h=w=%d  n_intervals=%d  n=%d\n", c, b, hw,
                p.n_intervals, p.n);

    all &= check_and_time("bev_pool (v1)", d_out, ref, flops, bytes, 0x00, [&] {
      bev_pool(b, d, hw, hw, p.n, c, p.n_intervals, d_x, d_geom, d_starts,
               d_lens, d_out);
    });
    if (c > 1024) {
      std::printf("%-34s SKIP  block of c=%d threads exceeds 1024\n",
                  "bev_pool_v2", c);
    } else {
      all &= check_and_time("bev_pool_v2", d_out, ref, flops, bytes, 0x00, [&] {
        bev_pool_v2(b, d, hw, hw, p.n, c, p.n_intervals, d_x, d_geom, d_starts,
                    d_lens, d_out);
      });
    }
    all &= check_and_time("bev_pool_v3", d_out, ref, flops, bytes, 0x00, [&] {
      bev_pool_v3(b, d, hw, hw, p.n, c, p.n_intervals, d_x, d_geom, d_starts,
                  d_lens, d_out);
    });
    all &= check_and_time("bev_pool_v4 (tile + pack)", d_out, ref, flops, bytes,
                          0x00, [&] {
                            bev_pool_v4(b, d, hw, hw, p.n, c, p.n_intervals,
                                        d_x, d_geom, d_starts, d_lens, d_out);
                          });
    CHECK(cudaFree(d_x));
    CHECK(cudaFree(d_out));
    CHECK(cudaFree(d_geom));
    CHECK(cudaFree(d_starts));
    CHECK(cudaFree(d_lens));
  }
  std::printf(all ? "ALL PASS\n" : "SOME FAILED\n");
  return all ? 0 : 1;
}
