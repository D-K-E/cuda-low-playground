// 15 Numerically stable softmax in one pass: the online (max, sum) update, one
// warp per row
// ---------------------------------------------------------------------------
// WHY: softmax(x)_i = exp(x_i) / sum_j exp(x_j). With logits around 100,
// exp(100) = 2.7e43 overflows float (max 3.4e38): inf / inf = NaN. The fix is
// to subtract the row max m: exp(x_i - m) <= 1. Done naively that is 3 passes
// over the row (max, sum, normalise). The ONLINE form keeps a running pair (m,
// s) = (max so far, sum of exp(x - m) so far) and merges pairs exactly:
//     combine((m, s), (m2, s2)):  M = max(m, m2);  s = s * exp(m - M) + s2 *
//     exp(m2 - M);  m = M
// Trace on the row [1, 3, 2]:
//     start (-inf, 0)
//     x = 1: M = 1, s = 0 * 0 + 1 * e^0          = 1               -> (1, 1)
//     x = 3: M = 3, s = 1 * e^-2 + 1             = 1.1353          ->
//     (3, 1.1353) x = 2: M = 3, s = 1.1353 + e^-1            = 1.5032 ->
//     (3, 1.5032) check: e^-2 + e^0 + e^-1 = 0.1353 + 1 + 0.3679 = 1.5032
// Each lane folds its own elements into a pair, then the warp merges the 32
// pairs with
// __shfl_xor_sync (every lane gets the result), then one more pass writes exp(x
// - m) / s. Same merge is the core of FlashAttention (softmax over K tiles
// without storing the scores). Guard: two empty pairs (-inf, 0) would compute
// exp(-inf - -inf) = NaN; skip when M == -inf.
//
// TASK:
//   combine(m, s, m2, s2): the formula above, in place, returning early if M ==
//   -INFINITY. softmax_rows(x, y, rows, n): one warp per row (row = global tid
//   / 32, return if >= rows);
//     m = -INFINITY, s = 0; for i = lane; i < n; i += 32: combine(m, s, x[i],
//     1); for o = 16, 8, 4, 2, 1: combine(m, s, shfl_xor(m, o), shfl_xor(s,
//     o)); for i = lane; i < n; i += 32: y[i] = expf(x[i] - m) / s.   (x, y
//     offset by row * n)
// SAY IT: "I subtract the running max so nothing overflows, and use the online
// update to merge partial (max, sum) pairs, so one read of the row computes the
// denominator. It is exact, not an approximation, and it is the same trick
// FlashAttention uses across tiles."
#include "check.cuh"
#include <cooperative_groups.h>

// rolling max, basically a running max with running sum of exp
__device__ void combine(float &m, float &s, float m2, float s2) {
  // TODO: implement (see TASK in the header)
  float M = max(m, m2);
  if (M == -INFINITY) {
    return;
  }
  s = s * exp(m - M);
  s += s2 * exp(m2 - M);
  m = M;
}

__global__ void softmax_rows(const float *__restrict__ x, float *__restrict__ y,
                             int rows, int n) {
  // TODO: implement (see TASK in the header)
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  constexpr int wrap_size = 32;
  int warp_id = tid / warp_size;
  if (warp_id > rows) {
    return;
  }
  float m = -INFINITY;
  float s = 0.f;

  int lane = threadIdx.x % warp_size;
  auto block = cg::this_thread_block();
  auto g = cg::tiled_partition<warp_size>(block);

  // warp stride
  for (size_t i = lane; i < n; i += warp_size) {
    combine(m, s, x[i], 1.0f);
  }
  for (size_t o = warp_size / 2; o > 0; o /= 2) {
    // sync lanes with xor
    auto m2 = g.shfl_xor(m, o);
    auto s2 = g.shfl_xor(s, o);
    combine(m, s, m2, s2);
  }
  //

  // assign to output
  for (size_t i = lane; i < n; i += warp_size) {
    y[i] = expf(x[i] - m) / s;
  }
}

// Given: the textbook version without the max. Overflows for large logits.
__global__ void softmax_naive(const float *x, float *y, int rows, int n) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows)
    return;
  float s = 0.f;
  for (int i = 0; i < n; ++i)
    s += expf(x[size_t(row) * n + i]);
  for (int i = 0; i < n; ++i)
    y[size_t(row) * n + i] = expf(x[size_t(row) * n + i]) / s;
}

std::vector<float> cpu_softmax(const std::vector<float> &x, int rows, int n) {
  std::vector<float> y(x.size());
  for (int r = 0; r < rows; ++r) {
    double m = -1e300, s = 0;
    for (int i = 0; i < n; ++i)
      m = std::max(m, double(x[r * n + i]));
    for (int i = 0; i < n; ++i)
      s += std::exp(x[r * n + i] - m);
    for (int i = 0; i < n; ++i)
      y[r * n + i] = float(std::exp(x[r * n + i] - m) / s);
  }
  return y;
}

bool has_nan(const std::vector<float> &v) {
  for (float f : v)
    if (std::isnan(f))
      return true;
  return false;
}

int main() {
  for (int n : {10, 1000}) { // 10 < 32: most lanes hold an empty pair
    for (float scale : {5.f, 1000.f}) {
      int rows = 37;
      auto x = random_vec(size_t(rows) * n, 60 + n, -scale, scale);
      Dev<float> dx(x), dy(x.size());
      dy.zero();
      softmax_rows<<<ceil_div(rows * 32, 128), 128>>>(dx.p, dy.p, rows, n);
      CUDA_OK(cudaGetLastError());
      auto got = dy.down();
      char msg[80];
      std::snprintf(msg, sizeof msg,
                    "n = %d, logits in +-%.0f: matches the CPU, no NaN", n,
                    scale);
      CHECK(!has_nan(got) && max_err(got, cpu_softmax(x, rows, n)) < 1e-5, msg);
      double sum = 0;
      for (int i = 0; i < n; ++i)
        sum += got[i];
      CHECK_NEAR(sum, 1.0, 1e-4, "row 0 sums to 1");
      if (scale > 100) {
        softmax_naive<<<1, 64>>>(dx.p, dy.p, rows, n);
        CUDA_OK(cudaGetLastError());
        std::printf("  n = %4d, logits +-1000: naive softmax has NaN: %s\n", n,
                    has_nan(dy.down()) ? "yes" : "no");
      }
    }
  }
  return report("15_online_softmax");
}
