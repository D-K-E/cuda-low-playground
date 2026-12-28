// 62 Fix it: per-row mean and max of a matrix (this works, but it's slow)
// ---------------------------------------------------------------------------
// WHY: The usual interview shape: someone hands you working code and asks you
// to make it faster. Nobody tells you what's wrong; finding it is the job. The
// method, every time:
//   1. FLOOR: how fast could this possibly be? bytes moved / peak GB/s (printed
//   below).
//   2. GUESS: read the code and say why it is slower than that. Write it down.
//   3. CHANGE ONE THING, re-run, compare with the guess.
//   4. STOP when you are near the floor (or the target) and say why the rest
//   isn't worth it.
// Same steps with or without a profiler: with one, it confirms the guess;
// without, timing does.
//
// TASK: row_stats / launch_row_stats below start as an exact copy of
// row_stats_baseline.
//   Make them at least 2x faster than the baseline (timed below), with the same
//   results: mean[r] = average of row r, mx[r] = largest value in row r, for an
//   R x C row-major matrix. You may change the kernel AND the launch
//   configuration. Keep the function signatures. Before editing, fill in NOTES.
//   Hints at the bottom: read them only after 15 minutes stuck.
// NOTES (yours): floor = ___ ms;  slow because ___;  plan: ___;  result: ___ ms
// (___x) SAY IT: "Each thread walked its own row, so the 32 lanes of a warp
// read addresses a whole row apart: one sector per lane per load. I gave each
// row to a warp so the lanes read neighbouring floats, and combined the partial
// sums and maxima with shuffles. It went from X to Y GB/s against a peak of Z."
#include "check.cuh"

// Given: the original code, kept unchanged for the timing comparison.
__global__ void row_stats_baseline(const float *in, float *mean, float *mx,
                                   int R, int C) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= R)
    return;
  float s = 0.f, m = -INFINITY;
  for (int c = 0; c < C; ++c) {
    float v = in[size_t(r) * C + c];
    s += v;
    m = fmaxf(m, v);
  }
  mean[r] = s / C;
  mx[r] = m;
}

void launch_row_stats_baseline(const float *in, float *mean, float *mx, int R,
                               int C) {
  row_stats_baseline<<<ceil_div(R, 256), 256>>>(in, mean, mx, R, C);
}

// TODO: this works but is slow. Make it fast (see TASK in the header)
__global__ void row_stats_v1(const float *in, float *mean, float *mx, int R,
                             int C) {
  // assuming gridDim.x == number of rows
  // and blockDim.x == number of columns
  int col = threadIdx.x;
  int row = blockIdx.x;
  if (row >= R) {
    return;
  }
  float s = 0.f;
  float m = -INFINITY;
  size_t N = R * C;
  for (size_t x = col; x < C; x += blockDim.x) {
    if (row < R && col < C) {
      float v = in[row * C + col];
      s += v;
      m = fmaxf(m, v);
    }
  }
  mean[r] = s / C;
  mx[r] = m;
}

void launch_row_stats_v1(const float *in, float *mean, float *mx, int R,
                         int C) {
  size_t N = R * C;
  row_stats<<<ceil_div(N, C), C>>>(in, mean, mx, R, C);
}

__global__ void row_stats_v2(const float *in, float *mean, float *mx, int R,
                             int C) {
  // assuming gridDim.x == number of rows
  int r = blockIdx.x;
  float s = 0.f;
  float m = -INFINITY;
  for (size_t c = threadIdx.x; c < C; c += blockDim.x) {
    if (c < C && r < R) {
      float v = in[r * C + c];
      s += v;
      m = fmaxf(m, v);
    }
  }

  mean[r] = s / C;
  mx[r] = m;
}

void launch_row_stats_v2(const float *in, float *mean, float *mx, int R,
                         int C) {
  const size_t nb_threads = 32;
  dim3 block(nb_threads, nb_threads, 1);
  dim3 grid(R, 1, 1);
  row_stats<<<grid, block>>>(in, mean, mx, R, C);
}

int main() {
  {
    int R = 1000, C = 777;
    auto h = random_vec(size_t(R) * C, 620);
    std::vector<float> rm(R), rx(R);
    for (int r = 0; r < R; ++r) {
      double s = 0;
      float m = -INFINITY;
      for (int c = 0; c < C; ++c)
        s += h[size_t(r) * C + c], m = std::max(m, h[size_t(r) * C + c]);
      rm[r] = float(s / C), rx[r] = m;
    }
    Dev<float> in(h), mean(R), mx(R);
    mean.zero(), mx.zero();
    launch_row_stats(in.p, mean.p, mx.p, R, C);
    CUDA_OK(cudaGetLastError());
    CHECK(max_err(mean.down(), rm) < 1e-5, "1000 x 777: means match the CPU");
    CHECK(max_err(mx.down(), rx) == 0,
          "1000 x 777: maxima match the CPU exactly");
  }
  {
    int R = 16384, C = 1024;
    auto h = random_vec(size_t(R) * C, 621);
    Dev<float> in(h), m0(R), x0(R), m1(R), x1(R);
    float tb =
        time_ms([&] { launch_row_stats_baseline(in.p, m0.p, x0.p, R, C); });
    float tm = time_ms([&] { launch_row_stats(in.p, m1.p, x1.p, R, C); });
    CUDA_OK(cudaGetLastError());
    CHECK(max_err(m1.down(), m0.down()) < 1e-5 &&
              max_err(x1.down(), x0.down()) == 0,
          "16384 x 1024: same results as the baseline");
    double bytes = double(R) * C * 4, peak = peak_dram_gbs();
    std::printf(
        "  %d x %d floats (%.0f MB). Floor at peak %.0f GB/s: %.3f ms\n", R, C,
        bytes / 1e6, peak, bytes / peak / 1e6);
    std::printf("  baseline %7.3f ms  %6.1f GB/s\n", tb, bytes / tb / 1e6);
    std::printf("  yours    %7.3f ms  %6.1f GB/s  (%.1fx)\n", tm,
                bytes / tm / 1e6, tb / tm);
    CHECK(tb / tm >= 2.0, "at least 2x faster than the baseline");
  }
  return report("62_fix_row_stats");
}

// HINTS (only after 15 minutes stuck)
// 1. Thread r reads in[r*C + c]. For a fixed c, what are the addresses of lanes
// 0, 1, 2 of a warp?
// 2. How many 32-byte sectors does one load instruction of the warp touch?
// Compare with drill 01.
// 3. Let a whole warp share one row: lane l reads columns l, l+32, l+64, ...
// Then each lane has a
//    partial sum and a partial max: combine them across the warp (drill 03,
//    __shfl_xor_sync).
// 4. The launch must change too: one row per WARP now, so 8 rows per 256-thread
// block.
