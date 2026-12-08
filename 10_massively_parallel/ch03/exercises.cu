// Chapter 3 exercises: three matrix-multiplication designs and matrix-vector.
//
//   1a. matmul_row   : each thread produces one output ROW of P
//   1b. matmul_col   : each thread produces one output COLUMN of P
//   1c. (analysis)   : see the numbers this program prints, then fill in the
//                      pros / cons block below.
//   2.  matvec       : a = B c, one thread per output element
//
// Shapes (row-major, single precision). The matrices are NOT assumed square in
// question 1:
//     M is m_rows x k_inner,  N is k_inner x n_cols,  P is m_rows x n_cols
//     row stride of M = k_inner, of N = n_cols, of P = n_cols
// Question 2 is square by its own statement: B is n x n, c and a have n
// entries.
//
// WHAT YOU WRITE: the kernel bodies AND the execution configuration. Each
// launcher builds a LaunchConfig (grid, block), launches with it and returns
// it, so the harness can show what you chose and check it:
//   * the block size is legal (at most 1024 threads) and sensible (a multiple
//     of 32),
//   * the grid covers every work item for ANY size (ceil-divide, do not
//     assume the size divides the block),
//   * how many threads are launched versus how many the design needs.
// The shapes include sizes above 1024 (one block of "one thread per row" cannot
// cover them) and sizes of 1.
//
// Until you fill the TODOs the checks print WRONG, which is the point.
// Build and run:  make && ./exercises
//
// 1c. Pros and cons (write your analysis here after looking at the numbers):
//   one thread per element: ...
//   one thread per row    : ...
//   one thread per column : ...
//   Think about: how many threads each design launches, how neighbouring
//   threads of a warp access M, N and P (coalesced or strided?), and how much
//   work one thread does.
#include "../../common/check.cuh"
#include <cstdio>
#include <vector>

struct LaunchConfig {
  dim3 grid;
  dim3 block;
};

static size_t threads_launched(const LaunchConfig &c) {
  return size_t(c.grid.x) * c.grid.y * c.grid.z * c.block.x * c.block.y *
         c.block.z;
}

// ---------------------------------------------------------------------------
// Given: the chapter's kernel, one thread per output element. Baseline for 1c.
// ---------------------------------------------------------------------------
__global__ void matmul_element(const float *M, const float *N, float *P,
                               int m_rows, int k_inner, int n_cols) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < m_rows && col < n_cols) {
    float sum = 0.f;
    for (int k = 0; k < k_inner; ++k)
      sum += M[row * k_inner + k] * N[k * n_cols + col];
    P[row * n_cols + col] = sum;
  }
}

static LaunchConfig run_matmul_element(const float *M, const float *N, float *P,
                                       int m_rows, int k_inner, int n_cols) {
  LaunchConfig cfg{dim3((n_cols + 15) / 16, (m_rows + 15) / 16), dim3(16, 16)};
  matmul_element<<<cfg.grid, cfg.block>>>(M, N, P, m_rows, k_inner, n_cols);
  return cfg;
}

// ---------------------------------------------------------------------------
// 1a. One thread per output row: thread r computes P[r][0 .. n_cols-1].
// ---------------------------------------------------------------------------
__global__ void matmul_row(const float *__restrict__ M,
                           const float *__restrict__ N, float *__restrict__ P,
                           int m_rows, int k_inner, int n_cols) {
  // TODO
  // M[m_rows][k_inner] x N[k_inner][n_cols] = P[m_rows][n_cols]
  int r = blockDim.x * blockIdx.x + threadIdx.x;
  // the grid is rounded up to whole blocks, so surplus threads have r >= m_rows
  if (r < m_rows) {
    for (size_t j = 0; j < n_cols; j++) {
      int p_idx = r * n_cols + j;
      P[p_idx] = 0.f;
      for (size_t k = 0; k < k_inner; k++) {
        float n = N[k * n_cols + j];
        float m = M[r * k_inner + k];
        P[p_idx] += n * m;
      }
    }
  }
}

static size_t ceil_div(size_t N, size_t thread) {
  size_t top = N + thread - 1;
  size_t grid = top / thread;
  return grid;
}

static LaunchConfig run_matmul_row(const float *M, const float *N, float *P,
                                   int m_rows, int k_inner, int n_cols) {
  // the following is correct but not adequate for m_rows > 1024
  // LaunchConfig cfg{dim3(1), dim3(m_rows, 1, 1)}; //
  constexpr int threads = 32;
  dim3 block(threads, 1, 1);
  dim3 grid(ceil_div(m_rows, threads), 1, 1);
  LaunchConfig cfg{grid, block};
  matmul_row<<<cfg.grid, cfg.block>>>(M, N, P, m_rows, k_inner, n_cols);
  return cfg;
}

// ---------------------------------------------------------------------------
// 1b. One thread per output column: thread c computes P[0 .. m_rows-1][c].
// ---------------------------------------------------------------------------
__global__ void matmul_col(const float *M, const float *N, float *P, int m_rows,
                           int k_inner, int n_cols) {
  // TODO
  // M[m_rows][k_inner] x N[k_inner][n_cols] = P[m_rows][n_cols]
  int c = blockDim.x * blockIdx.x + threadIdx.x;
  // the grid is rounded up to whole blocks, so surplus threads have r >= m_rows
  if (c < n_cols) {
    for (size_t r = 0; r < m_rows; r++) {
      int p_idx = r * n_cols + c;
      P[p_idx] = 0.f;
      for (size_t k = 0; k < k_inner; k++) {
        float n = N[k * n_cols + c];
        float m = M[r * k_inner + k];
        P[p_idx] += n * m;
      }
    }
  }
}

static LaunchConfig run_matmul_col(const float *M, const float *N, float *P,
                                   int m_rows, int k_inner, int n_cols) {
  constexpr int threads = 32;
  dim3 block(threads, 1, 1);
  dim3 grid(ceil_div(n_cols, threads), 1, 1);
  LaunchConfig cfg{grid, block};
  matmul_col<<<cfg.grid, cfg.block>>>(M, N, P, m_rows, k_inner, n_cols);
  return cfg;
}

// ---------------------------------------------------------------------------
// 2. a = B c. One thread per element of a: a[i] = sum_j B[i][j] * c[j].
//    The host stub takes exactly the four parameters of the exercise (it also
//    returns the configuration it used, so the harness can report it).
// ---------------------------------------------------------------------------
__global__ void matvec_kernel(float *__restrict__ a,
                              const float *__restrict__ B,
                              const float *__restrict__ c, int n) {
  // TODO
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float s = 0.f;
    for (size_t j = 0; j < n; j++) {
      s += B[i * n + j] * c[j];
    }
    a[i] = s;
  }
}

// a, B, c are DEVICE pointers; n is the number of elements in each dimension.
LaunchConfig matvec(float *a, const float *B, const float *c, int n) {
  constexpr int threads = 32;
  dim3 block(threads, 1, 1);
  auto g = ceil_div(n, threads);
  dim3 grid(g, 1, 1);
  LaunchConfig cfg{grid, block}; // TODO: grid and block for n threads
  matvec_kernel<<<cfg.grid, cfg.block>>>(a, B, c, n);
  return cfg;
}

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------
using MatmulLaunch = LaunchConfig (*)(const float *, const float *, float *,
                                      int, int, int);

struct MatmulVersion {
  const char *name;
  MatmulLaunch run;
  const char *item_name;                   // what one thread is responsible for
  size_t (*items)(int m_rows, int n_cols); // how many such items exist
};

static size_t items_elements(int m_rows, int n_cols) {
  return size_t(m_rows) * n_cols;
}
static size_t items_rows(int m_rows, int) { return m_rows; }
static size_t items_cols(int, int n_cols) { return n_cols; }

static const MatmulVersion matmul_versions[] = {
    {"one thread per element (given)", run_matmul_element, "elements",
     items_elements},
    {"1a one thread per row", run_matmul_row, "rows", items_rows},
    {"1b one thread per column", run_matmul_col, "columns", items_cols},
};

struct Shape {
  int m_rows, k_inner, n_cols;
};

// Not square, not multiples of any block size, 1-sized dimensions, and rows or
// columns above 1024 (more than one block can hold).
static const Shape matmul_shapes[] = {
    {1, 1, 1},      {7, 33, 5},    {100, 1, 40},  {33, 100, 7},
    {257, 64, 300}, {2000, 16, 3}, {3, 16, 2000}, {513, 513, 513},
};

// Small integers: every product and partial sum is exact in float (|sum| stays
// far below 2^24 for these sizes), so results compare with ==.
static void fill(std::vector<float> &v, int modulus, int offset) {
  for (size_t i = 0; i < v.size(); ++i)
    v[i] = float(int(i % modulus) - offset);
}

static float *to_device(const std::vector<float> &h) {
  float *d = nullptr;
  CHECK(cudaMalloc(&d, h.size() * sizeof(float)));
  CHECK(cudaMemcpy(d, h.data(), h.size() * sizeof(float),
                   cudaMemcpyHostToDevice));
  return d;
}

// Output pre-filled with 0xFF bytes (NaN): a cell the kernel never writes can
// never equal the reference.
static float *nan_device(size_t count) {
  float *d = nullptr;
  CHECK(cudaMalloc(&d, count * sizeof(float)));
  CHECK(cudaMemset(d, 0xFF, count * sizeof(float)));
  return d;
}

static std::vector<float> to_host(const float *d, size_t count) {
  std::vector<float> h(count);
  CHECK(cudaMemcpy(h.data(), d, count * sizeof(float), cudaMemcpyDeviceToHost));
  return h;
}

static bool equal(const std::vector<float> &got,
                  const std::vector<float> &want) {
  for (size_t i = 0; i < want.size(); ++i)
    if (!(got[i] == want[i])) // also false for NaN
      return false;
  return true;
}

static std::vector<float> matmul_cpu(const std::vector<float> &M,
                                     const std::vector<float> &N, int m_rows,
                                     int k_inner, int n_cols) {
  std::vector<float> P(size_t(m_rows) * n_cols);
  for (int r = 0; r < m_rows; ++r)
    for (int c = 0; c < n_cols; ++c) {
      double s = 0;
      for (int k = 0; k < k_inner; ++k)
        s += double(M[size_t(r) * k_inner + k]) * N[size_t(k) * n_cols + c];
      P[size_t(r) * n_cols + c] = float(s);
    }
  return P;
}

static std::vector<float> matvec_cpu(const std::vector<float> &B,
                                     const std::vector<float> &c, int n) {
  std::vector<float> a(n);
  for (int i = 0; i < n; ++i) {
    double s = 0;
    for (int j = 0; j < n; ++j)
      s += double(B[size_t(i) * n + j]) * c[j];
    a[i] = float(s);
  }
  return a;
}

// A bad configuration (for example more than 1024 threads in a block) is not a
// crash here: it is reported as WRONG together with the CUDA error.
static bool launch_ok(const char *what) {
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    std::printf("      %s: launch failed: %s\n", what, cudaGetErrorString(e));
    return false;
  }
  return true;
}

static void print_config(const char *label, const LaunchConfig &cfg,
                         size_t items, const char *item_name, bool ok) {
  size_t launched = threads_launched(cfg);
  std::printf("    %-22s grid (%u,%u,%u) block (%u,%u,%u): %zu threads for %zu "
              "%s  %s\n",
              label, cfg.grid.x, cfg.grid.y, cfg.grid.z, cfg.block.x,
              cfg.block.y, cfg.block.z, launched, items, item_name,
              ok ? "ok" : "WRONG");
}

static bool check_matmul(const MatmulVersion &v, const Shape &s) {
  size_t count_m = size_t(s.m_rows) * s.k_inner;
  size_t count_n = size_t(s.k_inner) * s.n_cols;
  size_t count_p = size_t(s.m_rows) * s.n_cols;
  std::vector<float> hM(count_m), hN(count_n);
  fill(hM, 5, 2);
  fill(hN, 7, 3);
  auto want = matmul_cpu(hM, hN, s.m_rows, s.k_inner, s.n_cols);
  float *dM = to_device(hM), *dN = to_device(hN), *dP = nan_device(count_p);
  LaunchConfig cfg = v.run(dM, dN, dP, s.m_rows, s.k_inner, s.n_cols);
  bool ok = launch_ok(v.name);
  if (ok) {
    CHECK(cudaDeviceSynchronize());
    ok = equal(to_host(dP, count_p), want);
  }
  char label[64];
  std::snprintf(label, sizeof label, "%dx%dx%d", s.m_rows, s.k_inner, s.n_cols);
  print_config(label, cfg, v.items(s.m_rows, s.n_cols), v.item_name, ok);
  CHECK(cudaFree(dM));
  CHECK(cudaFree(dN));
  CHECK(cudaFree(dP));
  return ok;
}

static bool check_matvec(int n) {
  std::vector<float> hB(size_t(n) * n), hc(n);
  fill(hB, 5, 2);
  fill(hc, 7, 3);
  auto want = matvec_cpu(hB, hc, n);
  float *dB = to_device(hB), *dc = to_device(hc), *da = nan_device(n);
  LaunchConfig cfg = matvec(da, dB, dc, n);
  bool ok = launch_ok("matvec");
  if (ok) {
    CHECK(cudaDeviceSynchronize());
    ok = equal(to_host(da, n), want);
  }
  char label[64];
  std::snprintf(label, sizeof label, "n=%d", n);
  print_config(label, cfg, size_t(n), "elements of a", ok);
  CHECK(cudaFree(dB));
  CHECK(cudaFree(dc));
  CHECK(cudaFree(da));
  return ok;
}

// Average milliseconds of `launch` over `reps` runs, after one warm-up.
template <typename F> static float time_ms(F launch, int reps = 5) {
  launch();
  CHECK(cudaGetLastError());
  cudaEvent_t start, stop;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&stop));
  CHECK(cudaEventRecord(start));
  for (int r = 0; r < reps; ++r)
    launch();
  CHECK(cudaEventRecord(stop));
  CHECK(cudaEventSynchronize(stop));
  CHECK(cudaGetLastError());
  float ms = 0;
  CHECK(cudaEventElapsedTime(&ms, start, stop));
  CHECK(cudaEventDestroy(start));
  CHECK(cudaEventDestroy(stop));
  return ms / reps;
}

int main() {
  bool all_ok = true;
  bool matmul_ok[sizeof(matmul_versions) / sizeof(matmul_versions[0])];

  std::printf("matmul: P (m x n) = M (m x k) N (k x n)\n");
  int vi = 0;
  for (const MatmulVersion &v : matmul_versions) {
    std::printf("  %s\n", v.name);
    bool ok = true;
    for (const Shape &s : matmul_shapes)
      ok &= check_matmul(v, s);
    std::printf("  -> %s\n", ok ? "ok" : "WRONG");
    matmul_ok[vi++] = ok;
    all_ok &= ok;
  }

  std::printf("matvec: a = B c, B is n x n\n");
  {
    bool ok = true;
    for (int n : {1, 7, 33, 100, 1025, 2000})
      ok &= check_matvec(n);
    std::printf("  -> %s\n", ok ? "ok" : "WRONG");
    all_ok &= ok;
  }

  // Timing for 1c: a skewed shape and a square one. Only for versions that are
  // already correct; timing a wrong kernel says nothing.
  std::printf("matmul timing for 1c (ms, GFLOP/s):\n");
  const Shape timed[] = {{512, 512, 512}, {4096, 64, 8}};
  for (const Shape &s : timed) {
    size_t count_m = size_t(s.m_rows) * s.k_inner;
    size_t count_n = size_t(s.k_inner) * s.n_cols;
    size_t count_p = size_t(s.m_rows) * s.n_cols;
    std::vector<float> hM(count_m), hN(count_n);
    fill(hM, 5, 2);
    fill(hN, 7, 3);
    float *dM = to_device(hM), *dN = to_device(hN), *dP = nan_device(count_p);
    double gflop = 2.0 * s.m_rows * s.k_inner * s.n_cols / 1e9;
    std::printf("  %d x %d x %d\n", s.m_rows, s.k_inner, s.n_cols);
    vi = 0;
    for (const MatmulVersion &v : matmul_versions) {
      if (!matmul_ok[vi++]) {
        std::printf("    %-32s skipped (not correct yet)\n", v.name);
        continue;
      }
      float ms =
          time_ms([&] { v.run(dM, dN, dP, s.m_rows, s.k_inner, s.n_cols); });
      std::printf("    %-32s %9.3f ms  %7.1f GFLOP/s\n", v.name, ms,
                  gflop / (ms / 1e3));
    }
    CHECK(cudaFree(dM));
    CHECK(cudaFree(dN));
    CHECK(cudaFree(dP));
  }

  std::printf("%s\n", all_ok ? "ch03: all ok" : "ch03: NOT DONE YET");
  return all_ok ? 0 : 1;
}
