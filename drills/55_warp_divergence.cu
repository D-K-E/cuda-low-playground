// 55 SIMT divergence: lanes of one warp that take different branches run BOTH
// paths, one after the other
// ---------------------------------------------------------------------------
// WHY: A warp issues one instruction for its 32 lanes. If the lanes disagree on
// a branch, the warp runs path A with the B-lanes masked off, then path B with
// the A-lanes masked off:
//     warp with 16 lanes of type 0 and 16 of type 1, each path 200 FMAs:
//         divergent: 200 (A, half the lanes idle) + 200 (B, the other half
//         idle) = 400 issue slots uniform:   a warp whose lanes all have the
//         same type: 200 issue slots
// So what matters is whether the condition is the same across a WARP, not
// across the whole grid. Fixes, cheapest first:
//   - short branches: the compiler predicates them (both sides run, no jump);
//   nothing to do;
//   - long branches on data: REORDER the work so a warp sees one kind (sort /
//   partition by type,
//     here: an index list `order` with all type-0 items first), or bin requests
//     by kind;
//   - in tree models (drill 19) lanes go left/right per sample; oblivious trees
//   (drill 20)
//     remove the branch altogether.
// Reordering adds an indirection (order[i] -> a gather) but here the paths are
// compute-heavy, so issue slots dominate. Nsight Compute shows it as "branch
// efficiency" / "avg. threads executed per warp instruction" (drill 59).
//
// TASK: work_grouped(x, type, order, y, n): i = global tid; return if i >= n; j
// = order[i];
//       y[j] = type[j] ? path_b(x[j]) : path_a(x[j]).   (same results as
//       work_divergent, which uses j = i; `order` lists the type-0 items first,
//       then the type-1 items)
// SAY IT: "A warp executes one instruction stream, so a data-dependent branch
// inside a warp costs both paths. I make the condition warp-uniform by
// reordering the work, for example partitioning items by type, or I make it
// branch-free. It's per-warp, not per-grid, that matters."
#include "check.cuh"

__device__ float path_a(float x) {
#pragma unroll 4
  for (int i = 0; i < 200; ++i)
    x = x * 0.999f + 0.001f;
  return x;
}

__device__ float path_b(float x) {
#pragma unroll 4
  for (int i = 0; i < 200; ++i)
    x = x * 1.0001f - 0.002f;
  return x;
}

// Given: thread i handles item i; types are random, so every warp holds both
// kinds.
__global__ void work_divergent(const float *x, const int *type, float *y,
                               int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  y[i] = type[i] ? path_b(x[i]) : path_a(x[i]);
}

__global__ void work_grouped(const float *x, const int *type, const int *order,
                             float *y, int n) {
  // TODO: implement (see TASK in the header)
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  float x_i = x[i];
  float temp = path_b(x_i);
  if (type[i]) {
    temp = path_a(x_i);
  }
  y[i] = temp;
}

__global__ void work_grouped_solution(const float *x, const int *type, const int *order,
                             float *y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  int j = order[i];
  float x_j = x[j];
  float temp = path_b(x_j);
  if (type[j]) {
    temp = path_a(x_j);
  }
  y[j] = temp;
}

int main() {
  const int n = 1 << 22;
  auto x = random_vec(n, 550);
  std::vector<int> type(n), order;
  std::mt19937 g(551);
  for (auto &t : type)
    t = int(g() & 1);
  order.reserve(n);
  for (int k = 0; k < 2; ++k) // stable partition: type 0 first, then type 1
    for (int i = 0; i < n; ++i)
      if (type[i] == k)
        order.push_back(i);
  Dev<float> dx(x), dy_div(n), dy_grp(n);
  Dev<int> dt(type), dord(order);
  dy_grp.zero();
  int blocks = ceil_div(n, 256);
  float t_div = time_ms(
      [&] { work_divergent<<<blocks, 256>>>(dx.p, dt.p, dy_div.p, n); }, 10);
  float t_grp = time_ms(
      [&] { work_grouped<<<blocks, 256>>>(dx.p, dt.p, dord.p, dy_grp.p, n); },
      10);
  CUDA_OK(cudaGetLastError());
  auto a = dy_div.down(), b = dy_grp.down();
  CHECK(max_err(b, a) < 1e-6, "grouped computes exactly what divergent "
                              "computes (same item, same path)");
  std::printf("  %d items, 50%% of each type, 200 FMAs per path\n", n);
  std::printf("  divergent (both kinds in every warp) %7.3f ms\n", t_div);
  std::printf("  grouped (one kind per warp)          %7.3f ms  (%.2fx)\n",
              t_grp, t_div / t_grp);
  return report("55_warp_divergence");
}
