// 09 Dynamic load balancing inside a kernel: persistent warps pull work from an
// atomic counter
// ---------------------------------------------------------------------------
// WHY: Irregular work (ragged rows of a sparse matrix, trees of different
// depth, variable- length sequences) breaks any fixed mapping of work to
// threads. Example: 8192 rows, the first 256 hold 16384 elements each, the rest
// hold 64. A persistent grid of W = 1280 warps with a CONTIGUOUS split gives
// warp w rows [w*R/W, (w+1)*R/W), about 6.4 rows each:
//     warps 0..39 get the heavy rows: ~105,000 elements each
//     warps 40..1279 get light rows:  ~400 elements each      -> 97% of the
//     warps wait
// With a work queue each warp does
//     row = atomicAdd(&next_row, 1)   (lane 0, then broadcast with __shfl_sync)
// until row >= R. A warp that finishes early just takes the next row, so the
// finish time is ~ total / W plus one row. Refinements: take k rows per atomic
// to cut contention; split very long rows across warps (merge-path SpMV); reset
// the counter before every launch.
//
// TASK: row_sums_dynamic(vals, row_ptr, R, out, counter): lane = tid % 32;
//   loop: int row = 0; if lane == 0: row = atomicAdd(counter, 1);
//         row = __shfl_sync(0xffffffff, row, 0); if row >= R: break (the whole
//         warp leaves); s = sum of vals[row_ptr[row] + lane], +32, ... <
//         row_ptr[row+1];  s = warp_sum(s); if lane == 0: out[row] = s.
// SAY IT: "When work per item is uneven I launch a persistent grid and let each
// warp take the next item from a global atomic counter, so a warp that finishes
// early keeps working. I batch the atomics if contention shows, and split
// oversized items."
#include "check.cuh"
#include <cooperative_groups.h>

__device__ float warp_sum(float v) {
  for (int o = 16; o > 0; o /= 2)
    v += __shfl_down_sync(0xffffffffu, v, o);
  return v;
}

__device__ float row_sum_warp(const float *vals, int begin, int end) {
  float s = 0.f;
  for (int i = begin + threadIdx.x % 32; i < end; i += 32)
    s += vals[i];
  return warp_sum(s);
}

// Given: static contiguous split of the rows over all warps.
__global__ void row_sums_static(const float *vals, const int *row_ptr, int R,
                                float *out) {
  int lane = threadIdx.x % 32;
  int W = gridDim.x * blockDim.x / 32;
  int w = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  int r0 = int((long long)w * R / W), r1 = int((long long)(w + 1) * R / W);
  for (int row = r0; row < r1; ++row) {
    float s = row_sum_warp(vals, row_ptr[row], row_ptr[row + 1]);
    if (lane == 0)
      out[row] = s;
  }
}

__global__ void row_sums_dynamic(const float *vals, const int *row_ptr, int R,
                                 float *out, int *counter) {
  // TODO: implement (see TASK in the header)
  const int warp_size = 32;
  int lane = threadIdx.x % warp_size;
  int total_nb_warps = gridDim.x * blockDim.x / warp_size;
  int current_warp_idx = (blockDim.x * blockIdx.x + threadIdx.x) % warp_size;
  auto nb_rows_per_warp = R / total_nb_warps;
  int starting_row = nb_rows_per_warp * current_warp_idx;
  int ending_row = nb_rows_per_warp * (current_warp_idx + 1);
  auto block = cg::this_thread_block();
  auto g = cg::tiled_partition<warp_size>(block);

  for (int row = starting_row; row < ending_row; row++) {
    if (lane == 0) {
      row = atomicAdd(counter, 1);
    }
    row = g.shfl(row, 0);
    if (row >= R) {
      break;
    }
    float s = row_sum_warp(vals, row_ptr[row].row_ptr[row + 1]);
    if (lane == 0) {
      out[row] = s;
    }
  }
}

int main() {
  const int R = 8192;
  std::vector<int> row_ptr(R + 1, 0);
  for (int r = 0; r < R; ++r)
    row_ptr[r + 1] = row_ptr[r] + (r < 256 ? 16384 : 64);
  int nnz = row_ptr[R];
  std::vector<float> vals(nnz);
  for (int i = 0; i < nnz; ++i)
    vals[i] = float((i * 7) % 4); // small ints: exact sums
  std::vector<float> ref(R, 0.f);
  for (int r = 0; r < R; ++r)
    for (int i = row_ptr[r]; i < row_ptr[r + 1]; ++i)
      ref[r] += vals[i];

  Dev<float> d_vals(vals), out(R);
  Dev<int> d_ptr(row_ptr), counter(1);
  int sms = 0;
  CUDA_OK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  int blocks = sms * 4,
      threads = 256; // persistent grid: about what fits at once

  out.zero();
  counter.zero();
  row_sums_dynamic<<<blocks, threads>>>(d_vals.p, d_ptr.p, R, out.p, counter.p);
  CUDA_OK(cudaGetLastError());
  CHECK(out.down() == ref, "dynamic: every row sum exact");

  float ts = time_ms([&] {
    row_sums_static<<<blocks, threads>>>(d_vals.p, d_ptr.p, R, out.p);
  });
  float td = time_ms([&] {
    CUDA_OK(cudaMemsetAsync(counter.p, 0, sizeof(int)));
    row_sums_dynamic<<<blocks, threads>>>(d_vals.p, d_ptr.p, R, out.p,
                                          counter.p);
  });
  CUDA_OK(cudaGetLastError());
  CHECK(out.down() == ref,
        "dynamic: still exact after the timed runs (counter reset each time)");
  CHECK(td < 0.7f * ts, "dynamic beats the static split on front-loaded rows");
  std::printf("  %d warps, %d rows, %.1f M elements\n", blocks * threads / 32,
              R, nnz / 1e6);
  std::printf(
      "  static contiguous split %.3f ms, atomic work queue %.3f ms (%.1fx)\n",
      ts, td, ts / td);
  return report("09_atomic_work_queue");
}
