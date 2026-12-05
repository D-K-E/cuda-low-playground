// 08 Dynamic load balancing across CUDA streams: give the next job to whichever
// stream is free
// ---------------------------------------------------------------------------
// WHY: When the work is many SEPARATE launches of uneven size (requests of
// different sizes, several small models, per-instrument batches), a fixed
// assignment job j -> stream j % S piles the heavy jobs onto a few streams
// while the others sit idle. Example, 8 streams, 64 jobs, every 8th job costs
// 10 units and the rest cost 1:
//     static  j % 8: stream 0 gets all 8 heavy jobs = 80 units, streams 1..7
//     get 8 units each
//                    -> finishes at 80 units
//     dynamic:       total 8*10 + 56*1 = 136 units over 8 streams -> ~17 units
//     + a tail
// Dynamic = greedy list scheduling on the HOST: keep one event per stream; a
// stream whose last event has completed (cudaEventQuery == cudaSuccess) is free
// and gets the next job. Inside ONE big launch the hardware block scheduler
// already balances blocks over SMs; this is for balancing across launches. If
// the costs are known, sort the jobs longest first (LPT) before handing them
// out; the in-kernel version of the same idea is drill 09.
//
// TASK: run_dynamic(out, cost, streams, S, unit):
//   events done[S] (cudaEventCreateWithFlags(.., cudaEventDisableTiming)),
//   busy[S] = false; next = 0; while next < J: for each stream s (and while
//   next < J):
//       if !busy[s] or cudaEventQuery(done[s]) == cudaSuccess:
//           launch_job(out, next, cost[next] * unit, streams[s]);
//           cudaEventRecord(done[s], streams[s]); busy[s] = true; ++next;
//   then cudaStreamSynchronize every stream and destroy the events.
//   (cudaEventQuery returns cudaErrorNotReady while the stream is busy: that is
//   not a failure.)
// SAY IT: "Static round-robin assigns by index, so uneven jobs leave streams
// idle. I hand out jobs as streams become free, by polling an event per stream,
// which is greedy list scheduling; with known costs I sort longest first.
// Within one kernel I do the same with an atomic work counter."
#include <chrono>

#include "check.cuh"

// Given: one small block that busy-waits for `cycles` clock ticks, then marks
// the job done.
__global__ void job_kernel(int *out, int job, long long cycles) {
  if (threadIdx.x == 0) {
    long long t0 = clock64();
    while (clock64() - t0 < cycles) {
    }
    out[job] = job + 1;
  }
}
void launch_job(int *out, int job, long long cycles, cudaStream_t s) {
  job_kernel<<<1, 32, 0, s>>>(out, job, cycles);
}

// Given: the static baseline.
void run_static(int *out, const std::vector<int> &cost, cudaStream_t *streams,
                int S, long long unit) {
  for (int j = 0; j < int(cost.size()); ++j)
    launch_job(out, j, cost[j] * unit, streams[j % S]);
  for (int s = 0; s < S; ++s)
    CUDA_OK(cudaStreamSynchronize(streams[s]));
}

void run_dynamic(int *out, const std::vector<int> &cost, cudaStream_t *streams,
                 int S, long long unit) {
  // TODO: implement (see TASK in the header)
  std::map<int, cudaEvent_t> done;
  std::map<int, bool> busy;
  for (size_t i = 0; i < S; i++) {
    busy[i] = false;
    cudaEvent_t e;
    CUDA_OK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    done[i] = e;
  }
  int next = 0;
  int J = cost.size();
  while (next < J) {
    for (size_t s = 0; s < S && next < J; s++) {
      bool can_launch = !busy[s];
      bool is_done = cudaEventQuery(done[s]) == cudaSuccess;
      bool should_launch = can_launch || is_done;
      if (should_launch) {
        launch_job(out, next, cost[next] * unit, stream[s]);
        cudaEventRecord(done[s], stream[s]);
        busy[s] = true;
        next++;
      }
    }
  }
  for (size_t i = 0; i < S; i++) {
    cudaStreamSynchronize(stream[s]);
    cudaEventDestroy(done[s]);
  }
}

template <class F> double wall_ms(F &&f) {
  auto t0 = std::chrono::steady_clock::now();
  f();
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - t0)
      .count();
}

int main() {
  const int S = 8, J = 64;
  int clock_khz = 0;
  CUDA_OK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0));
  long long unit = 20LL * clock_khz; // ~20 us of spinning
  std::vector<int> cost(J);
  for (int j = 0; j < J; ++j)
    cost[j] = (j % S == 0) ? 10 : 1;

  cudaStream_t st[S];
  for (auto &s : st)
    CUDA_OK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  Dev<int> out(J);

  out.zero();
  run_static(out.p, cost, st, S, unit); // warm-up
  out.zero();
  double t_static = wall_ms([&] { run_static(out.p, cost, st, S, unit); });

  out.zero();
  double t_dyn = wall_ms([&] { run_dynamic(out.p, cost, st, S, unit); });
  (void)cudaGetLastError(); // clear a cudaErrorNotReady left by cudaEventQuery,
                            // if any
  auto h = out.down();
  bool all = true;
  for (int j = 0; j < J; ++j)
    all &= h[j] == j + 1;
  CHECK(all,
        "dynamic: every job ran exactly where it should (out[j] == j + 1)");
  CHECK(t_dyn < 0.7 * t_static,
        "dynamic finishes well before static (80 units vs ~17-27)");
  std::printf(
      "  one unit ~20 us. static j %% %d: %.2f ms (ideal 80 units = 1.6 ms)\n",
      S, t_static);
  std::printf("  dynamic (free stream gets the next job): %.2f ms (ideal 17 "
              "units = 0.34 ms)\n",
              t_dyn);
  for (auto &s : st)
    CUDA_OK(cudaStreamDestroy(s));
  return report("08_stream_load_balance");
}
