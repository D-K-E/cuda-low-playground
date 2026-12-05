// 06 Launch overhead and CUDA graphs: pay the CPU cost once, replay many times
// ---------------------------------------------------------------------------
// WHY: A small model at batch 1 is dozens of tiny kernels that each run for a
// few microseconds. Each <<<>>> launch costs the CPU ~2-5 us (driver work) and
// the GPU a gap between kernels, so the step time is LAUNCH-bound, not
// compute-bound:
//     50 kernels x ~4 us launch  ~ 200 us,   while the math itself takes ~50
//     us.
// A CUDA graph records the whole sequence once (stream capture), is
// instantiated once, and then cudaGraphLaunch submits all 50 kernels in ONE
// call. TensorRT and torch.compile
// ("reduce-overhead" mode) do exactly this for low-latency inference.
// Rules for capture: no cudaMalloc / sync / host reads inside it; the graph
// replays the SAME pointers and parameters (update them with
// cudaGraphExecKernelNodeSetParams or by writing into the same buffers before
// the replay).
//
// TASK: make_graph(d, n, k, s) -> cudaGraphExec_t:
//   cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
//   launch add_one<<<blocks, 256, 0, s>>>(d, n) k times (blocks = ceil(n /
//   256)); cudaGraph_t g; cudaStreamEndCapture(s, &g); cudaGraphExec_t e;
//   cudaGraphInstantiateWithFlags(&e, g, 0); cudaGraphDestroy(g); return e.
//   (Wrap the calls in CUDA_OK.) The test replays it with cudaGraphLaunch(e,
//   s).
// SAY IT: "At batch 1 a small network is launch-bound: tens of
// microsecond-scale kernels, each paying a few microseconds of launch cost. I
// capture the sequence into a CUDA graph and replay it with one launch; the
// next step is fusing the kernels so there is less to launch at all."
#include "check.cuh"
#include <memory>

__global__ void add_one(float *d, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    d[i] += 1.f;
}
__global__ void empty_kernel() {}

struct GraphPtrDeleter {
  void operator()(cudaGraph_t g) { cudaGraphDestroy(g); }
};

using gptr = std::unique_ptr<cudaGraph_t, GraphPtrDeleter>;

gptr make_gptr(cudaGraph_t g) {
  auto ptr = gptr(g);
  return ptr;
}

cudaGraphExec_t make_graph(float *d, int n, int k, cudaStream_t s) {
  // TODO: implement (see TASK in the header)

  // initialize
  cudaGraph_t g;
  cudaStreamEndCapture(s, &g);

  // bind to unique ptr, so that RAII kicks in for deallocation
  auto g_ptr = make_gptr(g);
  cudaGraphExec_t e;
  unsigned int flags = NULL;
  cudaGraphInstantiateWithFlags(&e, g.get(), flags);
  return e;
}

int main() {
  const int n = 4096, k = 50, reps = 20;
  cudaStream_t s;
  CUDA_OK(cudaStreamCreate(&s));
  Dev<float> d(n);
  d.zero();
  cudaGraphExec_t e = make_graph(d.p, n, k, s);
  CHECK(e != nullptr, "make_graph returned a graph");
  if (e) {
    CHECK(d.down()[0] == 0.f, "capture does not run the kernels");
    for (int r = 0; r < reps; ++r)
      CUDA_OK(cudaGraphLaunch(e, s));
    CUDA_OK(cudaStreamSynchronize(s));
    auto h = d.down();
    CHECK(h[0] == float(k * reps) && h[n - 1] == float(k * reps),
          "20 replays x 50 kernels: +1000 each");

    float t_stream = time_ms(
        [&] {
          for (int i = 0; i < k; ++i)
            add_one<<<ceil_div(n, 256), 256, 0, s>>>(d.p, n);
        },
        reps, s);
    float t_graph = time_ms([&] { CUDA_OK(cudaGraphLaunch(e, s)); }, reps, s);
    std::printf(
        "  50 tiny kernels: stream launches %.1f us, graph %.1f us  (%.1fx)\n",
        1e3 * t_stream, 1e3 * t_graph, t_stream / t_graph);
    CUDA_OK(cudaGraphExecDestroy(e));
  }
  // Launch cost of an EMPTY kernel: back-to-back (throughput) vs launch + sync
  // (round trip).
  float t_async = time_ms([&] { empty_kernel<<<1, 1, 0, s>>>(); }, 1000, s);
  float t_sync = time_ms(
      [&] {
        empty_kernel<<<1, 1, 0, s>>>();
        CUDA_OK(cudaStreamSynchronize(s));
      },
      200, s);
  std::printf(
      "  empty kernel: %.2f us per launch queued, %.2f us launch + sync\n",
      1e3 * t_async, 1e3 * t_sync);
  CUDA_OK(cudaStreamDestroy(s));
  return report("06_cuda_graph");
}
