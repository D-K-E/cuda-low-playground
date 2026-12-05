// 07 I/O: pinned memory and overlapping copies with compute across streams
// ---------------------------------------------------------------------------
// WHY: For low-latency inference the PCIe transfer is often the biggest piece
// of the step. Two fixes:
//   1. PINNED (page-locked) host memory, cudaMallocHost: the DMA engine reads
//   it directly.
//      From pageable memory the driver first copies into a pinned staging
//      buffer, and cudaMemcpyAsync from pageable memory is not really
//      asynchronous.
//   2. PIPELINING: split the batch into chunks and give each chunk to a stream:
//          stream 0: H2D c0 | kernel c0 | D2H c0
//          stream 1:          H2D c1    | kernel c1 | D2H c1
//          stream 2:                      H2D c2    | ...
//      The copy engines (one per direction on most GPUs) and the SMs work at
//      the same time. Total ~ max(copy, compute) + one chunk, instead of
//      copy_in + compute + copy_out.
// Also worth naming: mapped zero-copy memory (the kernel reads host memory over
// PCIe; fine for data used once), and GPUDirect / RDMA to skip the host
// altogether.
//
// TASK: pipelined(h_in, h_out, d_in, d_out, n, streams, S): split [0, n) into S
// equal chunks
//   (n % S == 0). For chunk c on stream streams[c]:
//     cudaMemcpyAsync(d_in + off, h_in + off, bytes, H2D, st);
//     work<<<ceil(len / 256), 256, 0, st>>>(d_in + off, d_out + off, len);
//     cudaMemcpyAsync(h_out + off, d_out + off, bytes, D2H, st);
//   then synchronize every stream. h_in / h_out are pinned.
// SAY IT: "I pin the host buffers so copies are real DMA, then chunk the batch
// over a few streams so H2D, compute and D2H of different chunks overlap.
// Nsight Systems shows the overlap on the timeline; the win is bounded by the
// slowest of the three stages."
#include "check.cuh"

// Given: a kernel heavy enough to be comparable with the copies.
__global__ void work(const float *in, float *out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float v = in[i];
    for (int k = 0; k < 64; ++k)
      v = v * 0.999f + 0.001f;
    out[i] = v;
  }
}

// Given: the baseline, everything in one stream, one after another.
void serial(const float *h_in, float *h_out, float *d_in, float *d_out, int n) {
  CUDA_OK(cudaMemcpy(d_in, h_in, n * sizeof(float), cudaMemcpyHostToDevice));
  work<<<ceil_div(n, 256), 256>>>(d_in, d_out, n);
  CUDA_OK(cudaMemcpy(h_out, d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
}

void pipelined(const float *h_in, float *h_out, float *d_in, float *d_out,
               int n, cudaStream_t *streams, int S) {
  // TODO: implement (see TASK in the header)
  int nb_chunks = n / S;
  std::vector<size_t> offsets(nb_chunks);
  for (size_t i = 0; i < n; i += S) {
    offsets.push_back(i);
  }
  for (size_t c = 0; c < offsets.size(); c++) {
    size_t off = offsets[c];
    size_t bytes = S * sizeof(float);

    // to host
    cudaMemcpyAsync(d_in + off, h_in + off, bytes, cudaMemcpyHostToDevice,
                    streams[c]);
    work<<<ceil_div(n, 256), 256, 0, streams[c]>>>(d_in + off, d_out + off, n);

    // and back 
    cudaMemcpyAsync(h_out + off, d_out + off, bytes, cudaMemcpyDeviceToHost,
                    streams[c]);

    // gain comes from having h_in and h_out pinned and async copying
  }
  for (size_t i = 0; i < nb_chunks; i++) {
    cudaStreamSynchronize(streams[i]);
  }
}

int main() {
  const int n = 1 << 24, S = 8; // 64 MB each way
  std::vector<float> pageable_in = random_vec(n, 7), pageable_out(n);
  float *h_in, *h_out;
  CUDA_OK(cudaMallocHost(&h_in, n * sizeof(float)));
  CUDA_OK(cudaMallocHost(&h_out, n * sizeof(float)));
  std::copy(pageable_in.begin(), pageable_in.end(), h_in);
  Dev<float> d_in(n), d_out(n);
  cudaStream_t st[S];
  for (auto &s : st)
    CUDA_OK(cudaStreamCreate(&s));

  serial(pageable_in.data(), pageable_out.data(), d_in.p, d_out.p, n);
  std::fill(h_out, h_out + n, -1.f);
  pipelined(h_in, h_out, d_in.p, d_out.p, n, st, S);
  CUDA_OK(cudaGetLastError());
  bool same = true;
  for (int i = 0; i < n; i += 997)
    same &= h_out[i] == pageable_out[i];
  CHECK(same && h_out[n - 1] == pageable_out[n - 1],
        "pipelined result == serial result");

  float t_pageable = time_ms(
      [&] {
        serial(pageable_in.data(), pageable_out.data(), d_in.p, d_out.p, n);
      },
      5);
  float t_pinned = time_ms([&] { serial(h_in, h_out, d_in.p, d_out.p, n); }, 5);
  float t_pipe =
      time_ms([&] { pipelined(h_in, h_out, d_in.p, d_out.p, n, st, S); }, 5);
  double gb = 2.0 * n * sizeof(float) / 1e9;
  std::printf("  serial, pageable  %7.2f ms  (%.1f GB/s over PCIe)\n",
              t_pageable, gb / t_pageable * 1e3);
  std::printf("  serial, pinned    %7.2f ms  (%.1f GB/s)\n", t_pinned,
              gb / t_pinned * 1e3);
  std::printf("  pinned, %d streams %7.2f ms\n", S, t_pipe);
  for (auto &s : st)
    CUDA_OK(cudaStreamDestroy(s));
  CUDA_OK(cudaFreeHost(h_in));
  CUDA_OK(cudaFreeHost(h_out));
  return report("07_pinned_overlap");
}
