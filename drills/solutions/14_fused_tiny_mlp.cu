// 14 A whole tiny MLP in one kernel: weights in constant memory, activations in registers
// ---------------------------------------------------------------------------
// WHY: Many trading-style models are COMPACT: a few small layers (here 16 -> 32 -> 8), all
// weights ~3 KB. Layer by layer that is several kernel launches, each writing its activations
// to global memory for the next kernel to read back. The math is tiny, so the time is launches
// and round trips. Fuse the whole network into ONE kernel, one thread per sample:
//     x (16 regs) -> h = relu(x W1 + b1) (32 regs) -> y = h W2 + b2 -> store 8 floats
// The weights go in __constant__ memory: every thread of a warp reads the SAME W1[i][j] at
// the same time, and the constant cache BROADCASTS one address to the whole warp in one
// transaction. (If threads read different constant addresses, they serialise: then use
// shared memory instead.) Sizes are compile-time constants so the loops unroll and the arrays
// stay in registers. Bigger layers: one warp or block per sample, weights in shared memory.
//
// TASK: mlp_fused(x, y, B): s = global thread id; if s >= B return;
//   in[16] = x[s*16 .. s*16+15];
//   for j < 32: a = b1[j]; for i < 16: a += in[i] * W1[i*32 + j]; h[j] = fmaxf(a, 0)
//   for j < 8:  a = b2[j]; for i < 32: a += h[i] * W2[i*8 + j];  y[s*8 + j] = a
//   (W1, b1, W2, b2 are the __constant__ arrays below; put #pragma unroll on the loops.)
// SAY IT: "For a compact model the cost is launches and activation round trips, not FLOPs, so I
// fuse the whole network into one kernel: activations stay in registers, and the weights sit in
// constant memory, which broadcasts when the whole warp reads the same weight."
#include "check.cuh"

constexpr int IN = 16, HID = 32, OUT = 8;
__constant__ float W1[IN * HID], b1[HID], W2[HID * OUT], b2[OUT];

__global__ void mlp_fused(const float* x, float* y, int B) {
    // SOLUTION BEGIN
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= B) return;
    float in[IN], h[HID];
#pragma unroll
    for (int i = 0; i < IN; ++i) in[i] = x[s * IN + i];
#pragma unroll
    for (int j = 0; j < HID; ++j) {
        float a = b1[j];
#pragma unroll
        for (int i = 0; i < IN; ++i) a += in[i] * W1[i * HID + j];
        h[j] = fmaxf(a, 0.f);
    }
#pragma unroll
    for (int j = 0; j < OUT; ++j) {
        float a = b2[j];
#pragma unroll
        for (int i = 0; i < HID; ++i) a += h[i] * W2[i * OUT + j];
        y[s * OUT + j] = a;
    }
    // SOLUTION END stub:
}

// Given: the layer-by-layer version (3 launches, h goes through global memory).
__global__ void linear(const float* x, const float* W, const float* b, float* y, int B, int n_in, int n_out) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= B * n_out) return;
    int s = t / n_out, j = t % n_out;
    float a = b[j];
    for (int i = 0; i < n_in; ++i) a += x[s * n_in + i] * W[i * n_out + j];
    y[t] = a;
}
__global__ void relu(float* v, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) v[i] = fmaxf(v[i], 0.f);
}

int main() {
    auto hW1 = random_vec(IN * HID, 50), hb1 = random_vec(HID, 51), hW2 = random_vec(HID * OUT, 52),
         hb2 = random_vec(OUT, 53);
    CUDA_OK(cudaMemcpyToSymbol(W1, hW1.data(), sizeof(W1)));
    CUDA_OK(cudaMemcpyToSymbol(b1, hb1.data(), sizeof(b1)));
    CUDA_OK(cudaMemcpyToSymbol(W2, hW2.data(), sizeof(W2)));
    CUDA_OK(cudaMemcpyToSymbol(b2, hb2.data(), sizeof(b2)));
    Dev<float> gW1(hW1), gb1(hb1), gW2(hW2), gb2(hb2);  // global copies for the unfused path

    for (int B : {1, 64, 5000}) {
        auto x = random_vec(size_t(B) * IN, 54 + B);
        Dev<float> dx(x), dy(size_t(B) * OUT), dh(size_t(B) * HID), dr(size_t(B) * OUT);
        dy.zero();
        auto unfused = [&] {
            linear<<<ceil_div(B * HID, 128), 128>>>(dx.p, gW1.p, gb1.p, dh.p, B, IN, HID);
            relu<<<ceil_div(B * HID, 128), 128>>>(dh.p, B * HID);
            linear<<<ceil_div(B * OUT, 128), 128>>>(dh.p, gW2.p, gb2.p, dr.p, B, HID, OUT);
        };
        auto fused = [&] { mlp_fused<<<ceil_div(B, 128), 128>>>(dx.p, dy.p, B); };
        unfused();
        fused();
        CUDA_OK(cudaGetLastError());
        char msg[64];
        std::snprintf(msg, sizeof msg, "batch %d: fused == layer by layer", B);
        CHECK(max_err(dy.down(), dr.down()) < 1e-5, msg);
        float tu = time_ms(unfused, 100), tf = time_ms(fused, 100);
        std::printf("  batch %5d: layer by layer %6.1f us, fused %6.1f us\n", B, 1e3 * tu, 1e3 * tf);
    }
    return report("14_fused_tiny_mlp");
}
