// 01 Coalescing: neighbouring threads must touch neighbouring addresses
// ---------------------------------------------------------------------------
// WHY: A warp's 32 loads are served together. DRAM is read in 32-byte SECTORS, so what counts
// is how many sectors the 32 addresses fall into:
//     threadIdx.x walks COLUMNS (row-major matrix): addresses 4 bytes apart
//         lane 0..31 -> bytes 0..127 -> 4 sectors, 128 B fetched, 128 B used  (100%)
//     threadIdx.x walks ROWS, C = 4096: addresses 16 KB apart
//         lane 0..31 -> 32 different sectors -> 1024 B fetched, 128 B used   (12.5%)
// Same arithmetic, same bytes asked for, roughly 3-8x slower. Rule: x is the fastest index,
// and it should be the contiguous one in memory. Almost every "make this kernel faster"
// question starts here: count the bytes, compare with peak bandwidth.
//
// TASK: scale_good(in, out, R, C, s): out = s * in for an R x C row-major matrix, launched
//       with block (32, 8) and grid (ceil(C/32), ceil(R/8)) (see launch_good):
//       c from the x dimension, r from the y dimension, bounds check BOTH, then
//       out[r*C + c] = s * in[r*C + c].
// SAY IT: "Global memory is served in 32-byte sectors per warp, so I map threadIdx.x to the
// contiguous index. Then a warp reads 128 contiguous bytes instead of 32 scattered sectors.
// I check it by computing achieved GB/s against peak."
#include "check.cuh"

// Given: the slow mapping. x walks rows, so a warp's addresses are C floats apart.
__global__ void scale_bad(const float* in, float* out, int R, int C, float s) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    int c = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < R && c < C) out[r * C + c] = s * in[r * C + c];
}

__global__ void scale_good(const float* in, float* out, int R, int C, float s) {
    // SOLUTION BEGIN
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < R && c < C) out[r * C + c] = s * in[r * C + c];
    // SOLUTION END stub:
}

void launch_bad(const float* in, float* out, int R, int C, float s) {
    dim3 block(32, 8), grid(ceil_div(R, 32), ceil_div(C, 8));
    scale_bad<<<grid, block>>>(in, out, R, C, s);
}
void launch_good(const float* in, float* out, int R, int C, float s) {
    dim3 block(32, 8), grid(ceil_div(C, 32), ceil_div(R, 8));
    scale_good<<<grid, block>>>(in, out, R, C, s);
}

std::vector<float> run_good(const std::vector<float>& h, int R, int C, float s) {
    Dev<float> in(h), out(h.size());
    out.zero();
    launch_good(in.p, out.p, R, C, s);
    CUDA_OK(cudaGetLastError());
    return out.down();
}

int main() {
    {   // not square, so swapped r/c or a missing bound shows up
        int R = 1000, C = 3001;
        auto h = random_vec(size_t(R) * C, 1);
        auto got = run_good(h, R, C, 2.f);
        std::vector<float> ref(h.size());
        for (size_t i = 0; i < h.size(); ++i) ref[i] = 2.f * h[i];
        CHECK(max_err(got, ref) < 1e-6, "1000 x 3001: out = 2 * in everywhere");
    }
    {   // timing: 4096 x 4096 floats, 64 MB read + 64 MB written
        int R = 4096, C = 4096;
        auto h = random_vec(size_t(R) * C, 2);
        Dev<float> in(h), out(h.size());
        double bytes = 2.0 * R * C * sizeof(float), peak = peak_dram_gbs();
        float tb = time_ms([&] { launch_bad(in.p, out.p, R, C, 3.f); });
        float tg = time_ms([&] { launch_good(in.p, out.p, R, C, 3.f); });
        CUDA_OK(cudaGetLastError());
        auto got = out.down();
        CHECK(std::fabs(got[12345] - 3.f * h[12345]) < 1e-6, "4096^2: result after timing");
        std::printf("  peak DRAM %.0f GB/s\n", peak);
        std::printf("  x walks rows    %7.3f ms  %6.1f GB/s (%4.1f%% of peak)\n", tb, bytes / tb / 1e6,
                    100 * bytes / tb / 1e6 / peak);
        std::printf("  x walks columns %7.3f ms  %6.1f GB/s (%4.1f%% of peak)\n", tg, bytes / tg / 1e6,
                    100 * bytes / tg / 1e6 / peak);
    }
    return report("01_coalescing");
}
