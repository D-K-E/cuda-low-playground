// 65 Fix it: matrix transpose (this works, but it's slow)
// ---------------------------------------------------------------------------
// WHY: A transpose moves every byte once in and once out, so its floor is a plain copy. The
// question is always "what fraction of a copy's bandwidth do you get, and why not more". This
// one is in nearly every CUDA interview list; drill 02 taught the fix with a recipe, here you
// get only the slow code. Same method: floor (the copy is timed for you), guess, one change,
// measure.
//
// TASK: transpose / launch_transpose start as a copy of the baseline. Make them at least 1.5x
//   faster than the baseline, same result (out = in transposed, R x C -> C x R, sizes need not
//   be multiples of 32). You may change kernel and launch. Fill in NOTES first. Hints at the bottom.
// NOTES (yours): copy = ___ GB/s;  baseline = ___ GB/s because ___;  plan: ___;  result: ___
// SAY IT: "The naive transpose reads rows coalesced but writes columns, so every warp store hits
// 32 sectors. I stage a 32 by 32 tile in shared memory so both the read and the write are
// coalesced, and pad the tile to 33 columns so reading it by column has no bank conflicts. I
// compare against a plain copy, which is the real limit."
#include "check.cuh"

__global__ void copy_kernel(const float* in, float* out, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i];
}

// Given: the original code.
__global__ void transpose_baseline(const float* in, float* out, int R, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < R && c < C) out[size_t(c) * R + r] = in[size_t(r) * C + c];
}

void launch_transpose_baseline(const float* in, float* out, int R, int C) {
    dim3 block(32, 8), grid(ceil_div(C, 32), ceil_div(R, 8));
    transpose_baseline<<<grid, block>>>(in, out, R, C);
}

// SOLUTION BEGIN
__global__ void transpose(const float* in, float* out, int R, int C) {
    __shared__ float tile[32][33];  // +1 column: a column read hits 32 different banks
    int c = blockIdx.x * 32 + threadIdx.x, r0 = blockIdx.y * 32;
    for (int k = threadIdx.y; k < 32; k += 8)  // read 32 rows of the tile, coalesced along c
        if (r0 + k < R && c < C) tile[k][threadIdx.x] = in[size_t(r0 + k) * C + c];
    __syncthreads();
    int r = r0 + threadIdx.x, c0 = blockIdx.x * 32;
    for (int k = threadIdx.y; k < 32; k += 8)  // write 32 rows of the output tile, coalesced along r
        if (c0 + k < C && r < R) out[size_t(c0 + k) * R + r] = tile[threadIdx.x][k];
}

void launch_transpose(const float* in, float* out, int R, int C) {
    dim3 block(32, 8), grid(ceil_div(C, 32), ceil_div(R, 32));
    transpose<<<grid, block>>>(in, out, R, C);
}
// SOLUTION ELSE
__global__ void transpose(const float* in, float* out, int R, int C) {
    int c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < R && c < C) out[size_t(c) * R + r] = in[size_t(r) * C + c];
}

void launch_transpose(const float* in, float* out, int R, int C) {
    dim3 block(32, 8), grid(ceil_div(C, 32), ceil_div(R, 8));
    transpose<<<grid, block>>>(in, out, R, C);
}
// SOLUTION END

int main() {
    {
        int R = 1000, C = 3001;
        auto h = random_vec(size_t(R) * C, 650);
        Dev<float> in(h), out(h.size());
        out.zero();
        launch_transpose(in.p, out.p, R, C);
        CUDA_OK(cudaGetLastError());
        auto got = out.down();
        bool ok = true;
        for (int r = 0; r < R && ok; ++r)
            for (int c = 0; c < C; ++c)
                if (got[size_t(c) * R + r] != h[size_t(r) * C + c]) { ok = false; break; }
        CHECK(ok, "1000 x 3001 (not multiples of 32): out[c][r] == in[r][c] everywhere");
    }
    {
        int R = 4096, C = 4096;
        size_t n = size_t(R) * C;
        auto h = random_vec(n, 651);
        Dev<float> in(h), out(n), ref(n);
        float tc = time_ms([&] { copy_kernel<<<ceil_div(n, 256), 256>>>(in.p, out.p, n); });
        float tb = time_ms([&] { launch_transpose_baseline(in.p, ref.p, R, C); });
        float tm = time_ms([&] { launch_transpose(in.p, out.p, R, C); });
        CUDA_OK(cudaGetLastError());
        CHECK(max_err(out.down(), ref.down()) == 0, "4096^2: same result as the baseline");
        double bytes = 2.0 * n * 4;
        std::printf("  4096^2 floats, read + write %.0f MB\n", bytes / 1e6);
        std::printf("  plain copy (the limit) %7.3f ms  %6.1f GB/s\n", tc, bytes / tc / 1e6);
        std::printf("  baseline transpose     %7.3f ms  %6.1f GB/s  (%3.0f%% of copy)\n", tb, bytes / tb / 1e6, 100 * tc / tb);
        std::printf("  your transpose         %7.3f ms  %6.1f GB/s  (%3.0f%% of copy, %.1fx)\n", tm, bytes / tm / 1e6,
                    100 * tc / tm, tb / tm);
        CHECK(tb / tm >= 1.5, "at least 1.5x faster than the baseline");
    }
    return report("65_fix_transpose");
}

// HINTS (only after 15 minutes stuck)
// 1. For a warp (32 consecutive c, same r): are the reads contiguous? Are the writes?
// 2. Load a 32 x 32 tile into __shared__ memory with coalesced reads, __syncthreads(), then write
//    it out so that consecutive threads write consecutive addresses of `out`.
// 3. Reading the tile by column: 32 threads, stride 32 floats -> one bank. Make the row 33 wide.
// 4. With 32 x 8 threads per block, each thread handles 4 rows of the tile (loop k += 8).
