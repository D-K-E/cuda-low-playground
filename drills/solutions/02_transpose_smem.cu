// 02 Transpose through shared memory: coalesce BOTH sides, pad away bank conflicts
// ---------------------------------------------------------------------------
// WHY: out[c][r] = in[r][c]. A naive kernel can coalesce the read or the write, never both
// (drill 01). Fix: a block loads a 32x32 tile with coalesced reads into SHARED memory, then
// writes it out transposed with coalesced writes. The transposed read from shared memory is
// a COLUMN of the tile, and that is where bank conflicts come from:
//     32 banks, 4 bytes wide, bank = (word address) % 32
//     tile[32][32]: column j = words j, 32+j, 64+j ... -> all in bank j -> 32-way conflict
//     tile[32][33]: column j = words j, 33+j, 66+j ... -> banks j, j+1, j+2 ... -> no conflict
// One padding float per row turns 32 serial accesses into 1.
// Block (32, 8): each thread copies 4 rows of the tile (rows ty, ty+8, ty+16, ty+24).
//
// TASK: transpose_tiled(in, out, R, C): in is R x C, out is C x R, row-major.
//   __shared__ float tile[32][33];
//   x = blockIdx.x*32 + tx, y = blockIdx.y*32 + ty;
//   for j in 0,8,16,24: if (x < C && y+j < R) tile[ty+j][tx] = in[(y+j)*C + x];
//   __syncthreads();
//   x = blockIdx.y*32 + tx, y = blockIdx.x*32 + ty;           (swap the BLOCK indices)
//   for j in 0,8,16,24: if (x < R && y+j < C) out[(y+j)*R + x] = tile[tx][ty+j];
// SAY IT: "I stage a 32 by 32 tile in shared memory so both the global read and the global
// write are coalesced, and pad each row to 33 floats so reading a column hits 32 different
// banks. I measure it as a fraction of a plain copy's bandwidth."
#include "check.cuh"

constexpr int TILE = 32, ROWS = 8;

// Given: reads coalesced, writes strided by R.
__global__ void transpose_naive(const float* in, float* out, int R, int C) {
    int c = blockIdx.x * TILE + threadIdx.x;
    int r = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS)
        if (c < C && r + j < R) out[c * R + (r + j)] = in[(r + j) * C + c];
}

// Given: the speed limit, a plain tiled copy with the same launch shape.
__global__ void copy_tiled(const float* in, float* out, int R, int C) {
    int c = blockIdx.x * TILE + threadIdx.x;
    int r = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS)
        if (c < C && r + j < R) out[(r + j) * C + c] = in[(r + j) * C + c];
}

__global__ void transpose_tiled(const float* in, float* out, int R, int C) {
    // SOLUTION BEGIN
    __shared__ float tile[TILE][TILE + 1];
    int x = blockIdx.x * TILE + threadIdx.x;
    int y = blockIdx.y * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS)
        if (x < C && y + j < R) tile[threadIdx.y + j][threadIdx.x] = in[(y + j) * C + x];
    __syncthreads();
    x = blockIdx.y * TILE + threadIdx.x;
    y = blockIdx.x * TILE + threadIdx.y;
    for (int j = 0; j < TILE; j += ROWS)
        if (x < R && y + j < C) out[(y + j) * R + x] = tile[threadIdx.x][threadIdx.y + j];
    // SOLUTION END stub:
}

int main() {
    auto grid_for = [](int R, int C) { return dim3(ceil_div(C, TILE), ceil_div(R, TILE)); };
    dim3 block(TILE, ROWS);
    {   // ragged edges: 70 x 45 is not a multiple of 32 in either direction
        int R = 70, C = 45;
        auto h = random_vec(size_t(R) * C, 3);
        Dev<float> in(h), out(h.size());
        out.zero();
        transpose_tiled<<<grid_for(R, C), block>>>(in.p, out.p, R, C);
        CUDA_OK(cudaGetLastError());
        auto got = out.down();
        bool ok = true;
        for (int r = 0; r < R; ++r)
            for (int c = 0; c < C; ++c) ok &= got[c * R + r] == h[r * C + c];
        CHECK(ok, "70 x 45: out[c][r] == in[r][c] for every element");
    }
    {
        int R = 4096, C = 4096;
        auto h = random_vec(size_t(R) * C, 4);
        Dev<float> in(h), out(h.size());
        double bytes = 2.0 * R * C * sizeof(float);
        float tc = time_ms([&] { copy_tiled<<<grid_for(R, C), block>>>(in.p, out.p, R, C); });
        float tn = time_ms([&] { transpose_naive<<<grid_for(R, C), block>>>(in.p, out.p, R, C); });
        float tt = time_ms([&] { transpose_tiled<<<grid_for(R, C), block>>>(in.p, out.p, R, C); });
        CUDA_OK(cudaGetLastError());
        auto got = out.down();
        CHECK(got[size_t(7) * R + 4000] == h[size_t(4000) * C + 7], "4096^2: out[7][4000] == in[4000][7]");
        std::printf("  copy (speed limit) %7.3f ms  %6.1f GB/s\n", tc, bytes / tc / 1e6);
        std::printf("  naive transpose    %7.3f ms  %6.1f GB/s\n", tn, bytes / tn / 1e6);
        std::printf("  tiled + padding    %7.3f ms  %6.1f GB/s  (%.0f%% of copy)\n", tt, bytes / tt / 1e6,
                    100 * tc / tt);
        std::printf("  try it: change TILE + 1 to TILE and run again (bank conflicts)\n");
    }
    return report("02_transpose_smem");
}
