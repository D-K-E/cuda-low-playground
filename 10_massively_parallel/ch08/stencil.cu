//

#include <cooperative_groups.h>

#include "../../common/bench.cuh"
#include <cstdio>
#include <vector>

namespace cg = cooperative_groups;

__device__ int idx_3d(int z, int y, int x, const int depth, const int height,
                      const int width) {
  int zidx = z * height + y;
  int yidx = zidx * width;
  int idx = yidx + x;
  return idx;
}

__device__ float at_3d(const float *__restrict__ data, int z, int y, int x,
                       const int depth, const int height, const int width) {
  int idx = idx_3d(z, y, x, depth, height, width);
  return data[idx];
}

__global__ void basic_stencil_3d(const float *__restrict__ data,
                                 float *__restrict__ out, const int depth,
                                 const int height, const int width) {
  // assuming blockDim == output dimension such that each thread fills
  // one cell of output
  int out_z = blockIdx.z * blockDim.z + threadIdx.z;
  int out_y = blockIdx.y * blockDim.y + threadIdx.y;
  int out_x = blockIdx.x * blockDim.x + threadIdx.x;

  // conditions
  bool z_cond = (out_z >= 1) && (out_z < depth - 1);
  bool y_cond = (out_y >= 1) && (out_y < height - 1);
  bool x_cond = (out_x >= 1) && (out_x < width - 1);

  // coefficients
  float c0 = 1.0f;
  float c1 = -0.5f;
  float c2 = 0.5f;
  float c3 = -0.5f;
  float c4 = 0.5f;
  float c5 = -0.5f;
  float c6 = 0.5f;

  //
  if (z_cond && y_cond && x_cond) {
    float d0 = at_3d(data, out_z, out_y, out_x, depth, height, width);
    float d1 = at_3d(data, out_z, out_y, out_x - 1, depth, height, width);
    float d2 = at_3d(data, out_z, out_y, out_x + 1, depth, height, width);
    float d3 = at_3d(data, out_z, out_y - 1, out_x, depth, height, width);
    float d4 = at_3d(data, out_z, out_y + 1, out_x, depth, height, width);
    float d5 = at_3d(data, out_z - 1, out_y, out_x, depth, height, width);
    float d6 = at_3d(data, out_z + 1, out_y, out_x, depth, height, width);
    int idx_out = idx_3d(out_z, out_y, out_x, depth, height, width);
    out[idx_out] =
        c0 * d0 + c1 * d1 + c2 * d2 + c3 * d3 + c4 * d4 + c5 * d5 + c6 * d6;
  }
}

template <int OutTileDimRow = 4, int OutTileDimCol = 8, int FilterRY = 1,
          int FilterRX = 1>
__global__ void tiled_stencil_2d(const float *__restrict__ data,
                                 float *__restrict__ out, const int depth,
                                 const int height, const int width) {
  // find input tile size
  constexpr int FilterRow = 2 * FilterRY + 1;
  constexpr int FilterCol = 2 * FilterRX + 1;
  constexpr int InTileDimRow = OutTileDimRow + 2 * FilterRY;
  constexpr int InTileDimCol = OutTileDimCol + 2 * FilterRX;
  constexpr int TileStride =
      InTileDimCol + 1; // +1 for avoiding banking conflicts

  // find outer tile spanned by block
  int by = blockIdx.y * OutTileDimRow;
  int bx = blockIdx.x * OutTileDimCol;

  // blockDim == input tile
  int ty = threadIdx.y; //
  int tx = threadIdx.x;

  // transform input tile coordinate to output tile space
  int oty = ty - FilterRY;
  int otx = tx - FilterRX;
  int row = by + oty;
  int col = bx + otx;

  // load data to input tile
  bool row_load_conditions = row >= 0 && row < height;
  bool col_load_conditions = col >= 0 && col < width;
  bool ty_load_condition = ty < InTileDimRow;
  bool tx_load_condition = tx < InTileDimCol;

  __shared__ float tile[InTileDimRow * TileStride];
  if (row_load_conditions && col_load_conditions && ty_load_condition &&
      tx_load_condition) {
    tile[ty * TileStride + tx] = data[row * width + col];
  }
  // sync
  auto block = cg::this_thread_block();
  cg::sync(block);

  // check store conditions (current thread is within output tile boundaries)
  bool row_store_conditions = row >= 1 && row < height - 1;
  bool col_store_conditions = col >= 1 && col < width - 1;
  bool tile_row_conditions = oty >= 0 && oty < OutTileDimRow;
  bool tile_col_conditions = otx >= 0 && otx < OutTileDimCol;
  float c0 = 1.0f;
  float c1 = -0.5f;
  float c2 = 0.5f;
  float c3 = -0.5f;
  float c4 = 0.5f;

  if (row_store_conditions && col_store_conditions && tile_row_conditions &&
      tile_col_conditions) {
    // do the op (multiply add with coefficients)
    float d0 = tile[ty * TileStride + tx];
    float d1 = tile[(ty - 1) * TileStride + tx];
    float d2 = tile[(ty + 1) * TileStride + tx];
    float d3 = tile[ty * TileStride + tx - 1];
    float d4 = tile[ty * TileStride + tx + 1];
    float s = d0 * c0 + d1 * c1 + c2 * d2 + c3 * d3 + c4 * d4;
    // store the result
    out[row * width + col] = s;
  }
}

// stencil with thread coarsening
template <int FilterRZ = 1, int FilterRY = 1, int FilterRX = 1,
          int OutTileDimDepth = 32, int OutTileDimRow = 8,
          int OutTileDimCol = 4>
__global__ void
stencil_3d_tiled_thread_coarsening(const float *__restrict__ data,
                                   float *__restrict__ out, const int depth,
                                   const int height, const int width) {
  constexpr int InTileDimRow = OutTileDimRow + 2 * FilterRY;
  constexpr int InTileDimCol = OutTileDimCol + 2 * FilterRX;
  constexpr int TileStride = InTileDimCol + 1;

  int by = blockIdx.y * OutTileDimRow;
  int bx = blockIdx.x * OutTileDimCol;
  int bz = blockIdx.z * OutTileDimDepth;

  int ty = threadIdx.y; // assuming blockDim is sized as input tile
  int tx = threadIdx.x;

  int oty = ty - FilterRY;    // output coordinate space
  int otx = tx - FilterRX;    // output coordinate space
  int row = by + oty;         // output coordinate space
  int col = bx + otx;         // output coordinate space
  int current_z = bz;         // z start in current
  int prev_z = current_z - 1; // previous z start

  // load previous and current layer to shared memory
  bool z_previous_load_condition = prev_z >= 0 && prev_z < depth;
  bool row_load_condition = row >= 0 && row < height;
  bool col_load_condition = col >= 0 && col < width;
  bool z_current_load_condition = current_z >= 0 && current_z < depth;

  __shared__ float prev_smm[InTileDimRow * TileStride];
  __shared__ float current_smm[InTileDimRow * TileStride];
  __shared__ float next_smm[InTileDimRow * TileStride];
  auto block = cg::this_thread_block();
  if (z_previous_load_condition && row_load_condition && col_load_condition) {
    size_t zyidx = prev_z * height + row;
    prev_smm[ty * TileStride + tx] = data[zyidx * width + col];
  }
  if (z_current_load_condition && row_load_condition && col_load_condition) {
    size_t zyidx = current_z * height + row;
    current_smm[ty * TileStride + tx] = data[zyidx * width + col];
  }
  float c0 = 1.0f;
  float c1 = -0.5f;
  float c2 = 0.5f;
  float c3 = -0.5f;
  float c4 = 0.5f;
  float c5 = -0.5f;
  float c6 = 0.5f;

  // iterate over z axis using out tile dimension as in
  for (int z = current_z; z < current_z + OutTileDimDepth; z++) {
    int next_z = z + 1;
    bool z_next_load_condition = next_z >= 0 && next_z < depth;
    // load the next layer to shared memory
    if (z_next_load_condition && row_load_condition && col_load_condition) {
      size_t zyidx = next_z * height + row;
      next_smm[ty * TileStride + tx] = data[zyidx * width + col];
    }
    cg::sync(block);

    // do the stencil op
    bool row_store_condition = row >= 1 && row < height - 1;
    bool col_store_condition = col >= 1 && col < width - 1;
    bool z_store_condition = z >= 1 && z < depth - 1;
    bool out_tile_row_condition = oty >= 0 && oty < OutTileDimRow;
    bool out_tile_col_condition = otx >= 0 && otx < OutTileDimCol;
    if (row_store_condition && col_store_condition && z_store_condition &&
        out_tile_col_condition && out_tile_row_condition) {
      float d0 = current_smm[ty * TileStride + tx];
      float d1 = current_smm[ty * TileStride + tx - 1];
      float d2 = current_smm[ty * TileStride + tx + 1];
      float d3 = current_smm[(ty - 1) * TileStride + tx];
      float d4 = current_smm[(ty + 1) * TileStride + tx];
      float d5 = prev_smm[ty * TileStride + tx];
      float d6 = next_smm[ty * TileStride + tx];
      float dc0 = d0 * c0;
      float dc1 = d1 * c1;
      float dc2 = d2 * c2;
      float dc3 = d3 * c3;
      float dc4 = d4 * c4;
      float dc5 = d5 * c5;
      float dc6 = d6 * c6;
      size_t zyidx = z * height + row;
      out[zyidx * width + col] = dc0 + dc1 + dc2 + dc3 + dc4 + dc5 + dc6;
    }
    cg::sync(block);
    // replace the previous buffer with current buffer
    prev_smm[ty * TileStride + tx] = current_smm[ty * TileStride + tx];
    // replace the next buffer with current buffer
    current_smm[ty * TileStride + tx] = next_smm[ty * TileStride + tx];
  }
}

// stencil with thread coarsening
template <int FilterRZ = 1, int FilterRY = 1, int FilterRX = 1,
          int OutTileDimDepth = 32, int OutTileDimRow = 8,
          int OutTileDimCol = 4>
__global__ void stencil_3d_registered_thread_coarsening(
    const float *__restrict__ data, float *__restrict__ out, const int depth,
    const int height, const int width) {
  //
  constexpr int InTileDimRow = OutTileDimRow + 2 * FilterRY;
  constexpr int InTileDimCol = OutTileDimCol + 2 * FilterRX;
  constexpr int TileStride = InTileDimCol + 1;

  // blockDim == input tile
  int bz = blockIdx.z * OutTileDimDepth;
  int by = blockIdx.y * OutTileDimRow;
  int bx = blockIdx.x * OutTileDimCol;

  //
  int ty = threadIdx.y; // in input tile space
  int tx = threadIdx.x;

  int oty = ty - FilterRY; // in output tile space
  int otx = tx - FilterRX;
  int row = by + oty;
  int col = bx + otx;

  __shared__ float current_smm[InTileDimRow * TileStride];

  // load to shared memory
  bool row_load_condition = row >= 0 && row < height;
  bool col_load_condition = col >= 0 && col < width;

  int zstart = bz;
  int prev_z = zstart - 1;
  bool prev_z_load_condition = prev_z >= 0 && prev_z < depth;
  float previous_z = 0.f;
  if (prev_z_load_condition && row_load_condition && col_load_condition) {
    size_t zyidx = prev_z * height + row;
    previous_z = data[zyidx * width + col];
  }

  float current_z = 0.f;
  bool curr_z_load_condition = zstart >= 0 && zstart < depth;
  if (curr_z_load_condition && row_load_condition && col_load_condition) {
    size_t zyidx = zstart * height + row;
    current_z = data[zyidx * width + col];
    current_smm[ty * TileStride + tx] = current_z;
  }
  int zend = zstart + OutTileDimDepth;

  auto block = cg::this_thread_block();

  float next_z = 0.f;

  // store conditions
  bool row_store_condition = row >= 1 && row < height - 1;
  bool col_store_condition = col >= 1 && col < width - 1;
  bool tile_row_condition = oty >= 0 && oty < OutTileDimRow;
  bool tile_col_condition = otx >= 0 && otx < OutTileDimCol;

  float c0 = 1.0f;
  float c1 = -0.5f;
  float c2 = 0.5f;
  float c3 = -0.5f;
  float c4 = 0.5f;
  float c5 = -0.5f;
  float c6 = 0.5f;

  for (int z = zstart; z < zend; z++) {
    int nz = z + 1;
    bool next_z_load_condition = nz >= 0 && nz < depth;
    next_z = 0.f;
    if (next_z_load_condition && row_load_condition && col_load_condition) {
      size_t zyidx = nz * height + row;
      next_z = data[zyidx * width + col];
    }
    cg::sync(block);

    //
    bool z_store_condition = z >= 1 && z < depth - 1;
    if (z_store_condition && row_store_condition && col_store_condition &&
        tile_row_condition && tile_col_condition) {
      float d0 = current_z;
      float d1 = current_smm[ty * TileStride + tx - 1];
      float d2 = current_smm[ty * TileStride + tx + 1];
      float d3 = current_smm[(ty - 1) * TileStride + tx];
      float d4 = current_smm[(ty + 1) * TileStride + tx];
      float d5 = previous_z;
      float d6 = next_z;
      float dc0 = d0 * c0;
      float dc1 = d1 * c1;
      float dc2 = d2 * c2;
      float dc3 = d3 * c3;
      float dc4 = d4 * c4;
      float dc5 = d5 * c5;
      float dc6 = d6 * c6;
      size_t zyidx = z * height + row;
      out[zyidx * width + col] = dc0 + dc1 + dc2 + dc3 + dc4 + dc5 + dc6;
    }
    cg::sync(block);
    previous_z = current_z;
    current_z = next_z;
    current_smm[ty * TileStride + tx] = current_z;
  }
}

// ---------------------------------------------------------------------------
// Host harness: ./stencil [W H D]   (defaults 53 61 67; REPS=n for timed launches)
// Every kernel is checked against ONE CPU reference built from the coefficients
// of basic_stencil_3d (kC below). Only the interior [1, dim-1) is defined; the
// border of the output stays 0 and must still be 0 afterwards.
// A kernel that hardcodes different coefficients (e.g. c0 = 0 or flipped signs)
// FAILS here on purpose: fix the kernel, or change kC if the change is intended.
// The tile constants below must match the kernels' template arguments.
// ---------------------------------------------------------------------------
// order: centre, x-1, x+1, y-1, y+1, z-1, z+1
static const float kC[7] = {1.0f, -0.5f, 0.5f, -0.5f, 0.5f, -0.5f, 0.5f};

static void stencil3d_cpu(const std::vector<float> &in, std::vector<float> &out,
                          int D, int H, int W) {
  auto at = [&](int z, int y, int x) { return in[((size_t)z * H + y) * W + x]; };
  for (int z = 1; z < D - 1; z++)
    for (int y = 1; y < H - 1; y++)
      for (int x = 1; x < W - 1; x++)
        out[((size_t)z * H + y) * W + x] =
            kC[0] * at(z, y, x) + kC[1] * at(z, y, x - 1) + kC[2] * at(z, y, x + 1) +
            kC[3] * at(z, y - 1, x) + kC[4] * at(z, y + 1, x) +
            kC[5] * at(z - 1, y, x) + kC[6] * at(z + 1, y, x);
}

// 5-point version for the 2D kernel: same coefficients, no z terms
static void stencil2d_cpu(const std::vector<float> &in, std::vector<float> &out,
                          int H, int W) {
  for (int y = 1; y < H - 1; y++)
    for (int x = 1; x < W - 1; x++)
      out[(size_t)y * W + x] =
          kC[0] * in[(size_t)y * W + x] + kC[1] * in[(size_t)y * W + x - 1] +
          kC[2] * in[(size_t)y * W + x + 1] + kC[3] * in[(size_t)(y - 1) * W + x] +
          kC[4] * in[(size_t)(y + 1) * W + x];
}

static int cdiv(int a, int b) { return (a + b - 1) / b; }

int main(int argc, char **argv) {
  int W = argc > 1 ? std::atoi(argv[1]) : 53;
  int H = argc > 2 ? std::atoi(argv[2]) : 61;
  int D = argc > 3 ? std::atoi(argv[3]) : 67;

  cudaDeviceProp prop;
  CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("%s, peak DRAM %.1f GB/s\n", prop.name, peak_dram_gbs());
  bool all = true;

  // ---- 2D ----------------------------------------------------------------
  {
    const size_t n = (size_t)W * H;
    auto in = random_vec(n, 1);
    std::vector<float> ref(n, 0.f);
    stencil2d_cpu(in, ref, H, W);
    float *d_in = to_device(in), *d_out = device_alloc(n);
    const double flops = 9.0 * n, bytes = 8.0 * n;
    std::printf("-- 2D, %d x %d\n", W, H);
    all &= check_and_time("tiled_stencil_2d<4,8,1,1>", d_out, ref, flops, bytes, 0x00, [&] {
      constexpr int OutRow = 4, OutCol = 8, RY = 1, RX = 1;
      dim3 b(OutCol + 2 * RX, OutRow + 2 * RY), g(cdiv(W, OutCol), cdiv(H, OutRow));
      tiled_stencil_2d<OutRow, OutCol, RY, RX><<<g, b>>>(d_in, d_out, 1, H, W);
    });
    CHECK(cudaFree(d_in)); CHECK(cudaFree(d_out));
  }

  // ---- 3D ----------------------------------------------------------------
  {
    const size_t n = (size_t)W * H * D;
    auto in = random_vec(n, 2);
    std::vector<float> ref(n, 0.f);
    stencil3d_cpu(in, ref, D, H, W);
    float *d_in = to_device(in), *d_out = device_alloc(n);
    const double flops = 13.0 * n, bytes = 8.0 * n;
    std::printf("-- 3D, %d x %d x %d\n", W, H, D);

    all &= check_and_time("basic_stencil_3d", d_out, ref, flops, bytes, 0x00, [&] {
      dim3 b(32, 4, 2), g(cdiv(W, 32), cdiv(H, 4), cdiv(D, 2));
      basic_stencil_3d<<<g, b>>>(d_in, d_out, D, H, W);
    });

    // thread coarsening along z: block = (InCol, InRow), z walked in a loop
    constexpr int RZ = 1, RY = 1, RX = 1, OutDepth = 32, OutRow = 8, OutCol = 4;
    dim3 b(OutCol + 2 * RX, OutRow + 2 * RY);
    dim3 g(cdiv(W, OutCol), cdiv(H, OutRow), cdiv(D, OutDepth));
    all &= check_and_time("stencil_3d_tiled_thread_coarsening", d_out, ref, flops,
                          bytes, 0x00, [&] {
      stencil_3d_tiled_thread_coarsening<RZ, RY, RX, OutDepth, OutRow, OutCol>
          <<<g, b>>>(d_in, d_out, D, H, W);
    });
    all &= check_and_time("stencil_3d_registered_thread_coarsening", d_out, ref,
                          flops, bytes, 0x00, [&] {
      stencil_3d_registered_thread_coarsening<RZ, RY, RX, OutDepth, OutRow, OutCol>
          <<<g, b>>>(d_in, d_out, D, H, W);
    });
    CHECK(cudaFree(d_in)); CHECK(cudaFree(d_out));
  }

  std::printf(all ? "ALL PASS\n" : "SOME FAILED\n");
  return all ? 0 : 1;
}
