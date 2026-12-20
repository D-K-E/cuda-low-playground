//

#include <cooperative_groups.h>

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
    float idx_out = idx_3d(out_z, out_y, out_x, depth, height, width);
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
  float c0 = 0.f;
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
  constexpr int InTileDimDepth = OutTileDimDepth + 2 * FilterRZ + 1;
  constexpr int InTileDimRow = OutTileDimRow + 2 * FilterRY + 1;
  constexpr int InTileDimCol = OutTileDimCol + 2 * FilterRX + 1;

  int by = blockIdx.y * OutTileDimRow;
  int bx = blockIdx.x * OutTileDimCol;
  int bz = blockIdx.z * OutTileDimDepth;

  int ty = threadIdx.y; // assuming blockDim is sized as input tile
  int tx = threadIdx.x;

  int oty = ty - FilterRY;
  int otx = tx - FilterRX;
  int row = by + oty;
  int col = bx + otx;

  // load previous and current layer to shared memory

  // iterate over z axis using out tile dimension as in
  // for z = bz; i < bz+OutTileDimDepth; i++

  // under iter:
  // load the next layer to shared memory
  // do the stencil op
  // replace the previous buffer with current buffer
  // replace the next buffer with current buffer
}
