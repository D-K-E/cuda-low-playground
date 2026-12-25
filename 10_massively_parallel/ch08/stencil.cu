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
  constexpr int InTileDimDepth = OutTileDimDepth + 2 * FilterRZ;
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
  float c0 = 0.f;
  float c1 = -0.5f;
  float c2 = 0.5f;
  float c3 = -0.5f;
  float c4 = 0.5f;
  float c5 = -0.5f;
  float c6 = 0.5f;

  // iterate over z axis using out tile dimension as in
  for (z = current_z; z < current_z + OutTileDimDepth; z++) {
    size_t next_z = z + 1;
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
      float d1 = current_smm[(ty + 1) * TileStride + tx];
      float d2 = current_smm[(ty - 1) * TileStride + tx];
      float d3 = current_smm[ty * TileStride + tx + 1];
      float d4 = current_smm[ty * TileStride + tx - 1];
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
  float previous_z;
  if (prev_z_load_condition && row_load_condition && col_load_condition) {
    size_t zyidx = prev_z * height + row;
    previous_z = data[zyidx + col];
  }

  float current_z;
  bool curr_z_load_condition = zstart >= 0 && zstart < depth;
  if (curr_z_load_condition && row_load_condition && col_load_condition) {
    size_t zyidx = zstart * height + row;
    current_z = data[zyidx + col];
    current_smm[ty * TileStride + tx] = current_z;
  }
  int zend = zstart + OutTileDimDepth;

  auto block = cg::this_thread_block();

  float next_z;

  // store conditions
  bool row_store_condition = row >= 1 && row < height - 1;
  bool col_store_condition = col >= 1 && col < width - 1;
  bool tile_row_condition = oty >= 0 && oty < OutTileDimRow;
  bool tile_col_condition = otx >= 0 && otx < OutTileDimCol;

  float c0 = 0.f;
  float c1 = -0.5f;
  float c2 = 0.5f;
  float c3 = -0.5f;
  float c4 = 0.5f;
  float c5 = -0.5f;
  float c6 = 0.5f;

  for (int z = ztart; z < zend; z++) {
    int nz = zstart + 1;
    bool next_z_load_condition = nz >= 0 && nz < depth;
    if (next_z_load_condition && row_load_condition && col_load_condition) {
      size_t zyidx = zstart * height + row;
      next_z = data[zyidx + col];
    }
    cg::sync(block);

    //
    bool z_store_condition = z >= 1 && z < depth - 1;
    if (row_store_condition && col_store_condition && tile_row_condition &&
        tile_col_condition) {
      float d0 = current_z;
      float d1 = current_smm[(ty + 1) * TileStride + tx];
      float d2 = current_smm[(ty - 1) * TileStride + tx];
      float d3 = current_smm[ty * TileStride + tx + 1];
      float d4 = current_smm[ty * TileStride + tx - 1];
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
