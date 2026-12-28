// various kernels
#include "../common/bench.cuh"
#include <algorithm>
#include <cooperative_groups.h>
#include <cstdlib>
#include <vector>

// reduce
template <size_t MaxNbWarpsPerBlock>
__global__ void block_reduce_warp(const float *__restrict__ in,
                                  float *__restrict__ out, int n) {
  //
  // grid stride
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = gridDim.x * blockDim.x;

  float s = 0.f;
  for (size_t i = tid; i < n; i += stride) {
    s += in[i];
  }

  // aggregate lane sum
  constexpr int warp_size = 32;
  auto block = cg::this_thread_block();
  auto g = cg::tiled_partition<warp_size>(block);

  for (size_t i = warp_size / 2; i > 0; i /= 2) {
    // i = warp_size >> 1; i >>= 1
    s += g.shfl_down(s, i);
  }

  // assign to shared memory
  __shared__ float warp_sum_smm[MaxNbWarpsPerBlock];
  int lane = threadIdx.x % warp_size;
  int warp_id = threadIdx.x / warp_size;
  if (lane == 0) {
    warp_sum_smm[warp_id] = s;
  }
  cg::sync(block);

  // at warp 0, use lane to access to shared memory
  if (warp_id == 0) {
    float bsum = 0.f;
    int nb_warps = blockDim.x / warp_size;
    for (int i = lane; i < nb_warps; i += MaxNbWarpsPerBlock) {
      bsum += warp_sum_smm[i];
    }
    // aggregate lane sum
    for (size_t i = warp_size / 2; i > 0; i /= 2) {
      bsum += g.shfl_down(bsum, i);
    }

    if (lane == 0) {
      out[blockIdx.x] = bsum;
    }
  }
}

template <size_t Tile>
__global__ void transpose_tiled(const float *__restrict__ in,
                                float *__restrict__ out, int width,
                                int height) {
  // shape algorithm
  constexpr int nb_cols_spanned_by_block = Tile;
  constexpr int nb_rows_spanned_by_block = Tile;
  constexpr int TileStride = Tile + 1;

  __shared__ float tile[Tile * TileStride];

  int bystart = blockIdx.y * nb_rows_spanned_by_block;
  int bxstart = blockIdx.x * nb_cols_spanned_by_block;
  int ty = threadIdx.y;
  int tx = threadIdx.x;

  // load in[R][C] to tile[ty][tx]
  for (size_t i = 0; i < nb_rows_spanned_by_block; i += blockDim.y) {
    int r = bystart + i + ty;
    int c = bxstart + tx;
    if (r < height && c < width) {
      tile[ty * TileStride + tx] = in[r * height + c];
    }
  }

  // swap indices
  auto block = cg::this_thread_block();
  cg::sync(block);

  // store tile to out
  // out[C][R] from t[c][r]
  for (size_t i = 0; i < nb_rows_spanned_by_block; i += blockDim.y) {
    int r = bxstart + i + ty;
    int c = bystart + tx;
    if (r < width && c < height) {
      out[r * height + c] = tile[tx * TileStride + ty];
    }
  }
}

template <size_t Tile>
__global__ void gemm_tiled(const float *__restrict__ A,
                           const float *__restrict__ B, float *__restrict__ C,
                           int M, int N, int K) {
  //
  constexpr int nb_cols_spanned_by_block = Tile;
  constexpr int nb_rows_spanned_by_block = Tile;
  constexpr int TileStride = Tile + 1;
  __shared__ float ta[Tile * TileStride];
  __shared__ float tb[Tile * TileStride];

  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int by = blockIdx.y;
  int bx = blockIdx.x;
  int row_start = by * nb_rows_spanned_by_block;
  int col_start = bx * nb_cols_spanned_by_block;

  float acc = 0.f;
  auto block = cg::this_thread_block();

  int nb_phase = (K + Tile - 1) / Tile;
  for (size_t i = 0; i < nb_phase; i++) {
    int k = i * Tile;

    // load A to tile_a
    int r_a = row_start + ty;
    int c_a = k + tx;
    if (r_a < M && c_a < K) {
      ta[ty * TileStride + tx] = A[r_a * K + c_a];
    } else {
      ta[ty * TileStride + tx] = 0.f;
    }
    // load B to tile_b
    int r_b = k + ty;
    int c_b = col_start + tx;
    if (r_b < K && c_b < N) {
      tb[ty * TileStride + tx] = B[r_b * N + c_b];
    } else {
      tb[ty * TileStride + tx] = 0.f;
    }
    // sync
    cg::sync(block);

    // op between tiles
    for (size_t j = 0; j < Tile; j++) {
      int ta_r = ty;
      int ta_c = j;
      int tb_r = j;
      int tb_c = tx;
      acc += ta[ta_r * TileStride + ta_c] * tb[tb_r * TileStride + tb_c];
    }
  }

  // store
  int row = row_start + ty;
  int col = col_start + tx;
  if (row < M && col < N) {
    out[row * N + col] = acc;
  }
}
constexpr int FilterRx = 1;
constexpr int FilterRy = 1;
constexpr int FilterRow = 2 * FilterRx + 1;
constexpr int FilterCol = 2 * FilterRy + 1;

__constant__ float F_c[FilterRow * FilterCol];
template <int FilterRX = FilterRx, int FilterRY = FilterRy, int OutTileDimX = 8,
          int OutTileDimY = 4>
__global__ void conv2d_tiled(const float *__restrict__ A, float *__restrict__ B,
                             const int width, const int height) {
  constexpr int InTileDimX = OutTileDimX + 2 * FilterRX;
  constexpr int InTileDimY = OutTileDimY + 2 * FilterRY;

  constexpr int TileStride = InTileDimX + 1;
  __shared__ float tile[InTileDimY + TileStride];

  //
  int by = blockIdx.y * OutTileDimY;
  int bx = blockIdx.x * OutTileDimX;

  int ty = threadIdx.y;
  int tx = threadIdx.x;

  int oty = ty - FilterRY;
  int otx = tx - FilterRX;

  int row = by + oty;
  int col = bx + otx;

  // load to tile
  bool row_load_condition = row >= 0 && row < height;
  bool col_load_condition = col >= 0 && col < width;
  bool tile_r_condition = ty < InTileDimY;
  bool tile_c_condition = tx < InTileDimX;
  if (row_load_condition && col_load_condition && tile_r_condition &&
      tile_c_condition) {
    tile[ty * TileStride + tx] = A[row * width + col];
  } else {
    tile[ty * TileStride + tx] = 0.f; // ghost tiles
  }

  auto block = cg::this_thread_block();
  cg::sync(block);

  //
  bool tile_r_store_condition = oty >= 0 && oty < OutTileDimY;
  bool tile_c_store_condition = otx >= 0 && otx < OutTileDimX;
  if (tile_r_store_condition && tile_c_store_condition) {
    float s = 0.f;

    for (int x = -FilterRX; x < FilterRX; x++) {
      int fx = x + FilterRX;
      int ta_x = tx + x;
      for (int y = -FilterRY; y < FilterRY; y++) {
        int fy = y + FilterRY;
        int ta_y = ty + y;
        s += F_c[fy * FilterCol + fx] * tile[ta_y * TileStride + ta_x];
      }
    }

    if (row_load_condition && col_load_condition) {
      B[row * width + col] = s;
    }
  }
}

constexpr int FilterRx = 1;
constexpr int FilterRy = 1;
constexpr int FilterRow = 2 * FilterRx + 1;
constexpr int FilterCol = 2 * FilterRy + 1;

__constant__ float F_c1[FilterRow * FilterCol];
template <int FilterRX = FilterRx, int FilterRY = FilterRy, int OutTileDimX = 8,
          int OutTileDimY = 4>
__global__ void stencil_tiled(const float *__restrict__ A,
                              float *__restrict__ B, const int width,
                              const int height) {
  constexpr int InTileRow = OutTileDimY + 2 * FilterRY;
  constexpr int InTileCol = OutTileDimX + 2 * FilterRX;
  constexpr int TileStride = InTileCol + 1;

  int by = blockIdx.y * OutTileDimY;
  int bx = blockIdx.x * OutTileDimX;

  // blockDim == input tile
  int ty = threadIdx.y;
  int tx = threadIdx.x;

  int oty = ty - FilterRY;
  int otx = tx - FilterRX;
  int row = by + oty;
  int col = bx + otx;

  //
  bool row_load_condition = row >= 0 && row < height;
  bool col_load_condition = col >= 0 && col < width;
  bool ty_load_condition = ty < InTileDimY;
  bool tx_load_condition = tx < InTileDimX;

  __shared__ float tile[InTileDimY * TileStride];
  if (row_load_condition && col_load_condition && ty_load_condition &&
      tx_load_condition) {
    tile[ty * TileStride + tx] = A[row * width + col];
  } else {
    tile[ty * TileStride + tx] = 0.f;
  }

  //
  auto block = cg::this_thread_block();
  cg::sync(block);

  //
  bool row_store_condition = row >= 1 && row < height - 1;
  bool col_store_condition = col >= 1 && col < width - 1;
  bool tile_row_condition = oty >= 0 && oty < OutTileDimY;
  bool tile_col_condition = otx >= 0 && otx < OutTileDimX;

  float c0 = 1.0f;
  float c1 = -0.5f;
  float c2 = 0.5f;
  float c3 = -0.5f;
  float c4 = 0.5f;
  if (row_store_condition && col_store_condition && tile_row_condition &&
      tile_col_condition) {
    float d0 = tile[ty * TileStride + tx];
    float d1 = tile[(ty - 1) * TileStride + tx];
    float d2 = tile[(ty + 1) * TileStride + tx];
    float d3 = tile[ty * TileStride + tx - 1];
    float d4 = tile[ty * TileStride + tx + 1];
    float s = d0 * c0 + d1 * c1 + d2 * c2 + d3 * c3 + d4 * c4;
    out[row * width + col] = s;
  }
}
