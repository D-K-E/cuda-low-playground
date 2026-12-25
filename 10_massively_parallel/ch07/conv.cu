// convolution

#include <cooperative_groups.h>

template <typename Float>
__global__ void conv1D(const Float *__restrict__ filter,
                       const Float *__restrict__ in, Float *__restrict__ out,
                       const int n, const int r) {
  // implements y_i = \sum_{j=-r}^r f_{j+r} * x_{i + j}
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) {
    return;
  }
  Float s = 0.f;
  for (int j = -r; j <= r; j += 1) {
    Float f_i = filter[j + r];
    int in_i = i + j;
    if (in_i >= 0 && in_i < n) {
      Float x_i = in[in_i];
      s += f_i * x_i;
    }
  }
  out[i] = s;
}

template <typename Float>
__global__ void conv2D(const Float *__restrict__ filter,
                       const Float *__restrict__ in, Float *__restrict__ out,
                       const int width, const int height, const int r_x,
                       const int r_y) {
  // out_{y,x} = \sum_{j=-r_y}^{r_y} \sum_{k=-r_x}^{r_x} f_{j+r_y, k+r_x} *
  // N_{y+j, x+k}

  // filter size 2*r_y + 1, 2*r_x+1
  int tidx = blockIdx.x * blockDim.x + threadIdx.x;
  int tidy = blockIdx.y * blockDim.y + threadIdx.y;
  const int xsize = 2 * r_x + 1;
  Float s = 0.f;
  for (int j = -r_y; j <= r_y; j += 1) {
    for (int k = -r_x; k <= r_x; k += 1) {
      int fy = j + r_y;
      int fx = k + r_x;
      int in_r = tidy + j;
      int in_c = tidx + k;
      if (in_r >= 0 && in_r < height && in_c >= 0 && in_c < width) {
        s += filter[fy * xsize + fx] * in[in_r * width + in_c];
      }
    }
  }
  if (tidy < height && tidx < width) {
    out[tidy * width + tidx] = s;
  }
}

template <typename Float>
__global__ void conv3D(const Float *__restrict__ filter,
                       const Float *__restrict__ in, Float *__restrict__ out,
                       const int width, const int height, const int depth,
                       const int r_x, const int r_y, const int r_z) {
  // out_{z,y,x} = \sum_{z'=-r_z}^{r_z} \sum_{j=-r_y}^{r_y} \sum_{k=-r_x}^{r_x}
  //   f_{z'+r_z, j+r_y, k+r_x} * N_{z+z', y+j, x+k}

  // filter size 2*r_z + 1, 2*r_y + 1, 2*r_x+1, layout [z][y][x]
  int tidx = blockIdx.x * blockDim.x + threadIdx.x;
  int tidy = blockIdx.y * blockDim.y + threadIdx.y;
  int tidz = blockIdx.z * blockDim.z + threadIdx.z;
  const int xsize = 2 * r_x + 1;
  const int ysize = 2 * r_y + 1;
  Float s = 0.f;
  for (int j = -r_y; j <= r_y; j += 1) {
    for (int k = -r_x; k <= r_x; k += 1) {
      for (int z = -r_z; z <= r_z; z += 1) {
        int fy = j + r_y;
        int fx = k + r_x;
        int fz = z + r_z;
        int in_r = tidy + j;
        int in_c = tidx + k;
        int in_z = tidz + z;
        if (in_r >= 0 && in_r < height && in_c >= 0 && in_c < width &&
            in_z >= 0 && in_z < depth) {
          s += filter[(fz * ysize + fy) * xsize + fx] *
               in[(in_z * height + in_r) * width + in_c];
        }
      }
    }
  }
  if (tidy < height && tidx < width && tidz < depth) {
    out[(tidz * height + tidy) * width + tidx] = s;
  }
}

namespace cg = cooperative_groups;

constexpr int FilterRadiusX = 3;
constexpr int FilterRadiusY = 3;
constexpr int FilterRow = FilterRadiusY * 2 + 1;
constexpr int FilterCol = FilterRadiusX * 2 + 1;
constexpr int FilterSize = FilterRow * FilterCol;

__constant__ float Filter[FilterSize];

constexpr int OutTileDimX = 16;
constexpr int OutTileDimY = 16;
constexpr int InTileDimX = OutTileDimX + 2 * FilterRadiusX;
constexpr int InTileDimY = OutTileDimY + 2 * FilterRadiusY;

__global__ void conv2D_tiled_reference(const float *__restrict__ A,
                                       float *__restrict__ B, const int width,
                                       const int height) {
  // shape of the algorithm very similar to gemm

  // assuming blockDim.x == InTileDimX and blockDim.y == InTileDimY
  constexpr int InTileStride = InTileDimX + 1;

  __shared__ float InTile[InTileDimY * InTileStride];

  // find output tile location spanned by the current block
  int bin_r = blockIdx.y * OutTileDimY;
  int bin_c = blockIdx.x * OutTileDimX;

  int ty = threadIdx.y;
  int tx = threadIdx.x;

  int in_r = bin_r + ty;
  int in_c = bin_c + tx;

  int out_r = in_r - FilterRadiusY;
  int out_c = in_c - FilterRadiusX;

  auto block = cg::this_thread_block();

  // load A[Height][Width] to a[ty][tx]
  if (out_r >= 0 && out_r < height && out_c >= 0 && out_c < width) {
    InTile[ty * InTileStride + tx] = A[out_r * width + out_c];
  } else {
    InTile[ty * InTileStride + tx] = 0.f;
  }

  // sync
  cg::sync(block);

  int tileRow = ty - FilterRadiusY;
  int tileCol = tx - FilterRadiusX;
  // only threads inside the output tile compute; the halo threads only load.
  // for them ty + y and tx + x always stay inside [0, InTileDim)
  if (tileRow >= 0 && tileRow < OutTileDimY && tileCol >= 0 &&
      tileCol < OutTileDimX && out_r < height && out_c < width) {
    float s = 0.f;
    // iterate over the tile and multiply by Filter
#pragma unroll
    for (int x = -FilterRadiusX; x <= FilterRadiusX; x += 1) {
      int fx = x + FilterRadiusX;
      int tile_x = x + tx;
#pragma unroll
      for (int y = -FilterRadiusY; y <= FilterRadiusY; y += 1) {
        int fy = y + FilterRadiusY;
        int tile_y = y + ty;
        s += Filter[fy * FilterCol + fx] *
             InTile[tile_y * InTileStride + tile_x];
      }
    }
    // set the accumulated value to B[Height][Width] using output tile
    // location spanned by the curent block
    B[out_r * width + out_c] = s;
  }
}

constexpr int FilterRX = 3;
constexpr int FilterRY = 3;
constexpr int FilterRow = FilterRY * 2 + 1;
constexpr int FilterCol = FilterRX * 2 + 1;

constexpr int OutTileDimX = 12;
constexpr int OutTileDimY = 16;

constexpr int InTileDimX = OutTileDimX + 2 * FilterRX;
constexpr int InTileDimY = OutTileDimY + 2 * FilterRY;

__constant__ float F_c[FilterRow * FilterCol];

__global__ void conv2D_tiled_v1(const float *__restrict__ A,
                                float *__restrict__ B, const int width,
                                const int height) {
  // shape

  // assuming blockDim == input tile
  int by = blockIdx.y;
  int bx = blockIdx.x;

  int ty = threadIdx.y; // in input tile coordinate space
  int tx = threadIdx.x; // in input tile coordinate space

  int out_row_start = by * OutTileDimY;
  int out_col_start = bx * OutTileDimX;

  // find input tile coordinates from output tile block
  int irow = out_row_start + ty;
  int icol = out_col_start + tx;

  // transform input tile coordinates to output tile coordinates
  int row = irow - FilterRY;
  int col = icol - FilterRX;

  // ta
  constexpr int tile_stride = InTileDimX + 1;
  __shared__ float ta[InTileDimY * tile_stride];

  // load A to ta using input tile coordinates
  bool cond_row = row >= 0 && row < height;
  bool cond_col = col >= 0 && col < width;
  bool cond_tx = tx < InTileDimX;
  bool cond_ty = ty < InTileDimY;
  if (cond_row && cond_col && cond_tx && cond_ty) {
    ta[ty * tile_stride + tx] = A[row * width + col];
  } else {
    ta[ty * tile_stride + tx] = 0.f;
  }

  // sync
  auto block = cg::this_thread_block();
  cg::sync(block);

  // find output tile coordinates
  int tile_r = ty - FilterRY;
  int tile_c = tx - FilterRX;
  bool cond_tr = tile_r >= 0 && tile_r < OutTileDimY;
  bool cond_tc = tile_c >= 0 && tile_c < OutTileDimX;

  // if in output tile space
  if (cond_tr && cond_tc) {
    float s = 0.f;
    // do the accumulation op
    for (int x = -FilterRX; x <= FilterRX; x += 1) {
      int fx = x + FilterRX;
      bool cond_fx = fx < OutTileDimX;
      int ta_x = tx + x;
      bool cond_tax = ta_x >= 0 && ta_x < InTileDimX;
      for (int y = -FilterRY; y <= FilterRY; y += 1) {
        int fy = y + FilterRY;
        bool cond_fy = fy < OutTileDimY;
        int ta_y = ty + y;
        bool cond_tay = ta_y >= 0 && ta_y < InTileDimY;
        if (cond_fx && cond_tax && cond_fy && cond_tay) {
          s += F_c[fy * FilterCol + fx] * ta[ta_y * tile_stride + ta_x];
        }
      }
    }
    // store in B
    if (cond_row && cond_col) {
      B[row * width + col] = s;
    }
  }
}

const int FilterRZ = 3;
constexpr int FilterDepth = FilterRZ * 2 + 1;
constexpr int OutTileDimZ = 12;
constexpr int InTileDimZ = OutTileDimZ + 2 * FilterRZ;
__constant__ float F_c2[FilterRow * FilterCol * FilterDepth];

__global__ void conv3D_tiled_v1(const float *__restrict__ A,
                                float *__restrict__ B, const int width,
                                const int height, const int depth) {
  // shape

  // assuming blockDim == input tile
  int bz = blockIdx.z;
  int by = blockIdx.y;
  int bx = blockIdx.x;

  int tz = threadIdx.z; // in input tile coordinate space
  int ty = threadIdx.y; // in input tile coordinate space
  int tx = threadIdx.x; // in input tile coordinate space

  int out_depth_start = bz * OutTileDimZ;
  int out_row_start = by * OutTileDimY;
  int out_col_start = bx * OutTileDimX;

  // find input tile coordinates from output tile block
  int idepth = out_depth_start + tz;
  int irow = out_row_start + ty;
  int icol = out_col_start + tx;

  // transform input tile coordinates to output tile coordinates
  int d = idepth - FilterRZ;
  int row = irow - FilterRY;
  int col = icol - FilterRX;

  // ta
  constexpr int tile_stride_x = InTileDimX + 1;
  constexpr int tile_stride_y = InTileDimY + 1;
  __shared__ float ta[InTileDimZ * tile_stride_y * tile_stride_x];

  // load A to ta using input tile coordinates
  bool cond_depth = d >= 0 && d < depth;
  bool cond_row = row >= 0 && row < height;
  bool cond_col = col >= 0 && col < width;
  bool cond_tx = tx < InTileDimX;
  bool cond_ty = ty < InTileDimY;
  bool cond_tz = tz < InTileDimZ;
  if (cond_depth && cond_row && cond_col && cond_tx && cond_ty && cond_tz) {
    ta[(tz * tile_stride_y + ty) * tile_stride_x + tx] =
        A[(d * height + row) * width + col];
  } else {
    ta[(tz * tile_stride_y + ty) * tile_stride_x + tx] = 0.f;
  }

  // sync
  auto block = cg::this_thread_block();
  cg::sync(block);

  // find output tile coordinates
  int tile_d = tz - FilterRZ;
  int tile_r = ty - FilterRY;
  int tile_c = tx - FilterRX;
  bool cond_td = tile_d >= 0 && tile_d < OutTileDimZ;
  bool cond_tr = tile_r >= 0 && tile_r < OutTileDimY;
  bool cond_tc = tile_c >= 0 && tile_c < OutTileDimX;

  // if in output tile space
  if (cond_tr && cond_tc && cond_td) {
    float s = 0.f;
    // do the accumulation op
    for (int x = -FilterRX; x <= FilterRX; x += 1) {
      int fx = x + FilterRX;
      bool cond_fx = fx < OutTileDimX;
      int ta_x = tx + x;
      bool cond_tax = ta_x >= 0 && ta_x < InTileDimX;
      for (int y = -FilterRY; y <= FilterRY; y += 1) {
        int fy = y + FilterRY;
        bool cond_fy = fy < OutTileDimY;
        int ta_y = ty + y;
        bool cond_tay = ta_y >= 0 && ta_y < InTileDimY;
        for (int z = -FilterRZ; z <= FilterRZ; z += 1) {
          int fz = z + FilterRZ;
          bool cond_fz = fz < OutTileDimZ;
          int ta_z = tz + z;
          if (cond_fx && cond_tax && cond_fy && cond_tay) {
            float f = F_c2[(fz * FilterRow + fy) * FilterCol + fx];
            float t = ta[(ta_z * tile_stride_y + ta_y) * tile_stride_x + ta_x];
            s += f * t;
          }
        }
      }
    }
    // store in B
    if (cond_row && cond_col && cond_depth) {
      B[(d * height + row) * width + col] = s;
    }
  }
}
constexpr int FilterRx = 1;
constexpr int FilterRy = 1;

constexpr int FilterRow = FilterRX * 2 + 1;
constexpr int FilterCol = FilterRY * 2 + 1;
__constant__ float F_c3[FilterRow * FilterCol];
template <int FilterRX = FilterRx, int FilterRY = FilterRy, int OutTileDimX = 8,
          int OutTileDimY = 4>
__global__ void conv2D_tiled_v2(const float *__restrict__ A,
                                float *__restrict__ B, const int width,
                                const int height) {
  constexpr int InTileDimX = OutTileDimX + 2 * FilterRX;
  constexpr int InTileDimY = OutTileDimY + 2 * FilterRX;
  constexpr int TileStride = InTileDimX + 1;

  // assuming blockDim == input tile
  __shared__ float tile[InTileDimY * TileStride];

  // find block in out tile and in tile space
  int by = blockIdx.y * OutTileDimY;
  int bx = blockIdx.x * OutTileDimX;

  int tx = threadIdx.x; // in input tile coordinates
  int ty = threadIdx.y;

  int oty = ty - FilterRY;
  int otx = tx - FilterRX;

  int row = by + oty;
  int col = bx + otx;

  // load to tile
  bool row_load_condition = row >= 0 && row < height;
  bool col_load_condition = col >= 0 && col < width;
  bool tile_c_condition = tx < InTileDimX;
  bool tile_r_condition = ty < InTileDimY;
  if (row_load_condition && col_load_condition && tile_c_condition &&
      tile_r_condition) {
    tile[ty * TileStride + tx] = data[row * width + col];
  } else {
    tile[ty * TileStride + tx] = 0.f; // ghost tiles
  }

  // sync
  auto block = cg::this_thread_block();
  cg::sync(block);

  // do the op
  bool tile_row_store_condition = oty >= 0 && oty < OutTileDimY;
  bool tile_col_store_condition = otx >= 0 && otx < OutTileDimX;
  if (tile_row_store_condition && tile_col_store_condition) {
    float s = 0.f;
    // store
    for (int x = -FilterRX; x <= FilterRX; x += 1) {
      int fx = x + FilterRX;
      int ta_x = tx + x;

      for (int y = -FilterRY; y <= FilterRY; y += 1) {
        int fy = y + FilterRY;
        int ta_y = ty + y;
        s += F_c3[fy * FilterCol + fx] * tile[ta_y * TileStride + ta_x];
      }
    }
    if (row_load_condition && col_load_condition) {
      out[row * width + col] = s;
    }
  }
}
