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

  // shape of the algorithm

  // find col, row in out tile
  int bx = blockIdx.x * OutTileDimX;
  int by = blockIdx.y * OutTileDimY;
  int ty = threadIdx.y;
  int tx = threadIdx.x;

  int in_r = by + ty;
  int in_c = bx + tx;
  int row = in_r - FilterRadiusY;
  int col = in_c - FilterRadiusX;

  constexpr int tile_stride = InTileDimX + 1;
  __shared__ float ta[InTileDimY * tile_stride];

  // load A[Height][Width] into ta[ty][tx]
  if (row >= 0 && row < height && col >= 0 && col < width) {
    float a = A[row * width + col];
    ta[ty * tile_stride + tx] = a;
  } else {
    ta[ty * tile_stride + tx] = 0.f;
  }

  // sync
  auto block = cg::this_thread_block();
  cg::sync(block);

  // find where input tile coordinates correspond to in output tile coordinates
  int outTileRow = ty - FilterRadiusY;
  int outTileCol = tx - FilterRadiusX;
  if (outTileRow >= 0 && outTileRow < OutTileDimY && outTileCol >= 0 &&
      outTileCol < OutTileDimX && col < width && row < height) {
    float s = 0.f;

    // for coordinates corresponding to output tile
    // do the aggregation for conv from filter and input tile
    for (int x = -FilterRX; x < FilterRX; x += 1) {
      int fx = x + FilterRX;
      int tile_x = tx + x;
      for (int y = -FilterRY; y < FilterRY; y += 1) {
        int fy = y + FilterRY;
        int tile_y = ty + y;
        if (tile_x >= 0 && tile_x < InTileDimX && tile_y >= 0 &&
            tile_y < InTileDimY && fy >= 0 && fy < FilterRow && fx >= 0 &&
            fx < FilterCol) {
          float f = F_c[fy * FilterCol + x];
          s += f * ta[tile_y * tile_stride + tile_x];
        }
      }
    }
    // store to B[Height][Width]
    B[row * width + col] = s;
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

  // assumptions
  // blockDim.x == input tile x
  // blockDim.y == input tile y
  // blockDim.z == input tile z
  int bd = blockIdx.z * OutTileDimZ;
  int by = blockIdx.y * OutTileDimY;
  int bx = blockIdx.x * OutTileDimX;

  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int tz =
      threadIdx.z; // a coordinate in blockDim.z needs to be converted to out

  // find col,row, depth in output
  int out_d = bd + tz - 2 * FilterRZ;
  int out_r = by + ty - 2 * FilterRY;
  int out_c = bx + tx - 2 * FilterRX;

  //
  __shared__ float ta[InTileDimZ * (InTileDimY + 1) * (InTileDimX + 1)];

  // load A[depth][height][width] to ta[tz][ty][tx]
  bool out_d_cond = out_d >= 0 && out_d < depth;
  bool out_r_cond = out_r >= 0 && out_r < height;
  bool out_c_cond = out_c >= 0 && out_c < width;
  bool ta_x = tx < InTileDimX;
  bool ta_y = ty < InTileDimY;
  bool ta_z = tz < InTileDimZ;
  if (out_d_cond && out_r_cond && out_c_cond && ta_x && ta_y && ta_z) {
    int idx_z = tz * (InTileDimY + 1);
    int idx_y = idx_z + ty;
    int idx = idx_y * (InTileDimX + 1) + tx;
    ta[idx] = A[(out_d * height + out_r) * width + out_c];
  }

  // sync
  auto block = cg::this_thread_block();
  cg::sync(block);

  // if output tile coordinates
  int tile_z = tz - 2 * FilterRZ;
  int tile_r = tx - 2 * FilterRX;
  int tile_y = ty - 2 * FilterRY;
  ta_z = tile_z >= 0 && tile_z <= OutTileDimZ;
  ta_x = tile_x >= 0 && tile_x <= OutTileDimX;
  ta_y = tile_y >= 0 && tile_y <= OutTileDimY;
  if (ta_z && ta_y && ta_x) {
    float s = 0.f;
    // do the sum aggregation for filter and tile multiplication
    for (int x = -FilterRX; x < FilterRX; x += 1) {
      int fx = x + FilterRX;
      for (int y = -FilterRY; y < FilterRY; y += 1) {
        int fy = y + FilterRX;
        for (int z = -FilterRZ; z < FilterRZ; z += 1) {
          int fz = z + FilterRZ;
          float f = F_c2[(fz * FilterY + fy) * FilterX + fx];
          float t = ta[((tile_z + z) * (InTileDimY + 1) + tile_y + y) *
                           (InTileDimX + 1) +
                       tile_x + x];
          s += f * t;
        }
      }
    }
    // store B[depth][row][col] = sum
    if (out_d_cond && out_r_cond && out_c_cond) {
      B[(out_d * height + out_r) * width + out_c] = s;
    }
  }
}
