// convolution

#include <cooperative_groups.h>

#include "../../common/bench.cuh"
#include <cstdio>
#include <vector>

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
constexpr int RefFilterRow = FilterRadiusY * 2 + 1;
constexpr int RefFilterCol = FilterRadiusX * 2 + 1;
constexpr int FilterSize = RefFilterRow * RefFilterCol;

__constant__ float Filter[FilterSize];

constexpr int RefOutTileDimX = 16;
constexpr int RefOutTileDimY = 16;
constexpr int RefInTileDimX = RefOutTileDimX + 2 * FilterRadiusX;
constexpr int RefInTileDimY = RefOutTileDimY + 2 * FilterRadiusY;

__global__ void conv2D_tiled_reference(const float *__restrict__ A,
                                       float *__restrict__ B, const int width,
                                       const int height) {
  // shape of the algorithm very similar to gemm

  // assuming blockDim.x == RefInTileDimX and blockDim.y == RefInTileDimY
  constexpr int InTileStride = RefInTileDimX + 1;

  __shared__ float InTile[RefInTileDimY * InTileStride];

  // find output tile location spanned by the current block
  int bin_r = blockIdx.y * RefOutTileDimY;
  int bin_c = blockIdx.x * RefOutTileDimX;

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
  if (tileRow >= 0 && tileRow < RefOutTileDimY && tileCol >= 0 &&
      tileCol < RefOutTileDimX && out_r < height && out_c < width) {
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
        s += Filter[fy * RefFilterCol + fx] *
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
// 3D has its own (small) output tile: the block is the INPUT tile, and it must stay
// within 1024 threads: (4 + 6)^3 = 1000.
constexpr int OutTile3X = 4;
constexpr int OutTile3Y = 4;
constexpr int OutTile3Z = 4;
constexpr int InTile3X = OutTile3X + 2 * FilterRX;
constexpr int InTile3Y = OutTile3Y + 2 * FilterRY;
constexpr int InTile3Z = OutTile3Z + 2 * FilterRZ;
static_assert(InTile3X * InTile3Y * InTile3Z <= 1024,
              "3D input tile exceeds 1024 threads per block");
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

  int out_depth_start = bz * OutTile3Z;
  int out_row_start = by * OutTile3Y;
  int out_col_start = bx * OutTile3X;

  // find input tile coordinates from output tile block
  int idepth = out_depth_start + tz;
  int irow = out_row_start + ty;
  int icol = out_col_start + tx;

  // transform input tile coordinates to output tile coordinates
  int d = idepth - FilterRZ;
  int row = irow - FilterRY;
  int col = icol - FilterRX;

  // ta
  constexpr int tile_stride_x = InTile3X + 1;
  constexpr int tile_stride_y = InTile3Y + 1;
  __shared__ float ta[InTile3Z * tile_stride_y * tile_stride_x];

  // load A to ta using input tile coordinates
  bool cond_depth = d >= 0 && d < depth;
  bool cond_row = row >= 0 && row < height;
  bool cond_col = col >= 0 && col < width;
  bool cond_tx = tx < InTile3X;
  bool cond_ty = ty < InTile3Y;
  bool cond_tz = tz < InTile3Z;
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
  bool cond_td = tile_d >= 0 && tile_d < OutTile3Z;
  bool cond_tr = tile_r >= 0 && tile_r < OutTile3Y;
  bool cond_tc = tile_c >= 0 && tile_c < OutTile3X;

  // if in output tile space
  if (cond_tr && cond_tc && cond_td) {
    float s = 0.f;
    // do the accumulation op
    for (int x = -FilterRX; x <= FilterRX; x += 1) {
      int fx = x + FilterRX;
      int ta_x = tx + x;
      bool cond_tax = ta_x >= 0 && ta_x < InTile3X;
      for (int y = -FilterRY; y <= FilterRY; y += 1) {
        int fy = y + FilterRY;
        int ta_y = ty + y;
        bool cond_tay = ta_y >= 0 && ta_y < InTile3Y;
        for (int z = -FilterRZ; z <= FilterRZ; z += 1) {
          int fz = z + FilterRZ;
          int ta_z = tz + z;
          if (cond_tax && cond_tay) {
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

// v2 uses its own (smaller) filter; sized for the default radius
constexpr int V2FilterRow = FilterRy * 2 + 1;
constexpr int V2FilterCol = FilterRx * 2 + 1;
__constant__ float F_c3[V2FilterRow * V2FilterCol];
template <int FilterRX = FilterRx, int FilterRY = FilterRy, int OutTileDimX = 8,
          int OutTileDimY = 4>
__global__ void conv2D_tiled_v2(const float *__restrict__ A,
                                float *__restrict__ B, const int width,
                                const int height) {
  constexpr int InTileDimX = OutTileDimX + 2 * FilterRX;
  constexpr int InTileDimY = OutTileDimY + 2 * FilterRY;
  constexpr int FilterColT = 2 * FilterRX + 1;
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
    tile[ty * TileStride + tx] = A[row * width + col];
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
        s += F_c3[fy * FilterColT + fx] * tile[ta_y * TileStride + ta_x];
      }
    }
    if (row_load_condition && col_load_condition) {
      B[row * width + col] = s;
    }
  }
}

// ---------------------------------------------------------------------------
// Host harness: ./conv [W2 H2 [W3 H3 D3]]   (defaults 1003 771  67 61 53)
// REPS=n sets the number of timed launches. Sizes are deliberately ragged
// (not multiples of any tile). Zero padding outside the image everywhere.
// ---------------------------------------------------------------------------
static void conv1d_cpu(const std::vector<float> &f, const std::vector<float> &in,
                       std::vector<float> &out, int n, int r) {
  for (int i = 0; i < n; i++) {
    float s = 0.f;
    for (int j = -r; j <= r; j++)
      if (i + j >= 0 && i + j < n) s += f[j + r] * in[i + j];
    out[i] = s;
  }
}

static void conv2d_cpu(const std::vector<float> &f, const std::vector<float> &in,
                       std::vector<float> &out, int W, int H, int rx, int ry) {
  const int fw = 2 * rx + 1;
  for (int y = 0; y < H; y++)
    for (int x = 0; x < W; x++) {
      float s = 0.f;
      for (int j = -ry; j <= ry; j++)
        for (int k = -rx; k <= rx; k++) {
          int yy = y + j, xx = x + k;
          if (yy >= 0 && yy < H && xx >= 0 && xx < W)
            s += f[(j + ry) * fw + (k + rx)] * in[yy * W + xx];
        }
      out[y * W + x] = s;
    }
}

static void conv3d_cpu(const std::vector<float> &f, const std::vector<float> &in,
                       std::vector<float> &out, int W, int H, int D, int rx,
                       int ry, int rz) {
  const int fw = 2 * rx + 1, fh = 2 * ry + 1;
  for (int z = 0; z < D; z++)
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++) {
        float s = 0.f;
        for (int a = -rz; a <= rz; a++)
          for (int j = -ry; j <= ry; j++)
            for (int k = -rx; k <= rx; k++) {
              int zz = z + a, yy = y + j, xx = x + k;
              if (zz >= 0 && zz < D && yy >= 0 && yy < H && xx >= 0 && xx < W)
                s += f[((a + rz) * fh + (j + ry)) * fw + (k + rx)] *
                     in[(zz * H + yy) * W + xx];
            }
        out[(z * H + y) * W + x] = s;
      }
}

static int cdiv(int a, int b) { return (a + b - 1) / b; }

int main(int argc, char **argv) {
  int args[5] = {1003, 771, 67, 61, 53};
  for (int i = 0; i < 5 && i + 1 < argc; i++) args[i] = std::atoi(argv[i + 1]);

  cudaDeviceProp prop;
  CHECK(cudaGetDeviceProperties(&prop, 0));
  std::printf("%s, peak DRAM %.1f GB/s\n", prop.name, peak_dram_gbs());

  constexpr int R = 3; // radius used by every kernel except conv2D_tiled_v2
  bool all = true;

  // ---- 1D ----------------------------------------------------------------
  {
    const int n = (1 << 20) + 3;
    auto in = random_vec(n, 1), f = random_vec(2 * R + 1, 2);
    std::vector<float> ref(n);
    conv1d_cpu(f, in, ref, n, R);
    float *d_in = to_device(in), *d_f = to_device(f), *d_out = device_alloc(n);
    std::printf("-- 1D, n=%d\n", n);
    all &= check_and_time("conv1D", d_out, ref, 2.0 * (2 * R + 1) * n, 8.0 * n,
                          0xFF, [&] {
                            conv1D<float><<<cdiv(n, 256), 256>>>(d_f, d_in, d_out, n, R);
                          });
    CHECK(cudaFree(d_in)); CHECK(cudaFree(d_f)); CHECK(cudaFree(d_out));
  }

  // ---- 2D ----------------------------------------------------------------
  {
    const int W = args[0], H = args[1], taps = (2 * R + 1) * (2 * R + 1);
    auto in = random_vec((size_t)W * H, 3), f = random_vec(taps, 4);
    std::vector<float> ref((size_t)W * H);
    conv2d_cpu(f, in, ref, W, H, R, R);
    float *d_in = to_device(in), *d_f = to_device(f);
    float *d_out = device_alloc((size_t)W * H);
    CHECK(cudaMemcpyToSymbol(Filter, f.data(), taps * sizeof(float)));
    CHECK(cudaMemcpyToSymbol(F_c, f.data(), taps * sizeof(float)));
    const double flops = 2.0 * taps * W * H, bytes = 8.0 * W * H;
    std::printf("-- 2D, %d x %d, filter %dx%d\n", W, H, 2 * R + 1, 2 * R + 1);

    all &= check_and_time("conv2D (naive)", d_out, ref, flops, bytes, 0xFF, [&] {
      dim3 b(16, 16), g(cdiv(W, 16), cdiv(H, 16));
      conv2D<float><<<g, b>>>(d_f, d_in, d_out, W, H, R, R);
    });
    all &= check_and_time("conv2D_tiled_reference", d_out, ref, flops, bytes, 0xFF, [&] {
      constexpr int OutX = RefOutTileDimX, OutY = RefOutTileDimY;
      dim3 b(OutX + 2 * R, OutY + 2 * R), g(cdiv(W, OutX), cdiv(H, OutY));
      conv2D_tiled_reference<<<g, b>>>(d_in, d_out, W, H);
    });
    all &= check_and_time("conv2D_tiled_v1", d_out, ref, flops, bytes, 0xFF, [&] {
      constexpr int OutX = OutTileDimX, OutY = OutTileDimY;
      dim3 b(OutX + 2 * R, OutY + 2 * R), g(cdiv(W, OutX), cdiv(H, OutY));
      conv2D_tiled_v1<<<g, b>>>(d_in, d_out, W, H);
    });
    CHECK(cudaFree(d_f));

    // v2 is templated and its filter has radius 1 (F_c3 is 3x3)
    {
      auto f1 = random_vec(9, 5);
      std::vector<float> ref1((size_t)W * H);
      conv2d_cpu(f1, in, ref1, W, H, 1, 1);
      CHECK(cudaMemcpyToSymbol(F_c3, f1.data(), 9 * sizeof(float)));
      all &= check_and_time("conv2D_tiled_v2<1,1,8,4> (r=1)", d_out, ref1,
                            2.0 * 9 * W * H, bytes, 0xFF, [&] {
        constexpr int OutX = 8, OutY = 4, R1 = 1;
        dim3 b(OutX + 2 * R1, OutY + 2 * R1), g(cdiv(W, OutX), cdiv(H, OutY));
        conv2D_tiled_v2<1, 1, OutX, OutY><<<g, b>>>(d_in, d_out, W, H);
      });
    }
    CHECK(cudaFree(d_in)); CHECK(cudaFree(d_out));
  }

  // ---- 3D ----------------------------------------------------------------
  {
    const int W = args[2], H = args[3], D = args[4];
    const int taps = (2 * R + 1) * (2 * R + 1) * (2 * R + 1);
    const size_t n = (size_t)W * H * D;
    auto in = random_vec(n, 6), f = random_vec(taps, 7);
    std::vector<float> ref(n);
    conv3d_cpu(f, in, ref, W, H, D, R, R, R);
    float *d_in = to_device(in), *d_f = to_device(f), *d_out = device_alloc(n);
    CHECK(cudaMemcpyToSymbol(F_c2, f.data(), taps * sizeof(float)));
    const double flops = 2.0 * taps * n, bytes = 8.0 * n;
    std::printf("-- 3D, %d x %d x %d, filter %d^3\n", W, H, D, 2 * R + 1);

    all &= check_and_time("conv3D (naive)", d_out, ref, flops, bytes, 0xFF, [&] {
      dim3 b(8, 8, 4), g(cdiv(W, 8), cdiv(H, 8), cdiv(D, 4));
      conv3D<float><<<g, b>>>(d_f, d_in, d_out, W, H, D, R, R, R);
    });

    // block == input tile
    constexpr int OutX = OutTile3X, OutY = OutTile3Y, OutZ = OutTile3Z;
    dim3 b(OutX + 2 * R, OutY + 2 * R, OutZ + 2 * R);
    int threads = b.x * b.y * b.z;
    if (threads > prop.maxThreadsPerBlock || (int)b.z > prop.maxThreadsDim[2]) {
      std::printf("%-34s SKIP  block %ux%ux%u = %d threads > limit %d "
                  "(shrink the output tile)\n",
                  "conv3D_tiled_v1", b.x, b.y, b.z, threads, prop.maxThreadsPerBlock);
    } else {
      all &= check_and_time("conv3D_tiled_v1", d_out, ref, flops, bytes, 0xFF, [&] {
        dim3 g(cdiv(W, OutX), cdiv(H, OutY), cdiv(D, OutZ));
        conv3D_tiled_v1<<<g, b>>>(d_in, d_out, W, H, D);
      });
    }
    CHECK(cudaFree(d_in)); CHECK(cudaFree(d_f)); CHECK(cudaFree(d_out));
  }

  std::printf(all ? "ALL PASS\n" : "SOME FAILED\n");
  return all ? 0 : 1;
}
