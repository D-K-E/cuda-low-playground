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

__global__ void tiled_stencil_3d(const float *__restrict__ data,
                                 float *__restrict__ out, const int depth,
                                 const int height, const int width);
