// convolution

template <typename Float>
__global__ void conv1D(const Float *__restrict__ filter,
                       const Float *__restrict__ in, Float *__restrict__ out,
                       const int n, const int r) {
  // implements y_i = \sum_{j=-r}^r f_{j+r} * x_{i + j}
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < r) {
    return;
  }
  Float s = 0;
  for (size_t j = -r; j < r; j += 1) {
    Float f_i = filter[j + r];
    int in_i = i + j;
    if (in_i < n) {
      Float x_i = in[i + j];
      s += f_i * x_i;
    }
  }
  y[i] = s;
}

template <typename Float>
__global__ void conv2D(const Float *__restrict__ filter,
                       const Float *__restrict__ in, Float *__restrict__ out,
                       const int width, const int height, const int r_x,
                       const int r_y) {
  // out_{y,x} = \sum_{j=-r_y}^{r_y} \sum_{k=-r_x}^{r_x} f_{j+r_y, k+r_x} *
  // N_{y+j, x+k}
}
