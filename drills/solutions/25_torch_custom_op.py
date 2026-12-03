# 25 A custom CUDA operator in PyTorch: fused bias + GELU through load_inline
# ---------------------------------------------------------------------------
# WHY: Researchers live in PyTorch; your kernel has to be callable from there. Eager PyTorch
# runs y = gelu(x + b) as 2+ kernels with a full round trip of the activation through memory
# in between (drill 12). A custom op does it in one pass. The quick path is
# torch.utils.cpp_extension.load_inline: give it C++ (the declaration) and CUDA (the kernel +
# a wrapper taking torch::Tensor), and it builds a Python module (~1 min on Colab the first
# time, cached afterwards). For production: a proper extension (setup.py / CMake), register
# with TORCH_LIBRARY / torch.library.custom_op so torch.compile and torch.export can see it
# (with a "fake" shape function), and the same kernel as a TensorRT plugin or an ONNX Runtime
# custom op for deployment.
# GELU, tanh form: 0.5 v (1 + tanh(0.7978845608 (v + 0.044715 v^3)))
#
# TASK: in CUDA_SRC, the body of bias_gelu_kernel: i = global thread id; if i < n:
#   v = x[i] + b[i % cols]; y[i] = 0.5f * v * (1.f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)))
#   (the wrapper that checks the tensors and launches it is given.)
# SAY IT: "To hand a kernel to researchers I wrap it as a PyTorch custom op: load_inline while
# iterating, then a registered torch.library op so torch.compile and export keep working, and
# the same kernel as a TensorRT plugin for deployment."
import sys

import torch
from torch.utils.cpp_extension import load_inline

CPP_SRC = "torch::Tensor bias_gelu(torch::Tensor x, torch::Tensor b);"

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

__global__ void bias_gelu_kernel(const float* x, const float* b, float* y, int n, int cols) {
    // SOLUTION BEGIN
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i] + b[i % cols];
        y[i] = 0.5f * v * (1.f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
    }
    // SOLUTION END stub:
}

torch::Tensor bias_gelu(torch::Tensor x, torch::Tensor b) {
    TORCH_CHECK(x.is_cuda() && b.is_cuda(), "tensors must be on the GPU");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32 && b.scalar_type() == torch::kFloat32, "float32 only");
    TORCH_CHECK(x.dim() == 2 && b.dim() == 1 && b.size(0) == x.size(1), "x [rows, cols], b [cols]");
    x = x.contiguous();
    b = b.contiguous();
    auto y = torch::empty_like(x);
    int n = x.numel(), cols = x.size(1);
    bias_gelu_kernel<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), b.data_ptr<float>(), y.data_ptr<float>(), n, cols);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
"""

fails = total = 0


def check(cond, msg):
    global fails, total
    total += 1
    if not cond:
        fails += 1
        print(f"  FAIL: {msg}")


def time_ms(f, reps=100):
    f()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        f()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / reps


def main():
    if not torch.cuda.is_available():
        print("25_torch_custom_op: SKIPPED (no GPU)")
        return 0
    print("  building the extension (first time ~1 min)...", flush=True)
    mod = load_inline(name="bias_gelu_ext", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                      functions=["bias_gelu"], extra_cuda_cflags=["-O3"], verbose=False)
    ref_fn = lambda x, b: torch.nn.functional.gelu(x + b, approximate="tanh")

    torch.manual_seed(0)
    for rows, cols in [(3, 5), (1024, 4096)]:
        x = torch.randn(rows, cols, device="cuda")
        b = torch.randn(cols, device="cuda")
        y = mod.bias_gelu(x, b)
        check(torch.allclose(y, ref_fn(x, b), atol=1e-5, rtol=1e-5), f"{rows} x {cols}: matches F.gelu(x + b, tanh)")
    x = torch.randn(4096, 4096, device="cuda")
    b = torch.randn(4096, device="cuda")
    t_eager = time_ms(lambda: ref_fn(x, b))
    t_fused = time_ms(lambda: mod.bias_gelu(x, b))
    print(f"  4096 x 4096: eager (add, gelu) {t_eager:.3f} ms, fused custom op {t_fused:.3f} ms")
    print(f"25_torch_custom_op: {'all %d checks passed' % total if not fails else '%d of %d checks FAILED' % (fails, total)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
