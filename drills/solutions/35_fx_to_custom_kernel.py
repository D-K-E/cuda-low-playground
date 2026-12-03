# 35 torch.fx (3/3): find "add bias -> GELU" in a real model and swap in YOUR CUDA kernel
# ---------------------------------------------------------------------------
# WHY: This is the whole path from a researcher's model to a fused kernel, end to end:
#   drill 25's kernel (bias + tanh-GELU in one pass, built with load_inline, given below)
#   + drill 33/34's fx surgery = the model now calls your kernel, with no change to its code.
# Eager PyTorch runs  a = linear(x) + b ; F.gelu(a, approximate="tanh")  as two elementwise
# kernels with `a` written to memory and read back. In the traced graph that is:
#     add  = call_function operator.add (linear_out, get_attr b)
#     gelu = call_function F.gelu (add) with kwargs {"approximate": "tanh"}
# Match it, check the safety condition (the add has exactly ONE user: the GELU), then:
#     with gm.graph.inserting_before(gelu): new = gm.graph.call_function(fused_bias_gelu, (x_node, b_node))
#     gelu.replace_all_uses_with(new); erase gelu, then erase add
# In the test model the second add (p) is also read by a mean, so it must stay unfused.
# Production version of the same idea: register the kernel with torch.library (so torch.compile
# and torch.export see it), or a TensorRT plugin, and let a compiler pass do the matching.
#
# TASK: fuse_bias_gelu(gm) -> int, in place, returns how many patterns it rewrote:
#   for gelu in list(gm.graph.nodes): gelu.op == "call_function", gelu.target is F.gelu,
#     gelu.kwargs.get("approximate") == "tanh"; add = gelu.args[0] is a call_function node with
#     target operator.add or torch.add, len(add.users) == 1, and add.args[1] is a get_attr node;
#   rewrite as above; finally gm.graph.lint(); gm.recompile().
# SAY IT: "I wrote a fused bias-plus-GELU kernel and a torch.fx pass that finds the add-then-GELU
# pattern in the traced model, checks the add has no other user, and replaces both nodes with one
# call to my kernel. The model code doesn't change, and I verify outputs and time both versions."
import operator
import sys

from drillcheck import run_tests, skipped

try:
    import torch
    import torch.fx as fx
    import torch.nn.functional as F
    from torch import nn
    from torch.utils.cpp_extension import load_inline
except ImportError:
    sys.exit(skipped("35_fx_to_custom_kernel", "needs torch"))

CPP_SRC = "torch::Tensor bias_gelu(torch::Tensor x, torch::Tensor b);"
CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void bias_gelu_kernel(const float* x, const float* b, float* y, int n, int cols) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i] + b[i % cols];
        y[i] = 0.5f * v * (1.f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
    }
}
torch::Tensor bias_gelu(torch::Tensor x, torch::Tensor b) {
    TORCH_CHECK(x.is_cuda() && b.is_cuda() && x.dim() == 2 && b.size(0) == x.size(1), "bad args");
    auto y = torch::empty_like(x);
    int n = x.numel(), cols = x.size(1);
    bias_gelu_kernel<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        x.data_ptr<float>(), b.data_ptr<float>(), y.data_ptr<float>(), n, cols);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
"""
EXT = None  # built once in main()


def fused_bias_gelu(x, b):
    """Given: calls the CUDA kernel on any [..., cols] tensor."""
    y = EXT.bias_gelu(x.reshape(-1, x.shape[-1]).contiguous(), b.contiguous())
    return y.reshape(x.shape)


def fuse_bias_gelu(gm) -> int:
    # SOLUTION BEGIN
    count = 0
    for gelu in list(gm.graph.nodes):
        if not (gelu.op == "call_function" and gelu.target is F.gelu
                and gelu.kwargs.get("approximate") == "tanh"):
            continue
        add = gelu.args[0]
        if not (isinstance(add, fx.Node) and add.op == "call_function"
                and add.target in (operator.add, torch.add) and len(add.users) == 1
                and isinstance(add.args[1], fx.Node) and add.args[1].op == "get_attr"):
            continue
        with gm.graph.inserting_before(gelu):
            new = gm.graph.call_function(fused_bias_gelu, (add.args[0], add.args[1]))
        gelu.replace_all_uses_with(new)
        gm.graph.erase_node(gelu)
        gm.graph.erase_node(add)
        count += 1
    gm.graph.lint()
    gm.recompile()
    return count
    # SOLUTION END stub: return 0


class Head(nn.Module):
    def __init__(self, d=1024, h=4096):
        super().__init__()
        self.l1 = nn.Linear(d, h, bias=False)
        self.b1 = nn.Parameter(0.1 * torch.randn(h))
        self.l2 = nn.Linear(h, d, bias=False)
        self.b2 = nn.Parameter(0.1 * torch.randn(d))
        self.out = nn.Linear(d, 16)

    def forward(self, x):
        a = F.gelu(self.l1(x) + self.b1, approximate="tanh")  # fusable
        p = self.l2(a) + self.b2                              # p has two users: not fusable
        g = F.gelu(p, approximate="tanh")
        return self.out(g) + p.mean(-1, keepdim=True)


def time_ms(f, reps=50):
    f()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        f()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / reps


def test_rewrite_and_outputs():
    torch.manual_seed(0)
    model = Head().cuda().eval()
    gm = fx.symbolic_trace(model)
    n = fuse_bias_gelu(gm)
    assert n == 1, f"exactly one add -> gelu is safe to fuse (the second add is read twice); rewrote {n}"
    targets = [nd.target for nd in gm.graph.nodes if nd.op == "call_function"]
    assert targets.count(fused_bias_gelu) == 1 and targets.count(F.gelu) == 1, f"got {targets}"
    x = torch.randn(64, 1024, device="cuda")
    with torch.no_grad():
        want, got = model(x), gm(x)
        assert torch.allclose(got, want, atol=1e-4, rtol=1e-4), f"max diff {(got - want).abs().max():.2e}"
        t_eager, t_fused = time_ms(lambda: model(x)), time_ms(lambda: gm(x))
    print(f"  batch 64, 1024 -> 4096 -> 1024: eager {t_eager:.3f} ms, with the fused kernel {t_fused:.3f} ms")


def main():
    global EXT
    if not torch.cuda.is_available():
        return skipped("35_fx_to_custom_kernel", "no GPU")
    print("  building the extension (first time ~1 min)...", flush=True)
    EXT = load_inline(name="bias_gelu_ext35", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                      functions=["bias_gelu"], extra_cuda_cflags=["-O3"], verbose=False)
    return run_tests(globals(), "35_fx_to_custom_kernel")


if __name__ == "__main__":
    sys.exit(main())
