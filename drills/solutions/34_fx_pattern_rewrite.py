# 34 torch.fx (2/3): rewrite a subgraph pattern, swap an op the backend doesn't support
# ---------------------------------------------------------------------------
# WHY: Two everyday graph rewrites before export:
#   1. PATTERN -> REPLACEMENT. x * sigmoid(x) is SiLU written out by hand: two kernels and an
#      intermediate tensor, or one fused SiLU kernel if the backend recognises it. fx's
#      subgraph_rewriter.replace_pattern(gm, pattern, replacement) traces both functions and
#      replaces every match:
#          def pattern(x):     return x * torch.sigmoid(x)
#          def replacement(x): return torch.nn.functional.silu(x)
#   2. OP SWAP. A call_function node's target is just a Python callable: point it at an
#      equivalent the accelerator supports (exact GELU -> tanh GELU, SiLU -> hard-swish).
#      for node in gm.graph.nodes: if node.op == "call_function" and node.target in mapping:
#          node.target = mapping[node.target]
# Always recompile() and check numerically against the original (the tanh GELU is an
# approximation: close, not identical). Limits: symbolic tracing can't follow data-dependent
# control flow (if x.sum() > 0); torch.export is the stricter, newer path.
#
# TASK: replace_silu(model) -> GraphModule (trace, replace_pattern as above, recompile);
#       swap_functions(model, mapping) -> GraphModule (trace, retarget call_function nodes, recompile).
# SAY IT: "With torch.fx I replace hand-written patterns like x times sigmoid x by the fused op
# the backend knows, and swap ops the accelerator lacks for supported equivalents, then verify the
# outputs numerically. It is graph surgery at the PyTorch level, before ONNX export."
import math
import sys

from drillcheck import run_tests, skipped

try:
    import torch
    import torch.fx as fx
    import torch.nn.functional as F
    from torch import nn
except ImportError:
    sys.exit(skipped("34_fx_pattern_rewrite", "needs torch"))


def replace_silu(model):
    # SOLUTION BEGIN
    gm = fx.symbolic_trace(model)

    def pattern(x):
        return x * torch.sigmoid(x)

    def replacement(x):
        return torch.nn.functional.silu(x)

    fx.subgraph_rewriter.replace_pattern(gm, pattern, replacement)
    gm.recompile()
    return gm
    # SOLUTION END stub: return fx.symbolic_trace(model)


def swap_functions(model, mapping: dict):
    # SOLUTION BEGIN
    gm = fx.symbolic_trace(model)
    for node in gm.graph.nodes:
        if node.op == "call_function" and node.target in mapping:
            node.target = mapping[node.target]
    gm.recompile()
    return gm
    # SOLUTION END stub: return fx.symbolic_trace(model)


class Swishy(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(6, 6)

    def forward(self, x):
        y = self.lin(x)
        y = y * torch.sigmoid(y)
        return y * torch.sigmoid(y) + 1.0


def test_replace_silu():
    torch.manual_seed(0)
    m = Swishy()
    x = torch.randn(4, 6)
    want = m(x)
    gm = replace_silu(m)
    targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
    assert torch.sigmoid not in targets, f"sigmoid left in the graph: {targets}"
    assert targets.count(F.silu) == 2, f"expected two silu calls, got {targets}"
    assert torch.allclose(gm(x), want, atol=1e-6)


def gelu_tanh(x):
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


class Gelus(nn.Module):
    def forward(self, x):
        return F.gelu(x) + F.gelu(2 * x)


def test_swap_functions():
    m = Gelus()
    x = torch.linspace(-3, 3, 50)
    gm = swap_functions(m, {F.gelu: gelu_tanh})
    targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
    assert F.gelu not in targets and targets.count(gelu_tanh) == 2, f"got {targets}"
    assert torch.allclose(gm(x), gelu_tanh(x) + gelu_tanh(2 * x))
    assert torch.allclose(gm(x), m(x), atol=1e-2), "the tanh form is a close approximation"


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "34_fx_pattern_rewrite"))
