# 33 torch.fx (1/3): fuse Conv + BN on the traced graph, using node.users for the safety check
# ---------------------------------------------------------------------------
# WHY: Drill 32 on a real PyTorch model. torch.fx.symbolic_trace(model) turns forward() into a
# GraphModule: nodes with op in {placeholder, call_module, call_function, call_method, get_attr,
# output}, which you can edit and recompile() back into Python. The module tree alone can't tell
# you that a conv's output also feeds a skip connection; the fx graph can: node.users.
# For a BatchNorm2d node whose input is a Conv2d node with exactly ONE user:
#     fused = fuse_conv_bn_eval(conv_module, bn_module)     (drill 31's math, done by PyTorch)
#     put `fused` where the conv module was (setattr on its parent; the target is e.g. "block.conv")
#     bn_node.replace_all_uses_with(conv_node); graph.erase_node(bn_node)
# then gm.delete_all_unused_submodules(); gm.graph.lint(); gm.recompile().
# The model must be in eval mode: folding uses the RUNNING statistics, not batch statistics.
# Test model: stem conv+bn (fuse), block.conv+block.bn (fuse, nested path), side conv whose output
# is used twice (must not fuse).
#
# TASK: fuse_conv_bn_fx(model) -> GraphModule as above (set_module(gm, target, module) is given).
# SAY IT: "I rewrite models with torch.fx before export: trace, find BatchNorm nodes fed by a conv
# with a single user, fold them, recompile, and check the outputs numerically against the
# original. fx shows data flow, which the module tree doesn't, so the single-user check is
# one line."
import sys

from drillcheck import run_tests, skipped

try:
    import torch
    import torch.fx as fx
    from torch import nn
    from torch.nn.utils.fusion import fuse_conv_bn_eval
except ImportError:
    sys.exit(skipped("33_fx_fuse_conv_bn", "needs torch"))


def set_module(gm, target: str, module):
    parent, _, name = target.rpartition(".")
    setattr(gm.get_submodule(parent) if parent else gm, name, module)


def fuse_conv_bn_fx(model):
    # SOLUTION BEGIN
    model.eval()
    gm = fx.symbolic_trace(model)
    modules = dict(gm.named_modules())
    for node in list(gm.graph.nodes):
        if node.op != "call_module" or not isinstance(modules.get(node.target), nn.BatchNorm2d):
            continue
        prev = node.args[0]
        if (not isinstance(prev, fx.Node) or prev.op != "call_module"
                or not isinstance(modules.get(prev.target), nn.Conv2d) or len(prev.users) != 1):
            continue
        fused = fuse_conv_bn_eval(modules[prev.target], modules[node.target])
        set_module(gm, prev.target, fused)
        modules[prev.target] = fused
        node.replace_all_uses_with(prev)
        gm.graph.erase_node(node)
    gm.delete_all_unused_submodules()
    gm.graph.lint()
    gm.recompile()
    return gm
    # SOLUTION END stub: return fx.symbolic_trace(model)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(8, 8, 3, padding=1)
        self.bn = nn.BatchNorm2d(8)

    def forward(self, x):
        return torch.relu(self.bn(self.conv(x)))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 8, 3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(8)
        self.block = Block()
        self.side = nn.Conv2d(8, 8, 1)
        self.side_bn = nn.BatchNorm2d(8)

    def forward(self, x):
        x = torch.relu(self.stem_bn(self.stem(x)))
        x = self.block(x)
        s = self.side(x)
        return self.side_bn(s) + s  # side's output has two users: must not fuse


def randomize_bn(model):
    g = torch.Generator().manual_seed(0)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.running_mean.copy_(torch.randn(m.num_features, generator=g))
            m.running_var.copy_(torch.rand(m.num_features, generator=g) + 0.5)
            m.weight.data.copy_(torch.rand(m.num_features, generator=g) + 0.5)
            m.bias.data.copy_(torch.randn(m.num_features, generator=g))


def test_fuse_conv_bn():
    torch.manual_seed(0)
    net = Net()
    randomize_bn(net)
    net.eval()
    x = torch.randn(2, 3, 16, 16)
    want = net(x)
    gm = fuse_conv_bn_fx(net)
    bns = [n for n, m in gm.named_modules() if isinstance(m, nn.BatchNorm2d)]
    assert bns == ["side_bn"], f"stem_bn and block.bn fold; side_bn must stay (two users); left {bns}"
    with torch.no_grad():
        assert torch.allclose(gm(x), want, atol=1e-4), "fused graph must compute the same output"


def test_fuse_uses_running_stats():
    torch.manual_seed(1)
    net = Net()
    randomize_bn(net)
    net.train()  # the function must put the model in eval mode itself
    x = torch.randn(2, 3, 8, 8)
    gm = fuse_conv_bn_fx(net)
    net.eval()
    with torch.no_grad():
        assert torch.allclose(gm(x), net(x), atol=1e-4)


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "33_fx_fuse_conv_bn"))
