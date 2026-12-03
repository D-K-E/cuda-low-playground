# 32 Pattern fusion on a graph: Conv -> BN and Conv -> ReLU, only when the conv has ONE consumer
# ---------------------------------------------------------------------------
# WHY: A fuser walks the graph looking for producer -> consumer patterns and replaces each pair
# with one node: Conv -> BatchNormalization becomes a Conv with folded weights (drill 31), and
# Conv -> Relu becomes a ConvRelu node, one kernel whose epilogue clamps while the tile is in
# registers (drill 12's idea). The CONDITION is the important part:
#     the conv's output is read by exactly one node, and it is not a graph output.
# If a skip connection also reads the conv's output (ResNet), fusing the ReLU in would change what
# the skip sees. TensorRT, ONNX Runtime, torch.fx's fuse_modules and TVM's FuseOps all check this.
# Test graph: c1 -> bn1 -> r1 (fuse both), c2 -> bn2 -> r2 (fuse both), and c3 whose output is read
# by r3 AND by add (must stay a plain Conv).
#
# TASK (fold_bn and single_consumer are given):
#   fuse_conv_bn(g), on a copy: for every Conv whose single consumer is a BatchNormalization and
#     whose weight/bias and the BN's 4 parameters are initializers: fold; store the new
#     initializers as "<conv name>_w" and "<conv name>_b"; conv.inputs = [x, name_w, name_b];
#     conv.outputs = [the BN's output]; remove the BN node.
#   fuse_conv_relu(g), on a copy: for every Conv whose single consumer is a Relu:
#     conv.op = "ConvRelu"; conv.outputs = [the Relu's output]; remove the Relu.
#   fuse_all(g) = fuse_conv_relu(fuse_conv_bn(g)).
# SAY IT: "Fusion is pattern matching on the graph plus a safety condition: the producer's output
# must have exactly one consumer and not be a graph output, otherwise someone else still needs the
# unfused value. Conv plus BN folds into weights; Conv plus ReLU becomes one kernel with the
# ReLU in the epilogue."
import sys

import numpy as np

import ir
from drillcheck import run_tests
from ir import Graph, Node


# Given: drill 31, and the single-consumer test.
def fold_bn(w, b, gamma, beta, mean, var, eps=1e-5):
    s = np.asarray(gamma) / np.sqrt(np.asarray(var) + eps)
    w2 = np.asarray(w) * s[:, None, None, None]
    b0 = np.zeros(len(s)) if b is None else np.asarray(b)
    return w2, (b0 - mean) * s + beta


def single_consumer(g: Graph, tensor: str):
    """The only node that reads `tensor`, or None (several readers, none, or a graph output)."""
    users = g.consumers().get(tensor, [])
    return users[0] if len(users) == 1 and tensor not in g.outputs else None


def fuse_conv_bn(g: Graph) -> Graph:
    # SOLUTION BEGIN
    g = g.copy()
    for conv in [n for n in g.nodes if n.op == "Conv"]:
        bn = single_consumer(g, conv.outputs[0])
        if bn is None or bn.op != "BatchNormalization":
            continue
        params = conv.inputs[1:] + bn.inputs[1:]
        if not all(p in g.initializers for p in params):
            continue
        w = g.initializers[conv.inputs[1]]
        b = g.initializers[conv.inputs[2]] if len(conv.inputs) > 2 else None
        gamma, beta, mean, var = (g.initializers[p] for p in bn.inputs[1:])
        w2, b2 = fold_bn(w, b, gamma, beta, mean, var, bn.attrs.get("eps", 1e-5))
        g.initializers[conv.name + "_w"] = w2
        g.initializers[conv.name + "_b"] = b2
        conv.inputs = [conv.inputs[0], conv.name + "_w", conv.name + "_b"]
        conv.outputs = [bn.outputs[0]]
        g.nodes.remove(bn)
    return g
    # SOLUTION END stub: return g.copy()


def fuse_conv_relu(g: Graph) -> Graph:
    # SOLUTION BEGIN
    g = g.copy()
    for conv in [n for n in g.nodes if n.op == "Conv"]:
        relu = single_consumer(g, conv.outputs[0])
        if relu is None or relu.op != "Relu":
            continue
        conv.op = "ConvRelu"
        conv.outputs = [relu.outputs[0]]
        g.nodes.remove(relu)
    return g
    # SOLUTION END stub: return g.copy()


def fuse_all(g: Graph) -> Graph:
    # SOLUTION BEGIN
    return fuse_conv_relu(fuse_conv_bn(g))
    # SOLUTION END stub: return g.copy()


def bn_params(rng, c, prefix):
    return {f"{prefix}_g": rng.uniform(0.5, 2.0, c), f"{prefix}_be": rng.normal(size=c),
            f"{prefix}_m": rng.normal(size=c), f"{prefix}_v": rng.uniform(0.1, 3.0, c)}


def sample():
    rng = np.random.default_rng(0)
    inits = {"w1": rng.normal(size=(4, 3, 3, 3)), "b1": rng.normal(size=4),
             "w2": rng.normal(size=(6, 4, 3, 3)),
             "w3": rng.normal(size=(4, 4, 3, 3)), "b3": rng.normal(size=4)}
    inits.update(bn_params(rng, 4, "bn1"))
    inits.update(bn_params(rng, 6, "bn2"))
    bn = lambda p: [f"{p}_g", f"{p}_be", f"{p}_m", f"{p}_v"]
    nodes = [
        Node("c1", "Conv", ["x", "w1", "b1"], ["a1"], {"pad": 1}),
        Node("bn1", "BatchNormalization", ["a1"] + bn("bn1"), ["a2"], {"eps": 1e-3}),
        Node("r1", "Relu", ["a2"], ["a3"]),
        Node("c2", "Conv", ["a3", "w2"], ["b1t"], {"stride": 2, "pad": 1}),
        Node("bn2", "BatchNormalization", ["b1t"] + bn("bn2"), ["b2"]),
        Node("r2", "Relu", ["b2"], ["y"]),
        Node("c3", "Conv", ["a3", "w3", "b3"], ["c1o"], {"pad": 1}),   # output read twice
        Node("r3", "Relu", ["c1o"], ["c2o"]),
        Node("add", "Add", ["c2o", "c1o"], ["z"]),
    ]
    return Graph(nodes, ["x"], ["y", "z"], inits), {"x": rng.normal(size=(2, 3, 8, 8))}


def same(g1, g2, feeds):
    o1, o2 = ir.run(g1, feeds), ir.run(g2, feeds)
    return all(np.allclose(o1[k], o2[k], atol=1e-9) for k in o1)


def test_fuse_conv_bn():
    g, feeds = sample()
    f = fuse_conv_bn(g)
    assert f.count("BatchNormalization") == 0 and f.count("Conv") == 3, "both BNs fold"
    c1 = next(n for n in f.nodes if n.name == "c1")
    assert c1.inputs == ["x", "c1_w", "c1_b"] and c1.outputs == ["a2"], f"got {c1.inputs} -> {c1.outputs}"
    c2 = next(n for n in f.nodes if n.name == "c2")
    assert c2.inputs == ["a3", "c2_w", "c2_b"] and c2.attrs == {"stride": 2, "pad": 1}
    assert same(g, f, feeds)
    assert g.count("BatchNormalization") == 2, "don't modify the input graph"


def test_fuse_conv_relu_respects_other_consumers():
    g, feeds = sample()
    f = fuse_conv_relu(g)
    ops = {n.name: n.op for n in f.nodes}
    assert ops["c3"] == "Conv" and "r3" in ops, "c3's output is also read by Add: fusing would change it"
    assert ops["c1"] == "Conv", "c1 feeds BN, not Relu"
    assert same(g, f, feeds)


def test_fuse_all():
    g, feeds = sample()
    f = fuse_all(g)
    got = sorted((n.name, n.op) for n in f.nodes)
    assert got == [("add", "Add"), ("c1", "ConvRelu"), ("c2", "ConvRelu"), ("c3", "Conv"), ("r3", "Relu")], \
        f"got {got}"
    assert same(g, f, feeds)
    ir.validate(f)


def test_no_fusion_when_conv_output_is_a_graph_output():
    g, feeds = sample()
    g.outputs = ["y", "z", "a1"]
    f = fuse_conv_bn(g)
    assert any(n.name == "bn1" for n in f.nodes), "a1 is a graph output: keep c1 and bn1 separate"
    assert not any(n.name == "bn2" for n in f.nodes)
    assert same(g, f, feeds)


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "32_pattern_fusion"))
