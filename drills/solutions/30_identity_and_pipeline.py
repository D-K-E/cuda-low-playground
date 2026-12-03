# 30 Graph passes (4/4): bypass Identity nodes, then run the passes in the right order
# ---------------------------------------------------------------------------
# WHY: An Identity node copies a tensor and does nothing else, but it breaks pattern matching:
# Conv -> Identity -> BN is not "Conv -> BN" to a fuser (drill 32). Bypass it: consumers read
# the Identity's input instead, and the node goes. Keep an Identity that produces a graph
# OUTPUT: the output name must still be produced by something.
# The pipeline order matters:
#     fold_constants  -> turns weight arithmetic into weights (may orphan nodes)
#     remove_identities -> exposes the real producer-consumer pairs
#     eliminate_dead_nodes -> drops what the first two orphaned
#     toposort        -> a clean, stable order for the next stage (fusion, codegen)
# ONNX Runtime's "basic" level, onnx-simplifier, TVM and XLA all start with this cleanup; the
# fusions only match after the noise is gone. (Drills 27-29's passes are given below.)
#
# TASK:
#   remove_identities(g) -> Graph, on a copy: for each Identity n whose output is not a graph output:
#     src, dst = n.inputs[0], n.outputs[0]; remove n; in every remaining node, replace input dst by src.
#   optimize(g): g = eliminate_dead_nodes(remove_identities(fold_constants(g))); g.nodes = toposort(g); return g.
# SAY IT: "I clean exported graphs before handing them to TensorRT: constant folding, removing
# identities, dead-node elimination, then a stable topological order. The order matters, because
# each pass exposes work for the next, and the fusion patterns only match on the cleaned graph."
import sys

import numpy as np

import ir
from drillcheck import run_tests
from ir import Graph, Node, run_node


# Given: drills 27-29.
def toposort(g: Graph) -> list:
    avail = set(g.inputs) | set(g.initializers)
    pending, order = list(g.nodes), []
    while pending:
        for n in pending:
            if all(t in avail for t in n.inputs):
                break
        else:
            raise ValueError("graph has a cycle")
        order.append(n)
        avail.update(n.outputs)
        pending.remove(n)
    return order


def eliminate_dead_nodes(g: Graph) -> Graph:
    g = g.copy()
    prod = g.producers()
    needed, live, stack = set(), set(), list(g.outputs)
    while stack:
        t = stack.pop()
        if t in needed:
            continue
        needed.add(t)
        n = prod.get(t)
        if n is not None and n.name not in live:
            live.add(n.name)
            stack.extend(n.inputs)
    g.nodes = [n for n in g.nodes if n.name in live]
    g.initializers = {k: v for k, v in g.initializers.items() if k in needed}
    return g


def fold_constants(g: Graph) -> Graph:
    g = g.copy()
    outs, ins = set(g.outputs), set(g.inputs)
    changed = True
    while changed:
        changed = False
        for n in list(g.nodes):
            if (n.inputs and all(t in g.initializers and t not in ins for t in n.inputs)
                    and not set(n.outputs) & outs):
                for t, v in zip(n.outputs, run_node(n, [g.initializers[t] for t in n.inputs])):
                    g.initializers[t] = v
                g.nodes.remove(n)
                changed = True
    return g


def remove_identities(g: Graph) -> Graph:
    # SOLUTION BEGIN
    g = g.copy()
    outs = set(g.outputs)
    for n in list(g.nodes):
        if n.op == "Identity" and n.outputs[0] not in outs:
            src, dst = n.inputs[0], n.outputs[0]
            g.nodes.remove(n)
            for m in g.nodes:
                m.inputs = [src if t == dst else t for t in m.inputs]
    return g
    # SOLUTION END stub: return g.copy()


def optimize(g: Graph) -> Graph:
    # SOLUTION BEGIN
    g = eliminate_dead_nodes(remove_identities(fold_constants(g)))
    g.nodes = toposort(g)
    return g
    # SOLUTION END stub: return g.copy()


def sample():
    rng = np.random.default_rng(0)
    nodes = [
        Node("r", "Relu", ["hs"], ["y"]),
        Node("s", "Mul", ["h_id", "k6"], ["hs"]),
        Node("id1", "Identity", ["h"], ["h_id"]),
        Node("mm", "MatMul", ["x", "Wt"], ["h"]),
        Node("t", "Transpose", ["W"], ["Wt"], {"perm": [1, 0]}),
        Node("k", "Mul", ["c1", "c2"], ["k6"]),
        Node("dead2", "Relu", ["d1"], ["d2"]),
        Node("dead1", "MatMul", ["x", "Wd"], ["d1"]),
    ]
    inits = {"W": rng.normal(size=(5, 3)), "c1": np.array(2.0), "c2": np.array(3.0),
             "Wd": rng.normal(size=(3, 2)), "unused": np.zeros(4)}
    return Graph(nodes, ["x"], ["y"], inits), {"x": rng.normal(size=(4, 3))}


def names(nodes):
    return [n.name for n in nodes]


def test_remove_identities():
    g, feeds = sample()
    r = remove_identities(g)
    assert "id1" not in names(r.nodes), f"left {names(r.nodes)}"
    s = next(n for n in r.nodes if n.name == "s")
    assert s.inputs == ["h", "k6"], f"consumers read the Identity's input; got {s.inputs}"
    assert next(n for n in g.nodes if n.name == "s").inputs == ["h_id", "k6"], "input graph unchanged"
    assert np.allclose(ir.run(r, feeds)["y"], ir.run(g, feeds)["y"])


def test_output_identity_stays():
    keep = Graph([Node("m", "Relu", ["x"], ["h"]), Node("o", "Identity", ["h"], ["y"])], ["x"], ["y"])
    assert names(remove_identities(keep).nodes) == ["m", "o"], "the output's Identity stays"


def test_optimize():
    g, feeds = sample()
    o = optimize(g)
    assert names(o.nodes) == ["mm", "s", "r"], f"got {names(o.nodes)}"
    assert sorted(o.initializers) == ["Wt", "k6"], f"got {sorted(o.initializers)}"
    ir.validate(o)
    assert np.allclose(ir.run(o, feeds)["y"], ir.run(g, feeds)["y"])


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "30_identity_and_pipeline"))
