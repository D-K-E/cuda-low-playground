# 29 Graph passes (3/4): constant folding to a fixpoint
# ---------------------------------------------------------------------------
# WHY: A node whose inputs are all constants computes the same value on every inference: compute
# it once at compile time and store the result as a new initializer. Exports are full of these:
# weight transposes, scale arithmetic, shape computations. Folding one node can make the next
# one foldable, so repeat until nothing changes (a fixpoint). Two rules: a node that reads a
# graph input is never constant; don't fold a node that produces a graph output (the output
# must still be produced by a node). Risk: folding a broadcast can create a HUGE constant, so
# real folders (onnx-simplifier, ORT, TVM FoldConstant) have size limits.
# Trace on the chain test: a, b constants; n1 = a + b; n2 = ab * ab; n3 = x + ab2
#     pass 1: n2 not ready (ab is not a constant yet), n1 folds -> ab = [4, 6]
#     pass 2: n2 folds -> ab2 = [16, 36];  n3 reads the input x: stays.  pass 3: no change.
#
# TASK: fold_constants(g) -> Graph, on a copy: outs, ins = set(g.outputs), set(g.inputs);
#   repeat while something changed: for n in list(g.nodes):
#     if n.inputs and every input is in g.initializers and not in ins, and no output is in outs:
#       for t, v in zip(n.outputs, run_node(n, [g.initializers[t] for t in n.inputs])): g.initializers[t] = v
#       remove n; changed = True.
# SAY IT: "Constant folding evaluates nodes whose inputs are all constants at compile time and
# stores the results as weights, repeated to a fixpoint because each fold can enable the next.
# It removes the shape and transpose noise that exporters leave, but I watch that it doesn't
# blow a broadcast up into a huge constant."
import sys

import numpy as np

import ir
from drillcheck import run_tests
from ir import Graph, Node, run_node


def fold_constants(g: Graph) -> Graph:
    # SOLUTION BEGIN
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


def test_fold_constants():
    g, feeds = sample()
    f = fold_constants(g)
    assert "t" not in names(f.nodes) and "k" not in names(f.nodes), f"left {names(f.nodes)}"
    assert "Wt" in f.initializers and "k6" in f.initializers
    assert np.allclose(f.initializers["k6"], 6.0)
    assert "mm" in names(f.nodes), "mm reads the graph input x: not constant"
    assert np.allclose(ir.run(f, feeds)["y"], ir.run(g, feeds)["y"])
    assert len(g.nodes) == 8, "don't modify the input graph"


def test_fold_chains_to_fixpoint():
    inits = {"a": np.array([1.0, 2.0]), "b": np.array([3.0, 4.0])}
    nodes = [Node("n2", "Mul", ["ab", "ab"], ["ab2"]), Node("n1", "Add", ["a", "b"], ["ab"]),
             Node("n3", "Add", ["x", "ab2"], ["y"])]
    f = fold_constants(Graph(nodes, ["x"], ["y"], inits))
    assert names(f.nodes) == ["n3"], f"n1 then n2 should fold; left {names(f.nodes)}"
    assert np.allclose(f.initializers["ab2"], [16.0, 36.0])


def test_fold_keeps_graph_output_producer():
    g = Graph([Node("c", "Add", ["a", "a"], ["y"])], [], ["y"], {"a": np.array(1.0)})
    assert names(fold_constants(g).nodes) == ["c"]


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "29_constant_folding"))
