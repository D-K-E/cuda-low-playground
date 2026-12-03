# 27 Graph passes (1/4): topological sort with Kahn's algorithm
# ---------------------------------------------------------------------------
# WHY: Every compiler pass and every code generator needs producers before consumers. The model
# graph (drills 27-32 use the tiny ONNX-like IR in pylib/ir.py: Graph, Node, named tensors) can
# come out of an exporter in any order. Kahn's algorithm: graph inputs and initializers are
# available at the start; repeatedly take a node whose inputs are all available, mark its
# outputs available. Taking the FIRST ready node in the original list order makes the result
# deterministic, so graphs diff cleanly between runs. If no node is ready while some remain,
# the graph has a cycle.
# Trace on the test graph (list order r, s, id1, mm, t, k, dead2, dead1; available x, W, c1, c2, Wd):
#     t (needs W)  -> mm (x, Wt) -> id1 (h) -> k (c1, c2) -> s (h_id, k6) -> r (hs)
#     -> dead1 (x, Wd) -> dead2 (d1)
#
# TASK: toposort(g) -> list[Node]: avail = set(g.inputs) | set(g.initializers); pending = list(g.nodes);
#   while pending: n = the first node in pending with all inputs in avail (none -> raise ValueError);
#   append n, avail |= n.outputs, remove n from pending.
# SAY IT: "Passes and code generation need producers before consumers, so the first thing a
# compiler does is a topological sort. Kahn's algorithm also detects cycles, and taking the first
# ready node in list order keeps the result stable between runs."
import sys

import numpy as np

from drillcheck import run_tests
from ir import Graph, Node


def toposort(g: Graph) -> list:
    # SOLUTION BEGIN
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
    # SOLUTION END stub: return list(g.nodes)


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
    return Graph(nodes, ["x"], ["y"], inits)


def names(nodes):
    return [n.name for n in nodes]


def test_toposort_stable_order():
    got = names(toposort(sample()))
    assert got == ["t", "mm", "id1", "k", "s", "r", "dead1", "dead2"], \
        f"got {got}: take the first ready node in list order each step"


def test_toposort_detects_cycle():
    g = Graph([Node("a", "Add", ["x", "b_out"], ["a_out"]), Node("b", "Relu", ["a_out"], ["b_out"])],
              ["x"], ["b_out"])
    try:
        toposort(g)
    except ValueError:
        return
    raise AssertionError("a cycle must raise ValueError")


def test_already_sorted_graph_keeps_its_order():
    g = Graph([Node("a", "Relu", ["x"], ["a"]), Node("b", "Relu", ["a"], ["b"])], ["x"], ["b"])
    assert names(toposort(g)) == ["a", "b"]


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "27_toposort"))
