# 28 Graph passes (2/4): dead-node elimination, walking backwards from the outputs
# ---------------------------------------------------------------------------
# WHY: Exported graphs carry nodes nothing needs: training-only branches, debug heads, the
# leftovers of earlier rewrites. Dead-node elimination (DCE) keeps exactly what the outputs
# depend on: start a stack with the graph outputs, pop a tensor, find its producer, mark the
# producer live and push its inputs. Every node never marked is dead; so is every initializer
# no live node reads (that shrinks the file too). Graph inputs stay as they are. Run it after
# every rewrite: fusion (drill 32) and folding (29) leave orphans behind.
# Trace on the test graph, from output y:
#     y <- r <- hs <- s <- (h_id <- id1 <- h <- mm <- (x, Wt <- t <- W)), (k6 <- k <- c1, c2)
#     never reached: dead1, dead2 (and their weight Wd), the initializer "unused"
#
# TASK: eliminate_dead_nodes(g) -> Graph, on a copy (g = g.copy()):
#   prod = g.producers(); needed, live = set(), set(); stack = list(g.outputs);
#   while stack: t = pop; skip if in needed; needed.add(t); n = prod.get(t);
#                if n and n.name not in live: live.add(n.name); stack.extend(n.inputs)
#   g.nodes = [live nodes, in their original order]; g.initializers = {k: v if k in needed}.
# SAY IT: "Dead-node elimination walks backwards from the graph outputs and keeps only the
# producers it reaches, then drops initializers nothing live reads. I run it after every
# rewrite, because folding and fusion leave orphaned nodes and weights behind."
import sys

import numpy as np

import ir
from drillcheck import run_tests
from ir import Graph, Node


def eliminate_dead_nodes(g: Graph) -> Graph:
    # SOLUTION BEGIN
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


def test_dce():
    g, feeds = sample()
    d = eliminate_dead_nodes(g)
    assert sorted(names(d.nodes)) == ["id1", "k", "mm", "r", "s", "t"], f"got {sorted(names(d.nodes))}"
    assert sorted(d.initializers) == ["W", "c1", "c2"], f"got {sorted(d.initializers)}: drop unread initializers"
    assert len(g.nodes) == 8 and "unused" in g.initializers, "don't modify the input graph"
    assert np.allclose(ir.run(d, feeds)["y"], ir.run(g, feeds)["y"])


def test_keeps_node_order():
    g, _ = sample()
    assert names(eliminate_dead_nodes(g).nodes) == ["r", "s", "id1", "mm", "t", "k"], "filter, don't reorder"


def test_second_output_keeps_its_branch():
    g, feeds = sample()
    g.outputs = ["y", "d2"]
    d = eliminate_dead_nodes(g)
    assert "dead1" in names(d.nodes) and "Wd" in d.initializers, "d2 is now an output: its branch is live"


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "28_dead_node_elimination"))
