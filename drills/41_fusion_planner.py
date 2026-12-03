# 41 Operator fusion planner (TVM FuseOps style): which ops can share one kernel?
# ---------------------------------------------------------------------------
# WHY: Drill 32 fused fixed patterns. A compiler generalises: classify every op by its PATTERN
# KIND and fuse along producer -> consumer edges where the kinds allow it.
#     anchor    conv2d, dense, matmul             (TVM kOutEWiseFusable: takes an elementwise epilogue)
#     injective add, mul, sub, relu, sigmoid, exp, bias_add, reshape, transpose, cast
#     reduce    sum, mean, max                    (can absorb elementwise ops that feed it)
#     opaque    nms, topk, sort, anything unknown (never fused)
# Visit nodes in order. Node v JOINS the group of a producer u when:
#   1. u is a node (not a graph input), u has exactly one consumer, and u is not a graph output;
#   2. u's group is not CLOSED;
#   3. group kind (kind of its first node) allows it:
#         anchor group:    v injective -> join
#         injective group: v injective -> join;  v reduce -> join and the group CLOSES
#         reduce / opaque groups are closed from the start
# Try v's producers in v["inputs"] order; join the first that qualifies, else start a new group.
# Trace, dense1 -> add1 -> relu1 -> dense2 -> add2 -> exp -> {sum, div}, sum -> div:
#     [dense1 add1 relu1]  (anchor + 2 injective)   [dense2 add2 exp]
#     [sum]  (exp has TWO consumers: sum can't join)   [div]  (exp multi-consumer, sum's group closed)
# This is softmax: real compilers special-case it (drill 15 fuses it into one pass).
#
# TASK: plan_fusion(graph) -> list of groups (lists of node names, in creation order). graph =
#   {"nodes": [{"name", "op", "inputs"}], "outputs": [...]}; each node produces the tensor named
#   after it. kind(op) is given.
# SAY IT: "A fusion pass classifies ops: elementwise and injective ops fuse into one loop, conv and
# dense take an elementwise epilogue, a reduction can absorb the elementwise ops that feed it, and
# opaque ops stay alone. Fusing only along single-consumer edges keeps every intermediate that
# someone else needs."
import sys

from drillcheck import run_tests

OP_KIND = {
    "conv2d": "anchor", "dense": "anchor", "matmul": "anchor",
    "add": "injective", "mul": "injective", "sub": "injective", "relu": "injective",
    "sigmoid": "injective", "exp": "injective", "bias_add": "injective",
    "reshape": "injective", "transpose": "injective", "cast": "injective",
    "sum": "reduce", "mean": "reduce", "max": "reduce",
    "nms": "opaque", "topk": "opaque", "sort": "opaque",
}


def kind(op: str) -> str:
    return OP_KIND.get(op, "opaque")


def plan_fusion(graph: dict) -> list:
    # TODO: implement (see TASK in the header)
    return [[n["name"]] for n in graph["nodes"]]


def node(name, op, *inputs):
    return {"name": name, "op": op, "inputs": list(inputs)}


def mlp_softmax():
    return {"nodes": [
        node("dense1", "dense", "x", "w1"), node("add1", "add", "dense1", "b1"),
        node("relu1", "relu", "add1"), node("dense2", "dense", "relu1", "w2"),
        node("add2", "add", "dense2", "b2"), node("exp", "exp", "add2"),
        node("sum", "sum", "exp"), node("div", "mul", "exp", "sum"),
    ], "outputs": ["div"]}


def test_mlp_softmax_groups():
    groups = plan_fusion(mlp_softmax())
    assert groups == [["dense1", "add1", "relu1"], ["dense2", "add2", "exp"], ["sum"], ["div"]], \
        f"got {groups}: exp has two consumers, so sum can't join; div's producers are a multi-consumer exp and a closed group"


def test_injective_chain_into_reduce_closes():
    g = {"nodes": [node("t", "transpose", "x"), node("m", "mul", "t", "c"), node("s", "sum", "m"),
                   node("r", "relu", "s"), node("q", "exp", "r")], "outputs": ["q"]}
    got = plan_fusion(g)
    assert got == [["t", "m", "s"], ["r", "q"]], f"got {got}"


def test_opaque_and_graph_outputs():
    g = {"nodes": [node("c", "conv2d", "x", "w"), node("a", "relu", "c"), node("n", "nms", "a"),
                   node("b", "sigmoid", "n"), node("d", "add", "b", "k"), node("e", "exp", "d")],
         "outputs": ["d", "e"]}
    got = plan_fusion(g)
    assert got == [["c", "a"], ["n"], ["b", "d"], ["e"]], f"got {got}: nms is opaque; d is a graph output"


def test_anchor_does_not_join_and_unknown_is_opaque():
    g = {"nodes": [node("r", "relu", "x"), node("c", "conv2d", "r", "w"), node("z", "custom_op", "c"),
                   node("y", "relu", "z")], "outputs": ["y"]}
    got = plan_fusion(g)
    assert got == [["r"], ["c"], ["z"], ["y"]], f"got {got}"


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "41_fusion_planner"))
