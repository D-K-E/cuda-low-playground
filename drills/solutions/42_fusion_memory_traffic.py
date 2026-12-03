# 42 Why fusion pays: count the bytes each kernel moves to and from DRAM
# ---------------------------------------------------------------------------
# WHY: An elementwise op does almost no math per byte, so its time is its memory traffic. If each
# fusion group runs as ONE kernel, a group moves:
#     reads:  each DISTINCT tensor it reads that is not produced inside the group
#             (graph inputs, weights, other groups' outputs)
#     writes: each tensor it produces that is read OUTSIDE the group or is a graph output
# Intermediates inside a group stay in registers or shared memory and cost nothing. Unfused =
# one group per node. Trace for drill 41's MLP + softmax (sizes in the test):
#     unfused  2055 bytes: every op reads and writes its whole tensor
#     fused    (x w1 b1 -> relu1) 355 + (relu1 w2 b2 -> exp) 324 + (exp -> sum) 88
#              + (exp sum -> div) 168 = 935 bytes, 2.2x less traffic
# Same accounting as drill 12 (bias + ReLU epilogue: 5 passes -> 1) and the reason drill 14 fuses
# a whole network. On a GPU: divide by bandwidth to get a time floor per kernel.
#
# TASK: memory_traffic(graph, groups, nbytes) -> int bytes, as defined above. nbytes[t] is each
#   tensor's size. Build group_of[node name] and readers[tensor] = set of groups that read it.
# SAY IT: "Elementwise ops are memory-bound, so I count bytes: each fused kernel reads its external
# inputs once and writes only what is needed outside. Fusing an MLP with its softmax here cuts the
# traffic by more than half, and the time follows the bytes."
import sys

from drillcheck import run_tests

OP_KIND = {
    "conv2d": "anchor", "dense": "anchor", "matmul": "anchor",
    "add": "injective", "mul": "injective", "sub": "injective", "relu": "injective",
    "sigmoid": "injective", "exp": "injective", "bias_add": "injective",
    "reshape": "injective", "transpose": "injective", "cast": "injective",
    "sum": "reduce", "mean": "reduce", "max": "reduce",
}


def plan_fusion(graph: dict) -> list:
    """Given: drill 41."""
    kind = lambda op: OP_KIND.get(op, "opaque")
    nodes, outputs = graph["nodes"], set(graph["outputs"])
    names = {n["name"] for n in nodes}
    n_cons: dict = {}
    for n in nodes:
        for t in n["inputs"]:
            n_cons[t] = n_cons.get(t, 0) + 1
    groups, group_of = [], {}
    for v in nodes:
        kv, joined = kind(v["op"]), False
        for u in v["inputs"]:
            if u not in names or n_cons.get(u, 0) != 1 or u in outputs or groups[group_of[u]]["closed"]:
                continue
            g = groups[group_of[u]]
            if (g["kind"] == "anchor" and kv == "injective") or (g["kind"] == "injective" and kv in ("injective", "reduce")):
                g["members"].append(v["name"])
                group_of[v["name"]] = group_of[u]
                g["closed"] |= kv == "reduce"
                joined = True
                break
        if not joined:
            group_of[v["name"]] = len(groups)
            groups.append({"kind": kv, "closed": kv in ("reduce", "opaque"), "members": [v["name"]]})
    return [g["members"] for g in groups]


def memory_traffic(graph: dict, groups: list, nbytes: dict) -> int:
    # SOLUTION BEGIN
    nodes = {n["name"]: n for n in graph["nodes"]}
    outputs = set(graph["outputs"])
    group_of = {name: i for i, g in enumerate(groups) for name in g}
    readers: dict = {}
    for n in graph["nodes"]:
        for t in n["inputs"]:
            readers.setdefault(t, set()).add(group_of[n["name"]])
    total = 0
    for i, g in enumerate(groups):
        inside = set(g)
        reads = {t for name in g for t in nodes[name]["inputs"] if t not in inside}
        writes = {name for name in g if name in outputs or readers.get(name, set()) - {i}}
        total += sum(nbytes[t] for t in reads) + sum(nbytes[t] for t in writes)
    return total
    # SOLUTION END stub: return 0


def node(name, op, *inputs):
    return {"name": name, "op": op, "inputs": list(inputs)}


def mlp_softmax():
    return {"nodes": [
        node("dense1", "dense", "x", "w1"), node("add1", "add", "dense1", "b1"),
        node("relu1", "relu", "add1"), node("dense2", "dense", "relu1", "w2"),
        node("add2", "add", "dense2", "b2"), node("exp", "exp", "add2"),
        node("sum", "sum", "exp"), node("div", "mul", "exp", "sum"),
    ], "outputs": ["div"]}


NB = {"x": 100, "w1": 50, "b1": 5, "w2": 40, "b2": 4, "dense1": 200, "add1": 200, "relu1": 200,
      "dense2": 80, "add2": 80, "exp": 80, "sum": 8, "div": 80}


def test_unfused_traffic():
    g = mlp_softmax()
    unfused = [[n["name"]] for n in g["nodes"]]
    want = (100 + 50 + 200) + (200 + 5 + 200) + (200 + 200) + (200 + 40 + 80) \
        + (80 + 4 + 80) + (80 + 80) + (80 + 8) + (80 + 8 + 80)
    got = memory_traffic(g, unfused, NB)
    assert got == want, f"node by node: every op reads its inputs and writes its output; got {got}, want {want}"


def test_fused_traffic():
    g = mlp_softmax()
    fused = plan_fusion(g)
    want = (100 + 50 + 5 + 200) + (200 + 40 + 4 + 80) + (80 + 8) + (80 + 8 + 80)
    got = memory_traffic(g, fused, NB)
    assert got == want, f"got {got}, want {want}: intermediates inside a group cost nothing"
    print(f"  MLP + softmax: unfused {memory_traffic(g, [[n['name']] for n in g['nodes']], NB)} B, fused {got} B")


def test_distinct_reads():
    g = {"nodes": [node("a", "add", "x", "x"), node("b", "mul", "a", "x")], "outputs": ["b"]}
    got = memory_traffic(g, [["a", "b"]], {"x": 10, "a": 10, "b": 10})
    assert got == 20, f"x is read once by the fused kernel, b written once; got {got}"


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "42_fusion_memory_traffic"))
