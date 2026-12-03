# 43 Activation memory (1/2): tensor lifetimes and the peak
# ---------------------------------------------------------------------------
# WHY: An inference runtime (TensorRT, TFLite, TVM's planner, an NPU SDK) doesn't malloc per tensor:
# it plans all intermediate tensors into one pre-allocated ARENA. What sets the arena's size is
# not the sum of all tensors but how many are ALIVE AT THE SAME TIME. Node i runs at step i and
# produces the tensor named after it:
#     lifetime(t) = (start, end):  start = its producer's step,  end = the last step that reads it
#                                  (start if nothing reads it; graph outputs live to the last step)
#     peak = max over steps i of the total size of tensors with start <= i <= end
# Trace (test graph a(x), b(a), c(a), d(b,c), e(d), f(e,b); sizes a64 b32 c96 d64 e16 f48):
#     lifetimes a(0,2) b(1,5) c(2,3) d(3,4) e(4,5) f(5,5)
#     step 0: a = 64   1: a b = 96   2: a b c = 192   3: b c d = 192   4: b d e = 112   5: b e f = 96
#     peak 192 (sum of all sizes: 320)
# What lowers the peak: execution order, fusion (a fused intermediate never gets a slot), in-place
# ops, and tiling large early feature maps. On a GPU this is the activation part of the memory
# budget, and fewer, smaller buffers also stay in L2.
#
# TASK: lifetimes(nodes, outputs) -> {tensor: (start, end)} and peak_memory(nodes, sizes, outputs) -> int.
#   nodes: [{"name", "inputs"}] in execution order; inputs not produced by a node are not planned.
# SAY IT: "What matters on the device is peak activation memory, not the sum: a tensor's slot is
# free once its last reader has run. I compute lifetimes from the execution order, and the peak is
# the largest total of tensors alive at one step."
import sys

from drillcheck import run_tests


def lifetimes(nodes: list, outputs: list) -> dict:
    # SOLUTION BEGIN
    life = {n["name"]: [i, i] for i, n in enumerate(nodes)}
    for i, n in enumerate(nodes):
        for t in n["inputs"]:
            if t in life:
                life[t][1] = max(life[t][1], i)
    last = len(nodes) - 1
    for t in outputs:
        if t in life:
            life[t][1] = last
    return {t: (s, e) for t, (s, e) in life.items()}
    # SOLUTION END stub: return {}


def peak_memory(nodes: list, sizes: dict, outputs: list) -> int:
    # SOLUTION BEGIN
    life = lifetimes(nodes, outputs)
    return max((sum(sizes[t] for t, (s, e) in life.items() if s <= i <= e)
                for i in range(len(nodes))), default=0)
    # SOLUTION END stub: return 0


def n(name, *inputs):
    return {"name": name, "inputs": list(inputs)}


NODES = [n("a", "x"), n("b", "a"), n("c", "a"), n("d", "b", "c"), n("e", "d"), n("f", "e", "b")]
SIZES = {"a": 64, "b": 32, "c": 96, "d": 64, "e": 16, "f": 48}


def test_lifetimes():
    life = lifetimes(NODES, ["f"])
    got = {k: tuple(v) for k, v in life.items()}
    assert got == {"a": (0, 2), "b": (1, 5), "c": (2, 3), "d": (3, 4), "e": (4, 5), "f": (5, 5)}, f"got {got}"
    life = lifetimes(NODES, ["f", "c"])
    assert tuple(life["c"]) == (2, 5), "graph outputs live to the last step"


def test_peak():
    got = peak_memory(NODES, SIZES, ["f"])
    assert got == 64 + 32 + 96, f"step 2: a, b, c alive -> 192; got {got}"


def test_unread_tensor_lives_one_step():
    nodes = [n("a", "x"), n("unused", "a"), n("b", "a")]
    life = lifetimes(nodes, ["b"])
    assert tuple(life["unused"]) == (1, 1), f"got {life.get('unused')}"


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "43_tensor_lifetimes"))
