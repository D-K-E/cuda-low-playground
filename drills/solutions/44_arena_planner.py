# 44 Activation memory (2/2): place every tensor in one arena, greedy by size
# ---------------------------------------------------------------------------
# WHY: Given lifetimes (drill 43), give each tensor an OFFSET in one buffer so that tensors alive at
# the same time never overlap. Optimal placement is NP-hard; the standard heuristic (TFLite's
# default, used in many runtimes) is greedy by size:
#   1. order tensors largest first; ties by start step, then by name;
#   2. place each at the LOWEST offset where [off, off + size) doesn't intersect any placed tensor
#      whose lifetime overlaps (lifetimes overlap when a.start <= b.end and b.start <= a.end).
#      Candidates: 0 and the end (offset + size) of each such tensor, tried in increasing order;
#   3. arena size = max(offset + size).
# Trace (drill 43's graph): order c96 a64 d64 f48 b32 e16
#     c -> 0;  a overlaps c -> 96;  d overlaps c -> 96 (a is dead by then);  f overlaps nobody -> 0
#     b overlaps c a d f: 0, 48, 96 collide -> 160;  e overlaps d f b: 0 collides with f -> 48
#     arena 192 = the peak (the lower bound), so this placement is optimal here.
# The same planning happens in TensorRT (its activation "workspace"), in CUDA graphs' memory pools,
# and by hand in a fused kernel that reuses shared-memory buffers between stages.
#
# TASK: plan(nodes, sizes, outputs) -> (offsets {tensor: int}, arena_size int). lifetimes() is given.
# SAY IT: "The runtime puts all activations in one arena: largest tensors first, each at the lowest
# offset that doesn't collide with a tensor alive at the same time. Greedy by size isn't optimal in
# general, but it usually lands at or near the peak, which is the lower bound."
import random
import sys

from drillcheck import run_tests


def lifetimes(nodes: list, outputs: list) -> dict:
    """Given: drill 43."""
    life = {n["name"]: [i, i] for i, n in enumerate(nodes)}
    for i, n in enumerate(nodes):
        for t in n["inputs"]:
            if t in life:
                life[t][1] = max(life[t][1], i)
    for t in outputs:
        if t in life:
            life[t][1] = len(nodes) - 1
    return {t: (s, e) for t, (s, e) in life.items()}


def peak_memory(nodes, sizes, outputs):
    life = lifetimes(nodes, outputs)
    return max((sum(sizes[t] for t, (s, e) in life.items() if s <= i <= e) for i in range(len(nodes))), default=0)


def plan(nodes: list, sizes: dict, outputs: list):
    # SOLUTION BEGIN
    life = lifetimes(nodes, outputs)
    order = sorted(life, key=lambda t: (-sizes[t], life[t][0], t))
    offsets: dict = {}
    for t in order:
        s, e = life[t]
        live = [u for u in offsets if life[u][0] <= e and s <= life[u][1]]
        cands = sorted({0} | {offsets[u] + sizes[u] for u in live})
        for off in cands:
            if all(off + sizes[t] <= offsets[u] or offsets[u] + sizes[u] <= off for u in live):
                offsets[t] = off
                break
    arena = max((offsets[t] + sizes[t] for t in offsets), default=0)
    return offsets, arena
    # SOLUTION END stub: return {}, 0


def n(name, *inputs):
    return {"name": name, "inputs": list(inputs)}


NODES = [n("a", "x"), n("b", "a"), n("c", "a"), n("d", "b", "c"), n("e", "d"), n("f", "e", "b")]
SIZES = {"a": 64, "b": 32, "c": 96, "d": 64, "e": 16, "f": 48}


def check_plan(nodes, sizes, outputs, offsets, arena):
    life = lifetimes(nodes, outputs)
    assert set(offsets) == set(life), "every tensor gets an offset"
    for t in offsets:
        assert offsets[t] >= 0 and offsets[t] + sizes[t] <= arena
    for t in offsets:
        for u in offsets:
            if t < u and life[t][0] <= life[u][1] and life[u][0] <= life[t][1]:
                apart = offsets[t] + sizes[t] <= offsets[u] or offsets[u] + sizes[u] <= offsets[t]
                assert apart, f"{t} and {u} are alive together but overlap in the arena"


def test_plan_exact_and_valid():
    offsets, arena = plan(NODES, SIZES, ["f"])
    check_plan(NODES, SIZES, ["f"], offsets, arena)
    assert offsets == {"c": 0, "a": 96, "d": 96, "f": 0, "b": 160, "e": 48}, f"got {offsets}"
    assert arena == 192 == peak_memory(NODES, SIZES, ["f"])


def test_random_graphs_valid_and_bounded():
    rng = random.Random(0)
    for _ in range(30):
        k = rng.randint(3, 25)
        nodes = []
        for i in range(k):
            ins = rng.sample([f"t{j}" for j in range(i)], min(i, rng.randint(1, 3))) if i else ["x"]
            nodes.append(n(f"t{i}", *ins))
        sizes = {f"t{i}": rng.choice([8, 16, 24, 64, 128]) for i in range(k)}
        outs = [f"t{k - 1}"]
        offsets, arena = plan(nodes, sizes, outs)
        check_plan(nodes, sizes, outs, offsets, arena)
        assert peak_memory(nodes, sizes, outs) <= arena <= sum(sizes.values())


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "44_arena_planner"))
