# 45 Schedules (1/2): the same matmul, many loop nests (TVM's compute vs schedule split)
# ---------------------------------------------------------------------------
# WHY: TVM, Halide, Triton and MLIR's linalg separate WHAT is computed, C[i, j] = sum_k A[i, k] B[k, j],
# from HOW: the schedule (tile sizes, loop order, then vectorise / bind to threads). The result
# never changes, only the order of the (i, j, k) visits, and that order decides cache reuse.
# A schedule here: tile = (ti, tj, tk) (each divides n) and order, a permutation of "ijk":
# three OUTER loops over tile origins in `order`, then three INNER loops inside the tile, also in
# `order`. Example order = "ikj":
#     for io in range(0, n, ti): for ko in range(0, n, tk): for jo in range(0, n, tj):
#       for i in range(io, io+ti): for k in range(ko, ko+tk): for j in range(jo, jo+tj):
#         yield (i, j, k)                  # always (i, j, k), whatever the order
# n = 4, tile (2, 2, 2), "ikj": (0,0,0) (0,1,0) (0,0,1) (0,1,1) (1,0,0) ...
# Drill 10's shared-memory tiles and drill 11's register tiles are this, mapped onto a GPU:
# outer tile loops -> blocks, inner loops -> threads and registers.
#
# TASK: loop_nest(n, tile, order) -> generator of (i, j, k) as above;
#       run_schedule(A, B, tile, order) -> C computed by C[i, j] += A[i, k] * B[k, j] in that order.
# SAY IT: "A schedule changes the order of the iterations, never the result: tiling and loop order
# decide which data is reused while it is still in cache or on-chip memory. Compilers like TVM
# write the computation once and search over schedules."
import sys

from drillcheck import run_tests

import numpy as np


def loop_nest(n: int, tile, order: str):
    # SOLUTION BEGIN
    size = dict(zip("ijk", tile))
    o = list(order)
    for a0 in range(0, n, size[o[0]]):
        for b0 in range(0, n, size[o[1]]):
            for c0 in range(0, n, size[o[2]]):
                start = {o[0]: a0, o[1]: b0, o[2]: c0}
                for a in range(start[o[0]], start[o[0]] + size[o[0]]):
                    for b in range(start[o[1]], start[o[1]] + size[o[1]]):
                        for c in range(start[o[2]], start[o[2]] + size[o[2]]):
                            idx = {o[0]: a, o[1]: b, o[2]: c}
                            yield idx["i"], idx["j"], idx["k"]
    # SOLUTION END stub: yield from ()


def run_schedule(A, B, tile, order: str) -> np.ndarray:
    # SOLUTION BEGIN
    n = A.shape[0]
    C = np.zeros((n, n))
    for i, j, k in loop_nest(n, tile, order):
        C[i, j] += A[i, k] * B[k, j]
    return C
    # SOLUTION END stub: return np.zeros_like(A)


def ref_nest(n, tile, order):
    size = dict(zip("ijk", tile))
    out = []

    def rec(level, idx):
        if level == 6:
            out.append((idx["i"], idx["j"], idx["k"]))
            return
        ax = order[level % 3]
        if level < 3:
            for v in range(0, n, size[ax]):
                rec(level + 1, {**idx, ax + "0": v})
        else:
            base = idx[ax + "0"]
            for v in range(base, base + size[ax]):
                rec(level + 1, {**idx, ax: v})

    rec(0, {})
    return out


def test_loop_nest_order():
    got = list(loop_nest(4, (2, 2, 2), "ikj"))
    assert got == ref_nest(4, (2, 2, 2), "ikj"), f"first items: {got[:6]}"
    assert got[:4] == [(0, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1)], "inner loops follow `order` too"
    assert len(set(loop_nest(6, (3, 2, 1), "kji"))) == 216, "every (i, j, k) exactly once"


def test_run_schedule_is_correct():
    rng = np.random.default_rng(0)
    A, B = rng.normal(size=(8, 8)), rng.normal(size=(8, 8))
    for tile, order in [((8, 8, 8), "ijk"), ((2, 4, 8), "kij"), ((4, 2, 2), "jki")]:
        assert np.allclose(run_schedule(A, B, tile, order), A @ B), f"{tile} {order}: must equal A @ B"


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "45_loop_schedule"))
