# 46 Schedules (2/2): score schedules with an LRU cache model, then autotune
# ---------------------------------------------------------------------------
# WHY: Which schedule (drill 45) is fastest? Measure each candidate and keep the best: that is
# autotuning (AutoTVM, Ansor, Triton's @autotune configs, TensorRT's tactic selection at engine
# build). Here the "hardware" is a fully associative LRU cache, so the search is reproducible:
#     line = addr // line_elems; a hit moves the line to most-recently-used; a miss loads it and
#     evicts the least-recently-used line when the cache is full. Cost = number of misses.
# access_trace (given) turns a schedule into addresses: per (i, j, k): A[i,k], B[k,j], C[i,j],
# row-major, one array after another. Trace of the LRU on [0, 1, 8, 0, 16, 8, 0], 2 lines of 4:
#     0 miss {0} | 1 hit (line 0) | 8 miss {0,2} | 0 hit | 16 miss, evict 2 -> {0,4}
#     8 miss, evict 0 -> {4,2} | 0 miss  ->  5 misses
# With n = 32 and 32 lines of 8: naive ijk walks B down a column (a new line every access),
# "ikj" or 8x8x8 tiles cut the misses by more than 3x. The same tiles in drill 10/11 are what
# fits in shared memory / registers.
#
# TASK: cache_misses(trace, lines, line_elems) -> int (use collections.OrderedDict: move_to_end,
#       popitem(last=False)); autotune(n, candidates, lines, line_elems) -> (best, misses):
#       misses[(tuple(tile), order)] = cache_misses(access_trace(n, tile, order), ...); best = the
#       candidate with the fewest misses, ties to the first in the list.
# SAY IT: "Autotuning measures each candidate schedule on the target and keeps the best, because
# cache behaviour is hard to predict. Here a cache model shows why tiling and loop order win: a
# tile of B that fits is reused instead of streamed. TensorRT does the same when it picks tactics."
import sys
from collections import OrderedDict

from drillcheck import run_tests

import numpy as np


def loop_nest(n, tile, order):
    """Given: drill 45."""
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


def access_trace(n: int, tile, order: str) -> list:
    """Given: A[i,k] -> i*n + k, B[k,j] -> n*n + k*n + j, C[i,j] -> 2*n*n + i*n + j."""
    out, nn = [], n * n
    for i, j, k in loop_nest(n, tile, order):
        out += [i * n + k, nn + k * n + j, 2 * nn + i * n + j]
    return out


def cache_misses(trace, lines: int, line_elems: int) -> int:
    # SOLUTION BEGIN
    cache: OrderedDict = OrderedDict()
    misses = 0
    for addr in trace:
        line = addr // line_elems
        if line in cache:
            cache.move_to_end(line)
        else:
            misses += 1
            cache[line] = True
            if len(cache) > lines:
                cache.popitem(last=False)
    return misses
    # SOLUTION END stub: return 0


def autotune(n: int, candidates, lines: int, line_elems: int):
    # SOLUTION BEGIN
    misses = {}
    best = None
    for tile, order in candidates:
        key = (tuple(tile), order)
        misses[key] = cache_misses(access_trace(n, tile, order), lines, line_elems)
        if best is None or misses[key] < misses[best]:
            best = key
    return best, misses
    # SOLUTION END stub: return None, {}


def ref_misses(trace, lines, le):
    c, m = OrderedDict(), 0
    for a in trace:
        line = a // le
        if line in c:
            c.move_to_end(line)
        else:
            m += 1
            c[line] = 1
            if len(c) > lines:
                c.popitem(last=False)
    return m


def test_cache_misses_lru():
    got = cache_misses([0, 1, 8, 0, 16, 8, 0], 2, 4)
    assert got == 5, f"the trace in the header gives 5 misses; got {got}"
    tr = list(np.random.default_rng(1).integers(0, 200, 3000))
    assert cache_misses(tr, 8, 4) == ref_misses(tr, 8, 4)


def test_tiling_and_order_reduce_misses():
    n, lines, le = 32, 32, 8
    naive = cache_misses(access_trace(n, (32, 32, 32), "ijk"), lines, le)
    ikj = cache_misses(access_trace(n, (32, 32, 32), "ikj"), lines, le)
    tiled = cache_misses(access_trace(n, (8, 8, 8), "ijk"), lines, le)
    assert naive == ref_misses(access_trace(n, (32, 32, 32), "ijk"), lines, le)
    assert ikj < naive / 3, f"ikj {ikj} vs ijk {naive}"
    assert tiled < naive / 3, f"tiled {tiled} vs naive {naive}"
    print(f"  n = 32, 32 lines x 8: ijk {naive} misses, ikj {ikj}, 8x8x8 tiles {tiled}")


def test_autotune():
    n, lines, le = 32, 32, 8
    cands = [((32, 32, 32), "ijk"), ((32, 32, 32), "ikj"), ((8, 8, 8), "ijk"), ((8, 8, 8), "ikj"),
             ((4, 16, 8), "ikj"), ((16, 16, 4), "kij")]
    best, misses = autotune(n, cands, lines, le)
    want = {(t, o): ref_misses(access_trace(n, t, o), lines, le) for t, o in cands}
    assert {(tuple(k[0]), k[1]): v for k, v in misses.items()} == want, "one miss count per candidate"
    assert best is not None and (tuple(best[0]), best[1]) == min(want, key=lambda c: (want[c], list(want).index(c)))
    print(f"  best schedule {best}: {misses[best]} misses")


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "46_cache_model_autotune"))
