# 67 Fix it (Python, CPU): a rolling z-score that is far too slow
# ---------------------------------------------------------------------------
# WHY: The "optimize this function" round often isn't about GPUs at all: a working Python
# function, a clear correctness test, a speed target. The method is the same as 62-66:
#   1. measure (time it; on a real codebase, cProfile or line_profiler to find the hot lines),
#   2. say WHY it's slow (count the work: here n x window Python-level operations),
#   3. change one thing, re-measure, keep the test green.
# Two classic levers in numpy code: move loops from Python into numpy (vectorise), and remove
# repeated work (a sliding window recomputes almost the same sum at every step: prefix sums
# reuse it). Watch the numerics when you remove repeated work: var = E[x^2] - E[x]^2 over prices
# around 100 is a difference of two numbers near 10^4 and loses digits; a window of nearly equal
# values can come out as tiny noise instead of the exact 0 the two-pass formula gives.
#
# TASK: rolling_zscore(prices, w) starts as a copy of rolling_zscore_baseline. Make it at least
#   20x faster, same results (within 1e-6; z values are about -3..3): z[i] = (p[i] - mean) / std over the window
#   p[i-w+1 .. i] (population std), z[i] = 0 for i < w-1 and where std == 0. Return float64.
#   Fill in NOTES first. Hints at the bottom.
# NOTES (yours): baseline ___ ms;  work = ___ Python operations;  plan: ___;  result: ___ ms (___x)
# SAY IT: "The loop did n times window Python-level operations at interpreter speed. I moved the
# window loop into numpy with a sliding-window view, keeping the two-pass variance so the results
# match exactly. If that weren't enough, running sums make it O(n) instead of O(n w), but then I'd
# watch the cancellation in E[x^2] - E[x]^2."
import math
import sys
import time

from drillcheck import run_tests

import numpy as np


def rolling_zscore_baseline(prices, w: int) -> np.ndarray:
    """Given: the original code."""
    n = len(prices)
    z = np.zeros(n)
    for i in range(w - 1, n):
        win = prices[i - w + 1:i + 1]
        m = sum(win) / w
        var = sum((v - m) ** 2 for v in win) / w
        z[i] = (prices[i] - m) / math.sqrt(var) if var > 0 else 0.0
    return z


def rolling_zscore(prices, w: int) -> np.ndarray:
    # SOLUTION BEGIN
    p = np.asarray(prices, dtype=np.float64)
    n = len(p)
    z = np.zeros(n)
    if n < w:
        return z
    win = np.lib.stride_tricks.sliding_window_view(p, w)  # (n-w+1, w) view, no copy
    m = win.mean(axis=1)
    d = win - m[:, None]
    var = np.einsum("ij,ij->i", d, d) / w  # two passes, like the baseline: no cancellation
    out = np.zeros_like(m)
    ok = var > 0
    out[ok] = (p[w - 1:][ok] - m[ok]) / np.sqrt(var[ok])
    z[w - 1:] = out
    return z
    # SOLUTION ELSE
    n = len(prices)
    z = np.zeros(n)
    for i in range(w - 1, n):
        win = prices[i - w + 1:i + 1]
        m = sum(win) / w
        var = sum((v - m) ** 2 for v in win) / w
        z[i] = (prices[i] - m) / math.sqrt(var) if var > 0 else 0.0
    return z
    # SOLUTION END


def prices(n, seed=0):
    rng = np.random.default_rng(seed)
    return 100.0 + np.cumsum(rng.normal(scale=0.1, size=n))


def test_small_matches_baseline():
    p = prices(500, 1)
    for w in (1, 2, 7, 50):
        got, want = rolling_zscore(p, w), rolling_zscore_baseline(p, w)
        assert got.dtype == np.float64 and got.shape == want.shape
        assert np.allclose(got, want, rtol=0, atol=1e-6), f"w={w}: max diff {np.abs(got - want).max():.2e}"


def test_flat_window_and_short_input():
    p = np.array([5.0] * 10 + [6.0, 7.0])
    assert np.allclose(rolling_zscore(p, 4), rolling_zscore_baseline(p, 4), atol=1e-6), "std == 0 -> z = 0"
    assert np.all(rolling_zscore(np.array([1.0, 2.0]), 5) == 0), "fewer prices than the window -> all zeros"


def test_speed():
    p, w = prices(20_000, 2), 100
    t0 = time.perf_counter()
    want = rolling_zscore_baseline(p, w)
    tb = time.perf_counter() - t0
    got = rolling_zscore(p, w)  # untimed warm-up: first-call allocation costs aren't the point
    assert np.allclose(got, want, rtol=0, atol=1e-6), f"max diff {np.abs(got - want).max():.2e}"
    tm = float("inf")
    for _ in range(3):  # best of 3
        t0 = time.perf_counter()
        rolling_zscore(p, w)
        tm = min(tm, time.perf_counter() - t0)
    print(f"  n = 20000, window 100: baseline {1e3 * tb:.0f} ms, yours {1e3 * tm:.1f} ms ({tb / tm:.0f}x)")
    assert tb / tm >= 20, f"at least 20x faster: got {tb / tm:.1f}x"


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "67_fix_rolling_zscore"))

# HINTS (only after 15 minutes stuck)
# 1. How many Python-level additions does the baseline do for n = 20000, w = 100?
# 2. Vectorise first (hint 4), then remove repeated work: window i and window i+1 share w-1 terms. np.cumsum gives all prefix sums at
#    once: window sum = c[i+1] - c[i+1-w].
# 3. Variance = mean of squares - square of mean: keep a second cumsum of p*p.
# 4. Simplest big win: np.lib.stride_tricks.sliding_window_view(p, w) gives all windows as a 2-D
#    view; mean and squared deviations along axis 1 are then two numpy calls (keep var > 0 -> z).
# 5. Going further (O(n)): cumsum versions of 2 and 3. Subtract p[0] first so the two terms aren't
#    both ~10^4, and decide what to do with windows whose variance is only rounding noise.
