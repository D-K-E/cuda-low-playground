# 40 Measuring latency properly: warm-up, many runs, percentiles (and what a CUDA graph does to p99)
# ---------------------------------------------------------------------------
# WHY: For a real-time or trading system the MEAN latency is not the spec; the tail is. A step
# that takes 1.0 ms at p50 and 3 ms at p99 misses a 2 ms budget once every hundred calls.
# A benchmark that you can quote:
#   - warm-up calls first, untimed (lazy init, module loading, allocator, caches, clock ramp-up);
#   - many timed calls, each timed on its own with time.perf_counter_ns;
#   - report p50 / p90 / p99 (np.percentile) next to mean and std;
#   - for GPU work the callable must END with a synchronize, or you time the launch, not the work;
#   - fixed conditions: thread count, nothing else running, fixed clocks where you can.
# The GPU demo times a batch-1 MLP step three ways: eager PyTorch, and replayed from a
# torch.cuda.CUDAGraph (drill 06 from Python). The graph removes per-kernel launch work from the
# CPU, which lowers p50 and usually tightens p99: less CPU work per step = less room for jitter.
#
# TASK: benchmark(fn, warmup=10, runs=100) -> dict with keys
#   "runs", "mean_ms", "std_ms", "p50_ms", "p90_ms", "p99_ms":
#   call fn() warmup times; then for each of `runs` calls: t0 = time.perf_counter_ns(); fn();
#   t[i] = (time.perf_counter_ns() - t0) / 1e6. Floats from t.mean(), t.std(), np.percentile.
# SAY IT: "I report latency percentiles, not just the mean: p99 is what breaks a real-time budget.
# Warm-up first, each call timed separately, synchronize at the end of every GPU step, fixed
# threads and clocks. For small GPU steps a CUDA graph cuts both the median and the tail."
import sys
import time

from drillcheck import Skip, run_tests

import numpy as np


def benchmark(fn, warmup: int = 10, runs: int = 100) -> dict:
    # TODO: implement (see TASK in the header)
    for value in range(warmup):
        fn()
    times = []
    for value in range(runs):
        t0 = time.perf_counter_ns()
        fn()
        times.append((time.perf_counter_ns() - t0) / 1e6)  # for ns to ms
    #
    arr = np.array(times)
    return {
        "runs": runs,
        "mean_ms": arr.mean(),
        "std_ms": arr.std(),
        "p50_ms": np.percentile(arr, 0.5),
        "p90_ms": np.percentile(arr, 0.9),
        "p99_ms": np.percentile(arr, 0.99),
    }


def test_counts_warmup_and_runs():
    calls = {"n": 0}

    def fn():
        calls["n"] += 1

    r = benchmark(fn, warmup=5, runs=40)
    assert calls["n"] == 45, f"warm-up runs plus timed runs: called {calls['n']} times"
    assert (
        set(r) == {"runs", "mean_ms", "std_ms", "p50_ms", "p90_ms", "p99_ms"}
        and r["runs"] == 40
    ), f"got {r}"


def test_percentiles_see_the_tail():
    k = {"i": 0}

    def fn():  # 1 call in 20 is slow: the mean hides it, p99 doesn't
        k["i"] += 1
        time.sleep(0.004 if k["i"] % 20 == 0 else 0.0005)

    r = benchmark(fn, warmup=0, runs=100)
    assert 0 < r["p50_ms"] <= r["p90_ms"] <= r["p99_ms"] and r["std_ms"] >= 0, (
        f"got {r}"
    )
    assert r["p99_ms"] > 3.0 and r["p50_ms"] < 2.0, (
        f"p50 {r['p50_ms']:.2f} ms, p99 {r['p99_ms']:.2f} ms"
    )
    print(
        f"  5% slow calls: mean {r['mean_ms']:.2f} ms, p50 {r['p50_ms']:.2f}, p99 {r['p99_ms']:.2f}"
    )


def test_gpu_eager_vs_cuda_graph():
    try:
        import torch
    except ImportError:
        raise Skip("needs torch")
    if not torch.cuda.is_available():
        raise Skip("no GPU")
    torch.manual_seed(0)
    layers = []
    for _ in range(8):  # a compact network: 8 small layers, ~25 kernels per step
        layers += [torch.nn.Linear(256, 256), torch.nn.ReLU()]
    model = torch.nn.Sequential(*layers).cuda().eval()
    x = torch.randn(1, 256, device="cuda")

    def eager():
        with torch.no_grad():
            model(x)
        torch.cuda.synchronize()

    static_x = x.clone()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s), torch.no_grad():
        for _ in range(3):
            model(static_x)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g), torch.no_grad():
        static_y = model(static_x)

    def replay():
        g.replay()
        torch.cuda.synchronize()

    replay()
    with torch.no_grad():
        assert torch.allclose(static_y, model(x), atol=1e-5), (
            "the graph computes the same output"
        )
    for name, fn in (("eager", eager), ("CUDA graph", replay)):
        r = benchmark(fn, warmup=50, runs=500)
        print(
            f"  batch 1, 8 x Linear(256): {name:10s} p50 {1e3 * r['p50_ms']:6.1f} us  "
            f"p99 {1e3 * r['p99_ms']:6.1f} us  std {1e3 * r['std_ms']:5.1f} us"
        )


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "40_latency_percentiles"))
