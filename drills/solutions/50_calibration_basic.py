# 50 Quantization (4/8): calibration, choosing the clipping range (min-max, percentile, MSE)
# ---------------------------------------------------------------------------
# WHY: Static int8 (drill 39) needs each activation's range BEFORE deployment, taken from a
# calibration set. Choosing amax trades two errors:
#     too large -> big step (amax / 127): every value is rounded coarsely
#     too small -> values beyond amax are clipped
# Symmetric fake-quant with a given amax: s = amax / qmax; clip(round(x / s), -qmax, qmax) * s.
# Trace, amax = 2, 8-bit, s = 2/127 = 0.01575:
#     x = 9 -> 571 -> clipped to 127 -> 2.0  (error 7)        x = 0.5 -> 31.75 -> 32 -> 0.504
# Calibrators (on |x|):
#     min-max     amax = max |x|: one outlier at 50 sigma makes the step 50x too large for the bulk
#     percentile  amax = 99.99th percentile of |x|: ignores the rarest values
#     MSE         try amax = max|x| * i / 100 for i = 1..100; keep the one with the lowest mean
#                 squared fake-quant error (first one wins ties)
# TensorRT's calibrators: IInt8MinMaxCalibrator, IInt8EntropyCalibrator2 (drill 51), percentile
# and MSE in pytorch-quantization / ModelOpt.
#
# TASK: fake_quant_sym(x, amax, bits=8) (zeros if amax <= 0); quant_mse(x, amax, bits=8) -> float;
#       calib_minmax(x); calib_percentile(x, pct=99.99); calib_mse(x, bits=8, num_candidates=100).
# SAY IT: "Calibration chooses the clipping range: min-max is ruined by one outlier, percentile
# ignores the rare tail, MSE search minimises the actual rounding-plus-clipping error. I pick per
# layer and check the effect on the final metric, not just on the tensor."
import sys

from drillcheck import run_tests

import numpy as np


def fake_quant_sym(x, amax: float, bits: int = 8) -> np.ndarray:
    # SOLUTION BEGIN
    x = np.asarray(x, dtype=np.float64)
    qmax = 2 ** (bits - 1) - 1
    if amax <= 0:
        return np.zeros_like(x)
    s = amax / qmax
    return np.clip(np.round(x / s), -qmax, qmax) * s
    # SOLUTION END stub: return np.asarray(x, dtype=np.float64)


def quant_mse(x, amax: float, bits: int = 8) -> float:
    # SOLUTION BEGIN
    x = np.asarray(x, dtype=np.float64)
    return float(np.mean((fake_quant_sym(x, amax, bits) - x) ** 2))
    # SOLUTION END stub: return 0.0


def calib_minmax(x) -> float:
    # SOLUTION BEGIN
    return float(np.abs(x).max())
    # SOLUTION END stub: return 1.0


def calib_percentile(x, pct: float = 99.99) -> float:
    # SOLUTION BEGIN
    return float(np.percentile(np.abs(x), pct))
    # SOLUTION END stub: return 1.0


def calib_mse(x, bits: int = 8, num_candidates: int = 100) -> float:
    # SOLUTION BEGIN
    m = np.abs(x).max()
    cands = m * np.arange(1, num_candidates + 1) / num_candidates
    errs = [quant_mse(x, c, bits) for c in cands]
    return float(cands[int(np.argmin(errs))])
    # SOLUTION END stub: return 1.0


def ref_fq(x, amax, bits=8):
    qmax = 2 ** (bits - 1) - 1
    s = amax / qmax
    return np.clip(np.round(x / s), -qmax, qmax) * s


def data_with_outliers():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200_000)
    x[:20] = rng.choice([-1, 1], 20) * rng.uniform(30, 50, 20)  # rare, large outliers
    return x


def test_fake_quant_and_mse():
    x = np.array([-3.0, -0.26, 0.0, 0.5, 2.0, 9.0])
    assert np.allclose(fake_quant_sym(x, 2.0), ref_fq(x, 2.0)), "clip to +-qmax after rounding"
    assert np.allclose(fake_quant_sym(x, 2.0, 4), ref_fq(x, 2.0, 4))
    assert np.all(fake_quant_sym(x, 0.0) == 0)
    assert abs(quant_mse(x, 2.0) - np.mean((ref_fq(x, 2.0) - x) ** 2)) < 1e-12


def test_minmax_and_percentile():
    x = data_with_outliers()
    assert calib_minmax(x) == np.abs(x).max()
    assert abs(calib_percentile(x, 99.9) - np.percentile(np.abs(x), 99.9)) < 1e-12
    assert abs(calib_percentile(x) - np.percentile(np.abs(x), 99.99)) < 1e-12, "of |x|"


def test_mse_calibration_picks_the_best_candidate():
    x = data_with_outliers()
    a = calib_mse(x)
    m = np.abs(x).max()
    cands = m * np.arange(1, 101) / 100
    errs = [np.mean((ref_fq(x, c) - x) ** 2) for c in cands]
    assert abs(a - cands[int(np.argmin(errs))]) < 1e-9 * m
    assert quant_mse(x, a) <= quant_mse(x, calib_minmax(x))
    print(f"  outliers up to {m:.0f}: min-max amax {m:.1f}, percentile {calib_percentile(x):.2f}, MSE {a:.2f}")
    print(f"  MSE min-max {quant_mse(x, m):.2e}, MSE-calibrated {quant_mse(x, a):.2e}")


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "50_calibration_basic"))
