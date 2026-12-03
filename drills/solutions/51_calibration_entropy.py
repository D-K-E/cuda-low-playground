# 51 Quantization (5/8): entropy (KL) calibration, the TensorRT default
# ---------------------------------------------------------------------------
# WHY: TensorRT's IInt8EntropyCalibrator2 chooses amax so that the quantized DISTRIBUTION of an
# activation stays closest to the original one, measured by KL divergence. On |x|:
#   1. histogram |x| into num_bins = 2048 bins over [0, max|x|]; nq = 2^(bits-1) = 128 levels
#   2. for each candidate cut i = nq .. num_bins (amax = edges[i]):
#        p = hist[:i] (copy), with everything beyond the cut ADDED to the last bin p[i-1]
#            (clipped values don't vanish, they pile up at amax)
#        q = hist[:i] squeezed into nq levels and expanded back: bin j belongs to level
#            group = j * nq // i; each NON-EMPTY bin gets the mean of the non-empty bins in its
#            group (empty bins stay 0)
#        normalise p and q to sum 1; KL = sum over p > 0 of p * log(p / q), with q = 0 -> 1e-12
#   3. keep the i with the lowest KL (first wins ties); return edges[i]
# The result clips rare outliers: on N(0, 1) data with a handful of values at 30-50, KL picks
# amax of a few sigma, not 50. Bounded data (uniform) keeps most of its range.
#
# TASK: calib_entropy(x, bits=8, num_bins=2048) -> float, as above. Hints:
#   np.histogram(a, bins=num_bins, range=(0.0, a.max())) gives (hist, edges);
#   group sums: np.bincount(group, weights=kept, minlength=nq); non-empty counts the same way
#   with weights=(kept > 0).
# SAY IT: "TensorRT's entropy calibrator picks the clipping threshold whose quantized histogram is
# closest in KL divergence to the original. In practice it clips rare outliers and keeps the bulk
# finely resolved, which is usually what activations need; I still check percentile and MSE."
import sys

from drillcheck import run_tests

import numpy as np


def calib_entropy(x, bits: int = 8, num_bins: int = 2048) -> float:
    # SOLUTION BEGIN
    a = np.abs(np.asarray(x, dtype=np.float64))
    hist, edges = np.histogram(a, bins=num_bins, range=(0.0, a.max()))
    hist = hist.astype(np.float64)
    nq = 2 ** (bits - 1)
    best_kl, best_i = np.inf, num_bins
    for i in range(nq, num_bins + 1):
        p = hist[:i].copy()
        p[i - 1] += hist[i:].sum()
        kept = hist[:i]
        group = np.arange(i) * nq // i
        sums = np.bincount(group, weights=kept, minlength=nq)
        nonzero = np.bincount(group, weights=(kept > 0).astype(np.float64), minlength=nq)
        q = np.where(kept > 0, sums[group] / np.maximum(nonzero[group], 1), 0.0)
        if q.sum() == 0:
            continue
        p /= p.sum()
        q /= q.sum()
        m = p > 0
        qm = np.where(q[m] > 0, q[m], 1e-12)
        kl = float(np.sum(p[m] * np.log(p[m] / qm)))
        if kl < best_kl:
            best_kl, best_i = kl, i
    return float(edges[best_i])
    # SOLUTION END stub: return float(np.abs(x).max())


def ref_fq(x, amax, bits=8):
    qmax = 2 ** (bits - 1) - 1
    s = amax / qmax
    return np.clip(np.round(x / s), -qmax, qmax) * s


def data_with_outliers():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200_000)
    x[:20] = rng.choice([-1, 1], 20) * rng.uniform(30, 50, 20)
    return x


def test_entropy_ignores_outliers():
    x = data_with_outliers()
    a = calib_entropy(x)
    assert 2.0 < a < 10.0, f"entropy amax {a:.2f}: should clip the 30-50 sigma outliers"
    bulk = np.abs(x) < 4
    e_ent = np.mean((ref_fq(x[bulk], a) - x[bulk]) ** 2)
    e_mm = np.mean((ref_fq(x[bulk], np.abs(x).max()) - x[bulk]) ** 2)
    assert e_ent < e_mm / 10, "on the bulk of the values, entropy should beat min-max by far"
    print(f"  N(0,1) + outliers at 30-50: entropy amax {a:.2f} (min-max {np.abs(x).max():.1f})")


def test_entropy_on_bounded_data_keeps_most_of_the_range():
    x = np.random.default_rng(1).uniform(-1, 1, 100_000)
    a = calib_entropy(x)
    assert 0.8 < a <= np.abs(x).max() + 1e-12, f"uniform data has nothing to clip; got amax {a:.3f} of 1.0"


def test_entropy_returns_a_bin_edge_on_relu_activations():
    rng = np.random.default_rng(2)
    x = np.maximum(rng.normal(size=50_000) * 2.0, 0.0)
    x[:5] = 40.0
    a = calib_entropy(x)
    edges = np.histogram(np.abs(x), bins=2048, range=(0, np.abs(x).max()))[1]
    assert np.isclose(edges, a).any(), "return a bin edge (edges[i])"
    assert 1.5 < a < 15.0, f"got {a:.2f}: the outliers at 40 should be clipped"


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "51_calibration_entropy"))
