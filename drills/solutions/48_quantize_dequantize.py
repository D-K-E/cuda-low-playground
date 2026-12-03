# 48 Quantization (2/8): quantize, dequantize, fake-quant, and the error bound
# ---------------------------------------------------------------------------
# WHY: QuantizeLinear / DequantizeLinear, exactly as ONNX defines them:
#     quantize:   q = clip(round_half_to_even(x / scale) + zero_point, qmin, qmax)   (integers)
#     dequantize: x' = (q - zero_point) * scale
#     fake_quant: dequantize(quantize(x)) with the range taken from x itself (drill 47's qparams)
# Order matters: round, THEN add the zero-point, THEN clip. Half-to-even (np.round) avoids a
# systematic upward bias when many values sit exactly on .5:
#     np.round([0.5, 1.5, 2.5, -0.5, -1.5]) = [0, 2, 2, -0, -2]
# Inside the range the round-trip error is at most scale / 2; outside it, values are clipped
# (that trade-off is calibration, drills 50-51). Fake-quant is what QAT inserts in training and
# what "QDQ" means in a deployed graph: the network sees the rounding the hardware will do.
#
# TASK: quantize(x, scale, zero_point, qmin, qmax) -> int32 array; dequantize(q, scale, zero_point)
#   -> float64 array; fake_quant(x, bits=8, symmetric=True) using qparams/qrange (given).
# SAY IT: "Quantize divides by the scale, rounds half to even, adds the zero-point and saturates;
# dequantize undoes it. Inside the range the error is at most half a step, and fake-quant puts
# exactly that error into training so QAT can adapt to it."
import sys

from drillcheck import run_tests

import numpy as np


def qrange(bits, symmetric):
    """Given: drill 47."""
    q = 2 ** (bits - 1) - 1
    return (-q, q) if symmetric else (0, 2 ** bits - 1)


def qparams(xmin, xmax, bits=8, symmetric=True):
    """Given: drill 47."""
    qmin, qmax = qrange(bits, symmetric)
    if symmetric:
        amax = max(abs(float(xmin)), abs(float(xmax)))
        return (amax / qmax, 0) if amax > 0 else (1.0, 0)
    xmin, xmax = min(float(xmin), 0.0), max(float(xmax), 0.0)
    if xmax == xmin:
        return 1.0, 0
    scale = (xmax - xmin) / (qmax - qmin)
    return scale, int(np.clip(np.round(qmin - xmin / scale), qmin, qmax))


def quantize(x, scale, zero_point, qmin: int, qmax: int) -> np.ndarray:
    # SOLUTION BEGIN
    q = np.round(np.asarray(x, dtype=np.float64) / scale) + zero_point
    return np.clip(q, qmin, qmax).astype(np.int32)
    # SOLUTION END stub: return np.zeros(np.shape(x), dtype=np.int32)


def dequantize(q, scale, zero_point) -> np.ndarray:
    # SOLUTION BEGIN
    return (np.asarray(q, dtype=np.float64) - zero_point) * scale
    # SOLUTION END stub: return np.zeros(np.shape(q))


def fake_quant(x, bits: int = 8, symmetric: bool = True) -> np.ndarray:
    # SOLUTION BEGIN
    x = np.asarray(x, dtype=np.float64)
    scale, zp = qparams(x.min(), x.max(), bits, symmetric)
    qmin, qmax = qrange(bits, symmetric)
    return dequantize(quantize(x, scale, zp, qmin, qmax), scale, zp)
    # SOLUTION END stub: return np.zeros(np.shape(x))


def test_quantize_rounds_half_to_even_and_clips():
    q = quantize(np.array([0.5, 1.5, 2.5, -0.5, -1.5, 200.0, -200.0]), 1.0, 0, -127, 127)
    assert np.issubdtype(np.asarray(q).dtype, np.integer), "return integers"
    assert list(q) == [0, 2, 2, 0, -2, 127, -127], f"got {list(q)}"
    q = quantize(np.array([-20.0, -5.0, 0.0, 300.0]), 1.0, 10, 0, 255)
    assert list(q) == [0, 5, 10, 255], f"add the zero-point, then clip: got {list(q)}"


def test_dequantize():
    x = dequantize(np.array([0, 64, 255]), 4 / 255, 64)
    assert np.allclose(x, [-64 * 4 / 255, 0.0, 191 * 4 / 255]), f"got {x}"


def test_round_trip_error_bounded():
    x = np.random.default_rng(0).normal(size=10_000)
    for sym in (True, False):
        s, z = qparams(x.min(), x.max(), 8, sym)
        lo, hi = qrange(8, sym)
        err = np.abs(dequantize(quantize(x, s, z, lo, hi), s, z) - x)
        assert err.max() <= s / 2 + 1e-12, f"symmetric={sym}: in-range error must be <= scale/2"


def test_fake_quant_keeps_zero_exact():
    x = np.array([-0.3, 0.0, 0.7, 5.9, 6.0])
    y = fake_quant(x, 8, False)
    assert y[1] == 0.0, "0.0 must survive asymmetric fake quantization exactly"
    assert np.abs(y - x).max() <= (6.3 / 255) / 2 + 1e-12


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "48_quantize_dequantize"))
