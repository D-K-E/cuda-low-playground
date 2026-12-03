# 47 Quantization (1/8): scale and zero-point, symmetric vs asymmetric
# ---------------------------------------------------------------------------
# WHY: Every QDQ pair in an ONNX / TensorRT graph and every int8 kernel (drill 17) rests on
#     real = (q - zero_point) * scale,   q an integer in [qmin, qmax]
# Two schemes:
#   symmetric (weights): signed NARROW range [-(2^(b-1)-1), 2^(b-1)-1], int8 = [-127, 127];
#       zero_point = 0; scale = amax / qmax with amax = max(|xmin|, |xmax|)
#   asymmetric (activations): unsigned [0, 2^b - 1], uint8 = [0, 255]; FIRST widen the range to
#       include 0 (xmin = min(xmin, 0), xmax = max(xmax, 0)) so 0.0 is exact (padding, ReLU);
#       scale = (xmax - xmin) / (qmax - qmin); zero_point = clip(round(qmin - xmin / scale), qmin, qmax)
#   a zero range (amax == 0, or xmin == xmax after widening) -> scale 1.0, zero_point 0.
# Trace, asymmetric 8-bit on [-1, 3]: scale = 4 / 255 = 0.01569; zp = round(0 + 1 / 0.01569)
#     = round(63.75) = 64;  so q = 64 means 0.0, q = 0 means -1.004, q = 255 means 2.996.
# Why symmetric weights: zp = 0 removes cross terms from the integer matmul (drill 53). Why
# asymmetric activations: after ReLU everything is >= 0; symmetric would waste half the codes.
#
# TASK: qrange(bits, symmetric) -> (qmin, qmax); qparams(xmin, xmax, bits=8, symmetric=True) ->
#   (scale: float, zero_point: int) with the rules above (zero_point a Python int).
# SAY IT: "Weights get symmetric int8 with zero-point 0, so the integer matmul has no cross terms;
# activations get an asymmetric range that always includes zero exactly. Scale is range over
# number of steps, and the zero-point is where 0.0 lands."
import sys

from drillcheck import run_tests

import numpy as np


def qrange(bits: int, symmetric: bool):
    # SOLUTION BEGIN
    if symmetric:
        q = 2 ** (bits - 1) - 1
        return -q, q
    return 0, 2 ** bits - 1
    # SOLUTION END stub: return 0, 0


def qparams(xmin: float, xmax: float, bits: int = 8, symmetric: bool = True):
    # SOLUTION BEGIN
    qmin, qmax = qrange(bits, symmetric)
    if symmetric:
        amax = max(abs(float(xmin)), abs(float(xmax)))
        return (amax / qmax, 0) if amax > 0 else (1.0, 0)
    xmin, xmax = min(float(xmin), 0.0), max(float(xmax), 0.0)
    if xmax == xmin:
        return 1.0, 0
    scale = (xmax - xmin) / (qmax - qmin)
    zp = int(np.clip(np.round(qmin - xmin / scale), qmin, qmax))
    return scale, zp
    # SOLUTION END stub: return 1.0, 0


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(b))


def test_qrange():
    assert tuple(qrange(8, True)) == (-127, 127), "symmetric int8 is the narrow range"
    assert tuple(qrange(8, False)) == (0, 255)
    assert tuple(qrange(4, True)) == (-7, 7)
    assert tuple(qrange(4, False)) == (0, 15)


def test_qparams_symmetric():
    s, z = qparams(-1.0, 1.0, 8, True)
    assert close(s, 1 / 127) and z == 0, f"got {(s, z)}"
    s, z = qparams(-0.5, 2.0, 8, True)
    assert close(s, 2.0 / 127) and z == 0, "amax = max(|xmin|, |xmax|)"
    s, z = qparams(-3.0, 1.0, 4, True)
    assert close(s, 3.0 / 7) and z == 0


def test_qparams_asymmetric():
    s, z = qparams(0.0, 2.55, 8, False)
    assert close(s, 0.01) and z == 0, f"got {(s, z)}"
    s, z = qparams(-1.0, 3.0, 8, False)
    assert close(s, 4 / 255) and z == 64, f"got {(s, z)}: zp = round(0 - (-1) / (4/255)) = round(63.75)"
    assert isinstance(z, (int, np.integer))


def test_asymmetric_range_includes_zero():
    s, z = qparams(1.0, 3.0, 8, False)
    assert close(s, 3 / 255) and z == 0, "widen [1, 3] to [0, 3] so 0.0 is representable"
    s, z = qparams(-3.0, -1.0, 8, False)
    assert close(s, 3 / 255) and z == 255, "widen [-3, -1] to [-3, 0]"


def test_zero_range():
    assert tuple(qparams(0.0, 0.0, 8, True)) == (1.0, 0)
    assert tuple(qparams(0.0, 0.0, 8, False)) == (1.0, 0)


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "47_quant_params"))
