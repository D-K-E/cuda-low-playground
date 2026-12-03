# 52 Quantization (6/8): requantize int32 -> int8 with integers only (fixed-point multiplier)
# ---------------------------------------------------------------------------
# WHY: An int8 layer accumulates in int32 (drill 17). The next layer wants int8 again:
#     q_y = round(acc * M) + z_y,   M = s_x * s_w / s_y   (a real number, usually < 1)
# Integer-only hardware (NPUs, DSPs, TFLite/gemmlowp kernels, TensorRT's int8 epilogues) stores M
# as a 31-bit integer mantissa and a shift:
#     M = m0 * 2^(-31 - shift),   m0 in [2^30, 2^31)
#     math.frexp(M) -> (f, e) with M = f * 2^e, f in [0.5, 1): m0 = round(f * 2^31), shift = -e
#     if rounding gives m0 == 2^31: m0 = 2^30 and e += 1
# Requantize in int64:  total = 31 + shift;  q = (acc * m0 + (1 << (total - 1))) >> total
#     (adding half then an arithmetic right shift = round half toward +infinity), then + z_y, then
#     clip to [-128, 127]. m0 and shift may be per-channel arrays (broadcast over the last axis).
# Trace, M = 0.75: frexp = (0.75, 0) -> m0 = 1610612736, shift 0, total 31
#     acc = 10:  (10 * m0 + 2^30) >> 31 = floor(7.5 + 0.5) = 8
#     acc = -10: floor(-7.5 + 0.5) = -7       (ties go UP, not away from zero)
#
# TASK: quantize_multiplier(m) -> (m0: int, shift: int); requantize(acc, m0, shift, zp_out) ->
#   int32 array, all arithmetic in np.int64 (np.left_shift / np.right_shift work on arrays).
# SAY IT: "Integer-only requantization: the real rescale factor becomes a 31-bit mantissa and a
# shift, so the epilogue is one 64-bit multiply, add half, shift, add the zero-point, saturate.
# That's how int8 kernels avoid floats entirely, and why their results are bit-exact."
import math
import sys

from drillcheck import run_tests

import numpy as np


def quantize_multiplier(m: float):
    # SOLUTION BEGIN
    f, e = math.frexp(m)
    m0 = round(f * 2 ** 31)
    if m0 == 2 ** 31:
        m0 //= 2
        e += 1
    return int(m0), int(-e)
    # SOLUTION END stub: return 0, 0


def requantize(acc, m0, shift, zp_out: int) -> np.ndarray:
    # SOLUTION BEGIN
    acc = np.asarray(acc, dtype=np.int64)
    m0 = np.asarray(m0, dtype=np.int64)
    total = 31 + np.asarray(shift, dtype=np.int64)
    half = np.left_shift(np.int64(1), total - 1)
    q = np.right_shift(acc * m0 + half, total)
    return np.clip(q + zp_out, -128, 127).astype(np.int32)
    # SOLUTION END stub: return np.zeros(np.shape(acc), dtype=np.int32)


def test_quantize_multiplier():
    for m in [0.5, 0.25, 0.0123, 3.1e-4, 0.999999, 0.75]:
        m0, shift = quantize_multiplier(m)
        assert 2 ** 30 <= m0 < 2 ** 31, f"m0={m0} for m={m}: normalise into [2^30, 2^31)"
        assert abs(m0 * 2.0 ** (-31 - shift) - m) <= m * 2 ** -30, f"m={m}: got m0={m0}, shift={shift}"
    assert tuple(quantize_multiplier(0.5)) == (2 ** 30, 0)
    m0, shift = quantize_multiplier(1 - 2 ** -40)  # rounds up to 2^31
    assert m0 == 2 ** 30 and shift == -1, f"got {(m0, shift)}: halve m0 and adjust the exponent"


def test_header_trace():
    m0, shift = quantize_multiplier(0.75)
    assert (m0, shift) == (1610612736, 0)
    assert list(requantize(np.array([10, -10]), m0, shift, 0)) == [8, -7]


def test_requantize_ties_toward_plus_infinity():
    m0, shift = quantize_multiplier(0.5)
    q = requantize(np.array([3, -3, 5, -5, 4, -4, 1, -1]), m0, shift, 0)
    assert list(q) == [2, -1, 3, -2, 2, -2, 1, 0], f"x0.5: 1.5->2, -1.5->-1, 2.5->3, -2.5->-2; got {list(q)}"


def test_requantize_zero_point_and_saturation():
    m0, shift = quantize_multiplier(0.25)
    q = requantize(np.array([0, 4, 10_000, -10_000]), m0, shift, -5)
    assert list(q) == [-5, -4, 127, -128]


def test_requantize_per_channel_broadcast():
    pairs = [quantize_multiplier(m) for m in (0.5, 0.25, 0.125)]
    m0 = np.array([p[0] for p in pairs])
    sh = np.array([p[1] for p in pairs])
    q = requantize(np.array([[8, 8, 8], [-16, 16, 40]]), m0, sh, 0)
    assert np.array_equal(q, [[4, 2, 1], [-8, 4, 5]]), f"got {np.asarray(q).tolist()}"


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "52_fixed_point_requant"))
