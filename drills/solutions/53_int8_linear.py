# 53 Quantization (7/8): an integer-only linear layer, and folding the zero-point out of the loop
# ---------------------------------------------------------------------------
# WHY: The whole int8 layer, as an int8 kernel (drill 17's dp4a or a tensor-core IMMA) runs it:
#     x ~ s_x (q_x - z_x)  (asymmetric int8),  W ~ s_w[o] q_w  (symmetric per-channel, z_w = 0)
#     y[n, o] = s_x s_w[o] * ( sum_k (q_x[n,k] - z_x) q_w[o,k] + q_b[o] )
#     bias:  q_b[o] = round(b[o] / (s_x s_w[o]))  (int32, on the ACCUMULATOR's scale)
#     out:   q_y = requantize(acc, M[o] = s_x s_w[o] / s_y)   (drill 52)
# Accumulate in int32: 512 products of 100 * 100 = 5,120,000 overflows int16 at once.
# Folding: sum_k (q_x - z_x) q_w = sum_k q_x q_w  -  z_x * sum_k q_w[o, k]
#     the second term depends only on the weights -> compute once per layer and fold it into the
#     bias; the inner loop is then a pure int8 x int8 dot product (what dp4a / IMMA do).
# This is why weights are symmetric (z_w = 0): otherwise a z_w * sum_k q_x term appears that
# depends on the INPUT and must be computed per row at run time.
#
# TASK: quantize_bias(b, s_x, s_w) -> int32 array; int8_linear(q_x, z_x, q_w, q_b, m0, shift, z_y)
#   (int32 accumulate of (q_x - z_x) @ q_w.T + q_b, then requantize, given);
#   int8_linear_folded(...) -> same integers, with z_x folded into the bias as above.
# SAY IT: "In an int8 layer the products accumulate in int32, the bias is pre-quantized on the
# accumulator scale, and one fixed-point multiply per output channel brings it back to int8.
# The activation zero-point folds into the bias offline, so the inner loop is pure int8 dot
# products, and symmetric weights keep it that way."
import sys

from drillcheck import run_tests

import math

import numpy as np


def quantize_multiplier(m: float):
    """Given: drill 52."""
    f, e = math.frexp(m)
    m0 = round(f * 2 ** 31)
    if m0 == 2 ** 31:
        m0 //= 2
        e += 1
    return int(m0), int(-e)


def requantize(acc, m0, shift, zp_out: int) -> np.ndarray:
    """Given: drill 52."""
    acc = np.asarray(acc, dtype=np.int64)
    total = 31 + np.asarray(shift, dtype=np.int64)
    q = np.right_shift(acc * np.asarray(m0, dtype=np.int64) + np.left_shift(np.int64(1), total - 1), total)
    return np.clip(q + zp_out, -128, 127).astype(np.int32)


def quantize_bias(b, s_x: float, s_w) -> np.ndarray:
    # SOLUTION BEGIN
    return np.round(np.asarray(b, dtype=np.float64) / (s_x * np.asarray(s_w))).astype(np.int32)
    # SOLUTION END stub: return np.zeros(np.shape(b), dtype=np.int32)


def int8_linear(q_x, z_x, q_w, q_b, m0, shift, z_y) -> np.ndarray:
    # SOLUTION BEGIN
    x = np.asarray(q_x, dtype=np.int32) - z_x
    acc = x @ np.asarray(q_w, dtype=np.int32).T + np.asarray(q_b, dtype=np.int32)
    return requantize(acc, m0, shift, z_y)
    # SOLUTION END stub: return np.zeros((np.shape(q_x)[0], np.shape(q_w)[0]), dtype=np.int32)


def int8_linear_folded(q_x, z_x, q_w, q_b, m0, shift, z_y) -> np.ndarray:
    # SOLUTION BEGIN
    w = np.asarray(q_w, dtype=np.int32)
    bias = np.asarray(q_b, dtype=np.int32) - z_x * w.sum(axis=1)  # once per layer
    acc = np.asarray(q_x, dtype=np.int32) @ w.T + bias
    return requantize(acc, m0, shift, z_y)
    # SOLUTION END stub: return np.zeros((np.shape(q_x)[0], np.shape(q_w)[0]), dtype=np.int32)


def make_layer(seed, n=16, k=64, out=8):
    rng = np.random.default_rng(seed)
    x = rng.normal(0.5, 1.0, size=(n, k))
    w = rng.normal(size=(out, k)) * np.logspace(-1, 0, out)[:, None]
    b = rng.normal(size=out)
    s_x = (x.max() - x.min()) / 255
    z_x = int(np.round(-128 - x.min() / s_x))
    q_x = np.clip(np.round(x / s_x) + z_x, -128, 127).astype(np.int8)
    s_w = np.abs(w).max(1) / 127
    q_w = np.clip(np.round(w / s_w[:, None]), -127, 127).astype(np.int8)
    q_b = np.round(b / (s_x * s_w)).astype(np.int32)
    xd = (q_x.astype(np.float64) - z_x) * s_x
    y = xd @ (q_w * s_w[:, None]).T + q_b * s_x * s_w
    s_y = (y.max() - y.min()) / 255
    z_y = int(np.round(-128 - y.min() / s_y))
    want = np.clip(np.round(y / s_y) + z_y, -128, 127)
    pairs = [quantize_multiplier(float(s_x * sw / s_y)) for sw in s_w]
    m0 = np.array([p[0] for p in pairs], dtype=np.int64)
    sh = np.array([p[1] for p in pairs], dtype=np.int64)
    return dict(q_x=q_x, z_x=z_x, q_w=q_w, q_b=q_b, m0=m0, shift=sh, z_y=z_y, want=want, b=b, s_x=s_x, s_w=s_w)


def test_quantize_bias():
    L = make_layer(0)
    qb = np.asarray(quantize_bias(L["b"], L["s_x"], L["s_w"]))
    assert np.issubdtype(qb.dtype, np.integer) and np.array_equal(qb, L["q_b"])


def test_int8_linear_matches_float_within_one_lsb():
    for seed in range(3):
        L = make_layer(seed)
        got = np.asarray(int8_linear(L["q_x"], L["z_x"], L["q_w"], L["q_b"], L["m0"], L["shift"], L["z_y"]))
        assert got.shape == L["want"].shape
        diff = np.abs(got.astype(np.int64) - L["want"])
        assert diff.max() <= 1, f"seed {seed}: off by {diff.max()} codes; z_x subtracted? int32 accumulator?"


def test_accumulator_does_not_overflow():
    k = 512
    q_x = np.full((2, k), 100, dtype=np.int8)
    q_w = np.full((1, k), 100, dtype=np.int8)
    m0, shift = quantize_multiplier(1e-5)
    got = np.asarray(int8_linear(q_x, 0, q_w, np.zeros(1, np.int32), m0, shift, 0))
    assert got[0, 0] == round(512 * 100 * 100 * 1e-5), f"acc = 5,120,000 needs int32; got {got[0, 0]}"


def test_folded_equals_unfolded():
    for seed in range(3):
        L = make_layer(seed + 10)
        args = (L["q_x"], L["z_x"], L["q_w"], L["q_b"], L["m0"], L["shift"], L["z_y"])
        a, b = np.asarray(int8_linear(*args)), np.asarray(int8_linear_folded(*args))
        assert a.shape == b.shape and a.any(), "both must return the layer output"
        assert np.array_equal(a, b), "folding the zero-point term must give identical integers"


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "53_int8_linear"))
