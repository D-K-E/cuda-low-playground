# 31 Fold BatchNorm into the preceding conv: a per-channel affine map absorbed into the weights
# ---------------------------------------------------------------------------
# WHY: At inference BatchNorm uses fixed running statistics, so
#     BN(y) = gamma * (y - mean) / sqrt(var + eps) + beta
# is a per-channel scale and shift. y = conv(x, w) + b is linear in w and b, so the two collapse
# into ONE conv:
#     s  = gamma / sqrt(var + eps)                (one number per output channel)
#     w' = w * s[:, None, None, None]             (scale every weight of output channel o by s[o])
#     b' = (b - mean) * s + beta                  (b = 0 if the conv has no bias)
# Trace, one channel: gamma = 2, var + eps = 4 (s = 1), mean = 3, beta = 1, b = 5:
#     BN(conv + 5) = 1 * (conv + 5 - 3) + 1 = conv + 3   ->  w' = w, b' = (5 - 3) * 1 + 1 = 3
# Zero cost at run time: a whole kernel (and a pass over the activation) disappears. Do it
# BEFORE quantization: folding changes the weights, and per-channel weight ranges can widen,
# one more reason for per-channel scales (drill 49).
#
# TASK: fold_bn(w, b, gamma, beta, mean, var, eps=1e-5) -> (w', b') with the formulas above.
#   w is (O, C, kh, kw); b may be None; gamma, beta, mean, var are (O,).
# SAY IT: "At inference BatchNorm is a per-channel scale and shift, so I fold it into the previous
# conv's weights and bias: the BN kernel disappears for free. It has to happen before
# quantization, because it changes the weights you would calibrate."
import sys

import numpy as np

import ir
from drillcheck import run_tests


def fold_bn(w, b, gamma, beta, mean, var, eps=1e-5):
    # SOLUTION BEGIN
    s = np.asarray(gamma) / np.sqrt(np.asarray(var) + eps)
    w2 = np.asarray(w) * s[:, None, None, None]
    b0 = np.zeros(len(s)) if b is None else np.asarray(b)
    return w2, (b0 - mean) * s + beta
    # SOLUTION END stub: return np.asarray(w), (np.zeros(len(gamma)) if b is None else np.asarray(b))


def bn_ref(y, g, be, m, v, eps):
    c = lambda a: a.reshape(1, -1, 1, 1)
    return c(g) * (y - c(m)) / np.sqrt(c(v) + eps) + c(be)


def test_fold_bn_numeric():
    rng = np.random.default_rng(1)
    w, b = rng.normal(size=(5, 2, 3, 3)), rng.normal(size=5)
    g, be, m, v = rng.uniform(0.5, 2, 5), rng.normal(size=5), rng.normal(size=5), rng.uniform(0.1, 2, 5)
    x = rng.normal(size=(1, 2, 6, 6))
    ref = bn_ref(ir.conv2d(x, w, b, 1, 1), g, be, m, v, 1e-5)
    w2, b2 = fold_bn(w, b, g, be, m, v)
    assert np.allclose(ir.conv2d(x, w2, b2, 1, 1), ref), "conv(x, w', b') must equal BN(conv(x, w, b))"


def test_no_conv_bias():
    rng = np.random.default_rng(2)
    w = rng.normal(size=(5, 2, 3, 3))
    g, be, m, v = rng.uniform(0.5, 2, 5), rng.normal(size=5), rng.normal(size=5), rng.uniform(0.1, 2, 5)
    x = rng.normal(size=(1, 2, 6, 6))
    ref = bn_ref(ir.conv2d(x, w, None, 1, 1), g, be, m, v, 1e-3)
    w3, b3 = fold_bn(w, None, g, be, m, v, eps=1e-3)
    assert np.allclose(ir.conv2d(x, w3, b3, 1, 1), ref), "no conv bias: treat b as 0 (and use eps)"


def test_trace_from_header():
    w = np.ones((1, 1, 1, 1))
    w2, b2 = fold_bn(w, np.array([5.0]), np.array([2.0]), np.array([1.0]), np.array([3.0]),
                     np.array([4.0]), eps=0.0)
    assert np.allclose(w2, 1.0) and np.allclose(b2, [3.0]), f"got w' {w2.ravel()}, b' {b2}"


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "31_fold_batchnorm"))
