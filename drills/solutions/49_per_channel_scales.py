# 49 Quantization (3/8): per-channel weight scales
# ---------------------------------------------------------------------------
# WHY: Output channels of a layer differ in range by 10-100x (more after BN folding, drill 31).
# With ONE scale for the tensor, the small channels are crushed to a few codes:
#     channel ranges 0.01 and 10 -> per-tensor scale 10/127 = 0.079: the 0.01 channel rounds to 0
# Per-channel: one symmetric scale per slice along the output-channel axis (axis 0 for a conv
# weight (O, I, kh, kw) or a linear weight (out, in)):
#     scale[o] = max |w[o, ...]| / qmax        (1.0 for an all-zero channel)
# It costs nothing in the kernel: the scale multiplies each OUTPUT column once (drill 17 applies
# sw[row] after the int32 sum). Activations stay per-tensor, because a per-channel activation
# scale would sit inside the sum over k and couldn't be factored out.
#
# TASK: per_channel_scales(w, axis=0, bits=8) -> (w.shape[axis],) array: reduce |w| with max over
#   every axis except `axis`; fake_quant_per_channel(w, axis=0, bits=8): reshape the scales to
#   broadcast along `axis`, then clip(round(w / s), -qmax, qmax) * s.
# SAY IT: "Weights get one scale per output channel, because channel ranges differ by orders of
# magnitude and one scale would crush the small ones. It's free at run time: each output is
# rescaled once after the integer accumulation. Activations stay per-tensor."
import sys

from drillcheck import run_tests

import numpy as np


def per_channel_scales(w, axis: int = 0, bits: int = 8) -> np.ndarray:
    # SOLUTION BEGIN
    w = np.asarray(w, dtype=np.float64)
    axis %= w.ndim
    other = tuple(i for i in range(w.ndim) if i != axis)
    amax = np.abs(w).max(axis=other)
    qmax = 2 ** (bits - 1) - 1
    return np.where(amax > 0, amax / qmax, 1.0)
    # SOLUTION END stub: return np.ones(np.shape(w)[axis])


def fake_quant_per_channel(w, axis: int = 0, bits: int = 8) -> np.ndarray:
    # SOLUTION BEGIN
    w = np.asarray(w, dtype=np.float64)
    axis %= w.ndim
    shape = [1] * w.ndim
    shape[axis] = -1
    s = per_channel_scales(w, axis, bits).reshape(shape)
    qmax = 2 ** (bits - 1) - 1
    return np.clip(np.round(w / s), -qmax, qmax) * s
    # SOLUTION END stub: return np.zeros(np.shape(w))


def fake_quant_per_tensor(w, bits=8):
    """Given: one symmetric scale for the whole tensor."""
    qmax = 2 ** (bits - 1) - 1
    s = np.abs(w).max() / qmax
    return np.clip(np.round(w / s), -qmax, qmax) * s


def test_per_channel_scales_shape_and_values():
    rng = np.random.default_rng(1)
    w = rng.normal(size=(4, 3, 3, 3)) * np.array([0.01, 0.1, 1.0, 10.0])[:, None, None, None]
    s = np.asarray(per_channel_scales(w, 0, 8))
    assert s.shape == (4,), f"got shape {s.shape}"
    assert np.allclose(s, np.abs(w).reshape(4, -1).max(1) / 127)
    lin = rng.normal(size=(5, 7))
    s1 = np.asarray(per_channel_scales(lin, 1, 8))
    assert s1.shape == (7,) and np.allclose(s1, np.abs(lin).max(0) / 127), "axis=1: one scale per column"


def test_per_channel_beats_per_tensor():
    w = np.random.default_rng(2).normal(size=(8, 16)) * np.logspace(-2, 1, 8)[:, None]
    pc = fake_quant_per_channel(w, 0, 8)
    pt = fake_quant_per_tensor(w, 8)
    assert pc.shape == w.shape
    small = slice(0, 4)  # the small channels are where per-tensor hurts
    e_pc = np.abs(pc[small] - w[small]).mean()
    e_pt = np.abs(pt[small] - w[small]).mean()
    assert e_pc < e_pt / 10, f"per-channel error {e_pc:.2e} vs per-tensor {e_pt:.2e}"
    print(f"  mean |error| on the 4 smallest channels: per-tensor {e_pt:.2e}, per-channel {e_pc:.2e}")


def test_per_channel_zero_channel():
    w = np.zeros((3, 4))
    w[1] = [1.0, -2.0, 0.5, 0.0]
    s = np.asarray(per_channel_scales(w, 0, 8))
    assert s[0] == 1.0 and s[2] == 1.0 and abs(s[1] - 2 / 127) < 1e-12, f"got {s}"
    y = fake_quant_per_channel(w, 0, 8)
    assert np.all(y[0] == 0) and np.all(y[2] == 0)


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "49_per_channel_scales"))
