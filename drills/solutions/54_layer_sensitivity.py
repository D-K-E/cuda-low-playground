# 54 Quantization (8/8): per-layer sensitivity and a mixed-precision plan
# ---------------------------------------------------------------------------
# WHY: Quantizing everything to 4 (or 8) bits usually costs accuracy in a FEW layers. Find them
# and keep only those at higher precision:
#   sensitivity[layer] = MSE between the float output and the output with ONLY that layer's
#                        weights fake-quantized (per-row symmetric), everything else float
#   plan: the k most sensitive layers get `high` bits, the rest `low`
#   plan_error = MSE of the whole plan vs float: compare with "everything low"
# The test MLP (fc0..fc3, ReLU between) hides a trap: fc1's unit 0 is a dead ReLU (always 0), and
# fc2 has a weight of 25 on that input in every row. It carries no signal but sets every row's
# scale, so at 4 bits (scale 25/7 = 3.6) fc2's real weights (~0.2) all round to 0.
# -> fc2 is by far the most sensitive; one layer at 8 bits fixes most of the error.
# Same idea in practice: TensorRT layer precision constraints, ModelOpt / AIMET sensitivity
# analysis, keeping the first and last layers in fp16. Drill 37's layerwise diff finds them on
# a real model.
#
# TASK: forward(layers, x, bits=None) (bits: {name: nbits} for layers to fake-quantize, using
#   fq_weight given; ReLU after all but the last layer); layer_sensitivity(layers, x, bits=4) ->
#   {name: mse}; mixed_precision_plan(sens, k, low=4, high=8) -> {name: bits};
#   plan_error(layers, x, plan) -> float. Never modify `layers`.
# SAY IT: "I measure each layer's sensitivity by quantizing it alone and comparing to float, then
# keep the few sensitive ones at higher precision. Often one layer with an outlier weight or
# channel causes most of the loss, and keeping it at 8 bits or fp16 recovers most of the accuracy."
import copy
import sys

from drillcheck import run_tests

import numpy as np


def fq_weight(W, bits: int) -> np.ndarray:
    """Given: per-row symmetric fake quantization."""
    W = np.asarray(W, dtype=np.float64)
    qmax = 2 ** (bits - 1) - 1
    amax = np.abs(W).max(axis=1, keepdims=True)
    scale = np.where(amax > 0, amax / qmax, 1.0)
    return np.clip(np.round(W / scale), -qmax, qmax) * scale


def forward(layers, x, bits=None) -> np.ndarray:
    # SOLUTION BEGIN
    bits = bits or {}
    h = np.asarray(x, dtype=np.float64)
    for i, L in enumerate(layers):
        W = fq_weight(L["W"], bits[L["name"]]) if L["name"] in bits else L["W"]
        h = h @ np.asarray(W).T + L["b"]
        if i < len(layers) - 1:
            h = np.maximum(h, 0.0)
    return h
    # SOLUTION END stub: return np.zeros((len(x), len(layers[-1]["b"])))


def layer_sensitivity(layers, x, bits: int = 4) -> dict:
    # SOLUTION BEGIN
    ref = forward(layers, x)
    return {L["name"]: float(np.mean((forward(layers, x, {L["name"]: bits}) - ref) ** 2)) for L in layers}
    # SOLUTION END stub: return {L["name"]: 0.0 for L in layers}


def mixed_precision_plan(sens: dict, k: int, low: int = 4, high: int = 8) -> dict:
    # SOLUTION BEGIN
    top = set(sorted(sens, key=lambda n: sens[n], reverse=True)[:k])
    return {n: (high if n in top else low) for n in sens}
    # SOLUTION END stub: return {n: low for n in sens}


def plan_error(layers, x, plan: dict) -> float:
    # SOLUTION BEGIN
    return float(np.mean((forward(layers, x, plan) - forward(layers, x)) ** 2))
    # SOLUTION END stub: return 0.0


def ref_forward(layers, x, bits=None):
    bits = bits or {}
    h = x
    for i, L in enumerate(layers):
        W = fq_weight(L["W"], bits[L["name"]]) if L["name"] in bits else L["W"]
        h = h @ W.T + L["b"]
        if i < len(layers) - 1:
            h = np.maximum(h, 0)
    return h


def model(seed=0):
    rng = np.random.default_rng(seed)
    dims = [16, 32, 32, 32, 8]
    layers = []
    for i in range(4):
        W = rng.normal(size=(dims[i + 1], dims[i])) / np.sqrt(dims[i])
        layers.append({"name": f"fc{i}", "W": W, "b": rng.normal(size=dims[i + 1]) * 0.1})
    layers[1]["W"][0] = 0.0
    layers[1]["b"][0] = -1.0     # fc1 unit 0: dead ReLU
    layers[2]["W"][:, 0] = 25.0  # fc2: outlier weight on the dead input
    return layers, rng.normal(size=(256, 16))


def test_forward_float_and_quantized():
    layers, x = model()
    assert np.allclose(forward(layers, x), ref_forward(layers, x))
    assert np.allclose(forward(layers, x, {"fc1": 4}), ref_forward(layers, x, {"fc1": 4}))


def test_sensitivity_values_and_no_side_effects():
    layers, x = model()
    before = copy.deepcopy(layers)
    sens = layer_sensitivity(layers, x, bits=4)
    for L, B in zip(layers, before):
        assert np.array_equal(L["W"], B["W"]), "layer_sensitivity must not modify the layers"
    ref = ref_forward(before, x)
    for L in before:
        want = np.mean((ref_forward(before, x, {L["name"]: 4}) - ref) ** 2)
        assert abs(sens[L["name"]] - want) <= 1e-9 * max(1, want), f"{L['name']}: one layer at a time"
    assert max(sens, key=sens.get) == "fc2", f"fc2 has the outlier; got {sens}"
    print("  4-bit sensitivity: " + ", ".join(f"{k} {v:.2e}" for k, v in sens.items()))


def test_plan_and_its_error():
    layers, x = model()
    sens = layer_sensitivity(layers, x, bits=4)
    plan = mixed_precision_plan(sens, k=1)
    assert plan == {"fc0": 4, "fc1": 4, "fc2": 8, "fc3": 4}, f"got {plan}"
    all_low = {L["name"]: 4 for L in layers}
    e_plan, e_low = plan_error(layers, x, plan), plan_error(layers, x, all_low)
    assert e_plan < e_low
    want = np.mean((ref_forward(layers, x, plan) - ref_forward(layers, x)) ** 2)
    assert abs(e_plan - want) <= 1e-9 * max(1, want)
    plan2 = mixed_precision_plan(sens, k=2, low=2, high=16)
    assert sorted(plan2.values()) == [2, 2, 16, 16] and plan2["fc2"] == 16
    print(f"  all 4-bit MSE {e_low:.2e}; fc2 at 8-bit {e_plan:.2e}")


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "54_layer_sensitivity"))
