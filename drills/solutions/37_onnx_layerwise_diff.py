# 37 ONNX surgery (2/3): expose intermediate tensors and find the first layer that diverges
# ---------------------------------------------------------------------------
# WHY: An int8 (or fp16, or TensorRT) model disagrees with FP32. Which layer? Make the
# intermediate tensors GRAPH OUTPUTS so the runtime returns them, run both models on the same
# input, and compare layer by layer: the first tensor where the error jumps is where to change
# the calibration or the precision (drills 50-54).
# A graph output needs a ValueInfoProto with a type AND a shape: run
#     onnx.shape_inference.infer_shapes(m).graph.value_info
# and append the inferred entry for each name (fall back to
# helper.make_tensor_value_info(name, TensorProto.FLOAT, None) if inference has none).
# Test: model b = model a with the LAST conv's weight scaled by 1.1, so
#     diff["c"] == 0, diff["r"] == 0, diff["Y0"] > 0   -> the problem is after r.
#
# TASK:
#   add_debug_outputs(model, names) -> ModelProto (a copy; skip names already outputs).
#   layerwise_diff(model_a, model_b, feeds, names) -> {name: max abs diff}: add the debug outputs
#     to both, run both with run_named (given), compare with float(np.abs(a - b).max()).
# SAY IT: "When the int8 engine disagreed with FP32, I exposed intermediate tensors as extra graph
# outputs, ran both models on the same inputs, and found the first layer where the error jumped.
# That tells me which layer needs another calibrator or higher precision."
import sys

from drillcheck import run_tests, skipped

try:
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper
except ImportError:
    sys.exit(skipped("37_onnx_layerwise_diff", "pip install onnx onnxruntime"))


def copy_model(model):
    m = onnx.ModelProto()
    m.CopyFrom(model)
    return m


def run_named(model, feeds, names):
    """Given: run with ONNX Runtime and return {name: array} for the requested outputs."""
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return dict(zip(names, sess.run(names, feeds)))


def add_debug_outputs(model, names):
    # SOLUTION BEGIN
    m = copy_model(model)
    inferred = {v.name: v for v in onnx.shape_inference.infer_shapes(m).graph.value_info}
    have = {o.name for o in m.graph.output}
    for name in names:
        if name in have:
            continue
        if name in inferred:
            m.graph.output.append(inferred[name])
        else:
            m.graph.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, None))
    return m
    # SOLUTION END stub: return copy_model(model)


def layerwise_diff(model_a, model_b, feeds, names):
    # SOLUTION BEGIN
    a = run_named(add_debug_outputs(model_a, names), feeds, names)
    b = run_named(add_debug_outputs(model_b, names), feeds, names)
    return {n: float(np.abs(a[n] - b[n]).max()) for n in names}
    # SOLUTION END stub: return {n: 0.0 for n in names}


def init(name, arr):
    return numpy_helper.from_array(np.asarray(arr, dtype=np.float32), name)


def build():
    rng = np.random.default_rng(0)
    nodes = [
        helper.make_node("Conv", ["X", "W", "B"], ["c"], name="conv", pads=[1, 1, 1, 1]),
        helper.make_node("BatchNormalization", ["c", "g", "be", "m", "v"], ["bn"], name="bn"),
        helper.make_node("Relu", ["bn"], ["r"], name="relu"),
        helper.make_node("Conv", ["r", "W2"], ["Y0"], name="conv2"),
    ]
    inits = [init("W", rng.normal(size=(4, 3, 3, 3))), init("B", rng.normal(size=4)),
             init("g", rng.uniform(0.5, 2, 4)), init("be", rng.normal(size=4)),
             init("m", rng.normal(size=4)), init("v", rng.uniform(0.2, 2, 4)),
             init("W2", rng.normal(size=(2, 4, 1, 1)))]
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 8, 8])],
                              [helper.make_tensor_value_info("Y0", TensorProto.FLOAT, [1, 2, 8, 8])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model


FEEDS = {"X": np.random.default_rng(1).normal(size=(1, 3, 8, 8)).astype(np.float32)}


def test_debug_outputs():
    m = build()
    dbg = add_debug_outputs(m, ["c", "r"])
    sess = ort.InferenceSession(dbg.SerializeToString(), providers=["CPUExecutionProvider"])
    outs = sess.run(None, FEEDS)
    assert len(outs) == 3, f"Y0 plus the two debug outputs; got {len(outs)}"
    assert outs[1].shape == (1, 4, 8, 8), "c has the conv's shape"
    assert np.all(outs[2] >= 0), "r is a ReLU output"
    assert len(m.graph.output) == 1, "work on a copy"


def test_layerwise_diff_finds_the_changed_layer():
    m = build()
    b = copy_model(m)
    for t in b.graph.initializer:
        if t.name == "W2":
            t.CopyFrom(init("W2", numpy_helper.to_array(t) * 1.1))
    diff = layerwise_diff(m, b, FEEDS, ["c", "r", "Y0"])
    assert diff["c"] == 0.0 and diff["r"] == 0.0 and diff["Y0"] > 1e-3, f"got {diff}"


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "37_onnx_layerwise_diff"))
