# 38 ONNX surgery (3/3): let ONNX Runtime optimise the graph, then look at what it did
# ---------------------------------------------------------------------------
# WHY: Before writing a custom kernel, know what the runtime already fuses. ONNX Runtime applies
# graph optimisations when it creates a session, at a chosen level:
#     basic     constant folding, redundant-node removal (Identity, ...), safe fusions (Conv+BN, Conv+Add)
#     extended  fusions into ORT's own kernels (Conv+activation, GELU, LayerNorm, attention, ...)
#     all       plus layout changes (NCHWc) for the CPU
# SessionOptions.optimized_model_filepath makes it WRITE the optimised model, so you can inspect
# it (op counts, which fusions fired, what's left for you). TensorRT's equivalent is the layer
# fusion report in the engine build log / `trtexec --verbose`.
#
# TASK: ort_optimize(model, level) -> ModelProto:
#   so = ort.SessionOptions(); so.graph_optimization_level = LEVELS[level];
#   so.optimized_model_filepath = <a file in a tempfile.TemporaryDirectory()>;
#   ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"]);
#   return onnx.load(that file).
# SAY IT: "Before writing a custom kernel I check what the runtime already does: ONNX Runtime can
# write out its optimised graph, and TensorRT logs its fused layers. Whatever is still a chain of
# small elementwise ops after that is where my kernel pays off."
import os
import sys
import tempfile

from drillcheck import run_tests, skipped

try:
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper
except ImportError:
    sys.exit(skipped("38_ort_optimizer", "pip install onnx onnxruntime"))

LEVELS = {"basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
          "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED}


def ort_optimize(model, level="extended"):
    # SOLUTION BEGIN
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "opt.onnx")
        so = ort.SessionOptions()
        so.graph_optimization_level = LEVELS[level]
        so.optimized_model_filepath = path
        ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])
        return onnx.load(path)
    # SOLUTION END stub: return model


def init(name, arr):
    return numpy_helper.from_array(np.asarray(arr, dtype=np.float32), name)


def build():
    rng = np.random.default_rng(0)
    nodes = [
        helper.make_node("Conv", ["X", "W", "B"], ["c"], name="conv", pads=[1, 1, 1, 1]),
        helper.make_node("BatchNormalization", ["c", "g", "be", "m", "v"], ["bn"], name="bn"),
        helper.make_node("Relu", ["bn"], ["r"], name="relu"),
        helper.make_node("Identity", ["r"], ["r_id"], name="id1"),
        helper.make_node("Conv", ["r_id", "W2"], ["Y0"], name="conv2"),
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


def test_ort_optimize_fuses_batchnorm():
    m = build()
    opt = ort_optimize(m, "extended")
    ops = [n.op_type for n in opt.graph.node]
    assert "BatchNormalization" not in ops, f"ORT folds BN into the conv; got {ops}"
    assert "Identity" not in ops, f"and removes the Identity; got {ops}"
    basic = ort_optimize(m, "basic")
    assert "BatchNormalization" not in [n.op_type for n in basic.graph.node], "BN folding is a basic-level fusion"
    print(f"  original {[n.op_type for n in m.graph.node]}")
    print(f"  basic    {[n.op_type for n in basic.graph.node]}")
    print(f"  extended {ops}")


def test_same_outputs():
    m = build()
    x = {"X": np.random.default_rng(1).normal(size=(1, 3, 8, 8)).astype(np.float32)}
    run = lambda mm: ort.InferenceSession(mm.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, x)[0]
    assert np.allclose(run(ort_optimize(m)), run(m), atol=1e-4), "optimisation must not change the result"


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "38_ort_optimizer"))
