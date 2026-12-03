# 36 ONNX surgery (1/3): dead-node elimination on a real ModelProto
# ---------------------------------------------------------------------------
# WHY: Drill 28 on the actual file format that TensorRT, ONNX Runtime and vendor compilers take
# in. An onnx.ModelProto holds:
#     model.graph.node         NodeProtos: op_type, name, input[], output[] (tensor names)
#     model.graph.initializer  TensorProtos (.name): the weights
#     model.graph.input/output ValueInfoProtos (.name + type and shape)
# Two protobuf habits: work on a COPY (m = onnx.ModelProto(); m.CopyFrom(model)), and rebuild
# repeated fields with  del field[:]; field.extend(kept)  (no slice assignment). An empty string
# in node.input means "optional input not given": skip it. A dropped initializer may also be
# listed in graph.input (older exporters do that): drop that entry too, or the checker fails.
# The result must pass onnx.checker.check_model. (This is the "dead-node elimination on ONNX
# graphs" line: exports carry training branches, debug heads, unused weights.)
#
# TASK: dead_node_elimination(model) -> ModelProto: producer = {tensor: node};
#   walk back from [o.name for o in graph.output] (as in drill 28, using id(node) to mark live);
#   keep live nodes in order; drop initializers not in `needed` and the graph.input entries with
#   those names. (copy_model and replace are given.)
# SAY IT: "On a real ONNX model I walk back from the graph outputs through the producers, keep the
# live nodes, drop the weights nothing live reads, and run the ONNX checker. Exports often carry
# dead branches and unused weights that make the file and the engine build bigger."
import sys

from drillcheck import run_tests, skipped

try:
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper
except ImportError:
    sys.exit(skipped("36_onnx_dead_nodes", "pip install onnx onnxruntime"))


def copy_model(model):
    m = onnx.ModelProto()
    m.CopyFrom(model)
    return m


def replace(field, items):
    items = list(items)
    del field[:]
    field.extend(items)


def dead_node_elimination(model):
    # SOLUTION BEGIN
    m = copy_model(model)
    g = m.graph
    producer = {t: n for n in g.node for t in n.output}
    needed, live, stack = set(), set(), [o.name for o in g.output]
    while stack:
        t = stack.pop()
        if t in needed:
            continue
        needed.add(t)
        n = producer.get(t)
        if n is not None and id(n) not in live:
            live.add(id(n))
            stack.extend(i for i in n.input if i)
    replace(g.node, [n for n in g.node if id(n) in live])
    dead_inits = {i.name for i in g.initializer if i.name not in needed}
    replace(g.initializer, [i for i in g.initializer if i.name not in dead_inits])
    replace(g.input, [i for i in g.input if i.name not in dead_inits])
    return m
    # SOLUTION END stub: return copy_model(model)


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
        helper.make_node("Conv", ["X", "Wd"], ["d1"], name="dead_conv"),
        helper.make_node("Relu", ["d1"], ["d2"], name="dead_relu"),
    ]
    inits = [init("W", rng.normal(size=(4, 3, 3, 3))), init("B", rng.normal(size=4)),
             init("g", rng.uniform(0.5, 2, 4)), init("be", rng.normal(size=4)),
             init("m", rng.normal(size=4)), init("v", rng.uniform(0.2, 2, 4)),
             init("W2", rng.normal(size=(2, 4, 1, 1))), init("Wd", rng.normal(size=(2, 3, 1, 1)))]
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 8, 8])],
                              [helper.make_tensor_value_info("Y0", TensorProto.FLOAT, [1, 2, 8, 8])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


def run(model, feeds):
    s = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    return s.run(None, feeds)


FEEDS = {"X": np.random.default_rng(1).normal(size=(1, 3, 8, 8)).astype(np.float32)}


def test_dead_node_elimination():
    m = build()
    d = dead_node_elimination(m)
    onnx.checker.check_model(d)
    got = sorted(n.name for n in d.graph.node)
    assert got == ["bn", "conv", "conv2", "id1", "relu"], f"got {got}"
    assert "Wd" not in {i.name for i in d.graph.initializer}, "drop initializers only dead nodes read"
    assert len(m.graph.node) == 7, "work on a copy"
    assert np.allclose(run(d, FEEDS)[0], run(m, FEEDS)[0], atol=1e-5)


def test_initializer_listed_as_graph_input():
    m = build()
    m.graph.input.append(helper.make_tensor_value_info("Wd", TensorProto.FLOAT, [2, 3, 1, 1]))
    d = dead_node_elimination(m)
    assert "Wd" not in {i.name for i in d.graph.input}, "drop the graph.input entry of a dropped weight"
    assert [i.name for i in d.graph.input] == ["X"]
    onnx.checker.check_model(d)


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "36_onnx_dead_nodes"))
