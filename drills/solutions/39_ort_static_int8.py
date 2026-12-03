# 39 Deployment: PyTorch -> ONNX -> static int8 (QDQ) with ONNX Runtime
# ---------------------------------------------------------------------------
# WHY: The standard post-training quantization (PTQ) path, the one TensorRT also takes:
#   1. export:    torch.onnx.export, opset 17, named input/output, a DYNAMIC batch axis
#                 (dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}}).
#   2. calibrate: run a few hundred representative inputs through the model to record each
#                 activation's range (a CalibrationDataReader hands them over one batch at a time:
#                 get_next() returns {"input": batch}, then None when done).
#   3. quantize:  insert QuantizeLinear/DequantizeLinear (QDQ) pairs: per-channel int8 weights,
#                 per-tensor int8 activations (drills 47-49). The graph still says "Conv" between
#                 Q/DQ pairs; the runtime (ORT, TensorRT) fuses each pattern into an int8 kernel.
#                 QDQ is also exactly what QAT exports, so the deployment path is the same.
#   4. report:    file size, agreement with FP32 on the same inputs, latency (drill 40).
#
# TASK:
#   export(model, x, path): model.eval(); torch.onnx.export(model, (x,), path, opset_version=17,
#       input_names=["input"], output_names=["output"], dynamic_axes=...); return path.
#   CalibReader(CalibrationDataReader): __init__(batches) keeps an iterator over the list;
#       get_next() -> {"input": float32 batch} or None.
#   quantize_int8(fp32_path, int8_path, batches): quantize_static(fp32_path, int8_path, CalibReader(batches),
#       quant_format=QuantFormat.QDQ, per_channel=True, weight_type=QuantType.QInt8,
#       activation_type=QuantType.QInt8); return int8_path.
#   count_qdq(path) -> number of QuantizeLinear + DequantizeLinear nodes.
# SAY IT: "Static PTQ: export with a dynamic batch axis, run a calibration set to collect activation
# ranges, insert QDQ pairs with per-channel weights, and let the runtime fuse them into int8
# kernels. Then I report size, agreement with FP32 on the same data, and latency percentiles."
import os
import sys
import tempfile

from drillcheck import run_tests, skipped

try:
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
except ImportError:
    sys.exit(skipped("39_ort_static_int8", "needs torch, onnx, onnxruntime"))


def export(model, x, path):
    # SOLUTION BEGIN
    model.eval()
    torch.onnx.export(model, (x,), path, opset_version=17, input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}})
    return path
    # SOLUTION END stub: return path


class CalibReader(CalibrationDataReader):
    def __init__(self, batches):
        # SOLUTION BEGIN
        self._it = iter(list(batches))
        # SOLUTION END stub: pass

    def get_next(self):
        # SOLUTION BEGIN
        b = next(self._it, None)
        return None if b is None else {"input": np.asarray(b, dtype=np.float32)}
        # SOLUTION END stub: return None


def quantize_int8(fp32_path, int8_path, batches):
    # SOLUTION BEGIN
    quantize_static(fp32_path, int8_path, CalibReader(batches), quant_format=QuantFormat.QDQ,
                    per_channel=True, weight_type=QuantType.QInt8, activation_type=QuantType.QInt8)
    return int8_path
    # SOLUTION END stub: return int8_path


def count_qdq(path) -> int:
    # SOLUTION BEGIN
    return sum(n.op_type in ("QuantizeLinear", "DequantizeLinear") for n in onnx.load(path).graph.node)
    # SOLUTION END stub: return 0


# Given.
def session(path, threads: int = 1):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = threads
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def agreement(sess_a, sess_b, xs) -> float:
    a = sess_a.run(None, {"input": xs.astype(np.float32)})[0].argmax(-1)
    b = sess_b.run(None, {"input": xs.astype(np.float32)})[0].argmax(-1)
    return float(np.mean(a == b))


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = torch.nn.Conv2d(3, 32, 3, padding=1)
        self.c2 = torch.nn.Conv2d(32, 64, 3, padding=1, stride=2)
        self.fc = torch.nn.Linear(64, 10)

    def forward(self, x):
        x = torch.relu(self.c1(x))
        x = torch.relu(self.c2(x))
        return self.fc(x.mean((2, 3)))


DIR = tempfile.mkdtemp()
FP32, INT8 = os.path.join(DIR, "fp32.onnx"), os.path.join(DIR, "int8.onnx")
XS = np.random.default_rng(0).normal(size=(64, 3, 16, 16)).astype(np.float32)


def build():
    if not os.path.exists(INT8):
        torch.manual_seed(0)
        export(Net(), torch.from_numpy(XS[:2]), FP32)
        quantize_int8(FP32, INT8, [XS[i:i + 8] for i in range(0, 32, 8)])
    assert os.path.exists(INT8), "export and quantize_int8 must write their files"


def test_calib_reader():
    r = CalibReader([XS[:2], XS[2:4]])
    a, b, c = r.get_next(), r.get_next(), r.get_next()
    assert a is not None and set(a) == {"input"} and a["input"].dtype == np.float32, f"got {a}"
    assert np.array_equal(b["input"], XS[2:4]) and c is None, "one batch per call, then None"


def test_export_dynamic_batch():
    build()
    out = session(FP32).run(None, {"input": XS[:5]})[0]
    assert out.shape == (5, 10), "dynamic batch axis: batch 5 works although we exported with batch 2"


def test_quantized_model():
    build()
    assert count_qdq(INT8) > 0, "QDQ format: QuantizeLinear/DequantizeLinear pairs in the graph"
    assert count_qdq(FP32) == 0
    nodes = onnx.load(INT8).graph.node
    ops = [n.op_type for n in nodes]
    assert "QLinearConv" not in ops and "Conv" in ops, "QDQ keeps float Conv between Q/DQ pairs"
    dq_out = {o for n in nodes if n.op_type == "DequantizeLinear" for o in n.output}
    assert any(n.op_type == "Conv" and n.input[1] in dq_out for n in nodes), "conv weights come through DequantizeLinear"
    small = os.path.getsize(INT8) < 0.6 * os.path.getsize(FP32)
    assert small, "int8 weights: the file should shrink"
    print(f"  fp32 {os.path.getsize(FP32) / 1024:.0f} KB -> int8 {os.path.getsize(INT8) / 1024:.0f} KB")


def test_agreement():
    build()
    agree = agreement(session(FP32), session(INT8), XS[32:])
    assert agree >= 0.8, f"int8 agrees with FP32 on only {agree:.2f} of the samples"
    print(f"  top-1 agreement int8 vs fp32: {agree:.2f}")


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "39_ort_static_int8"))
