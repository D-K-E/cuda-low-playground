# 60 TensorRT: ONNX -> engine (fp32 / fp16, dynamic batch) -> run it on torch's GPU buffers
# ---------------------------------------------------------------------------
# WHY: TensorRT is the usual baseline a custom kernel has to beat. Its build step parses the
# ONNX graph, fuses layers (conv + bias + ReLU, like drills 12 and 38), picks the fastest kernel
# ("tactic") per layer by timing them on THIS GPU (drill 46's autotuning), and serialises the
# result as an engine. Steps (TensorRT 10 Python API):
#   logger = trt.Logger(trt.Logger.WARNING); builder = trt.Builder(logger)
#   network = builder.create_network(network_flags())            (given: explicit batch)
#   parser = trt.OnnxParser(network, logger); parser.parse(onnx bytes) -> False on error
#       (then print parser.get_error(i) for i < parser.num_errors)
#   config = builder.create_builder_config()
#   config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)
#   if fp16: config.set_flag(trt.BuilderFlag.FP16)               (fp16 kernels where it helps)
#   dynamic batch: profile = builder.create_optimization_profile();
#       profile.set_shape("input", min, opt, max); config.add_optimization_profile(profile)
#   config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED (so the inspector names layers)
#   builder.build_serialized_network(network, config) -> engine bytes (None on failure)
# Running: context.set_input_shape("input", shape); output shape = context.get_tensor_shape("output");
#   context.set_tensor_address(name, tensor.data_ptr()) for input and output (torch CUDA tensors
#   work as buffers); context.execute_async_v3(torch.cuda.current_stream().cuda_stream).
# Compare the engine's layer count with the ONNX node count: the difference is fusion.
#
# TASK: build_engine(onnx_path, fp16, max_batch=32) -> bytes (opt batch 1, min 1, max max_batch;
#   shapes (b, 3, 32, 32)); infer(context, x) -> float32 output tensor as above.
# SAY IT: "TensorRT parses the ONNX graph, fuses layers, times candidate kernels on the target GPU
# and serialises an engine; I build with an optimisation profile for the batch sizes I serve and
# fp16 where accuracy allows. Its numbers are the baseline my custom kernels have to beat, and
# the engine inspector shows what it fused and what it left alone."
import json
import os
import sys
import tempfile

from drillcheck import Skip, run_tests, skipped

try:
    import tensorrt as trt
    import torch
    from torch import nn
except ImportError:
    sys.exit(skipped("60_tensorrt_engine", "needs torch and tensorrt (pip install tensorrt)"))

LOGGER = trt.Logger(trt.Logger.WARNING)


def network_flags() -> int:
    """Given: explicit batch is the only mode in TensorRT 10 (flag 0); TensorRT 8 needs the flag."""
    if int(trt.__version__.split(".")[0]) >= 10:
        return 0
    return 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)


def build_engine(onnx_path: str, fp16: bool, max_batch: int = 32) -> bytes:
    # SOLUTION BEGIN
    builder = trt.Builder(LOGGER)
    network = builder.create_network(network_flags())
    parser = trt.OnnxParser(network, LOGGER)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 28)
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    profile = builder.create_optimization_profile()
    profile.set_shape("input", (1, 3, 32, 32), (1, 3, 32, 32), (max_batch, 3, 32, 32))
    config.add_optimization_profile(profile)
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("engine build failed")
    return bytes(serialized)
    # SOLUTION END stub: return b""


def infer(context, x):
    # SOLUTION BEGIN
    context.set_input_shape("input", tuple(x.shape))
    y = torch.empty(tuple(context.get_tensor_shape("output")), device="cuda", dtype=torch.float32)
    context.set_tensor_address("input", x.data_ptr())
    context.set_tensor_address("output", y.data_ptr())
    context.execute_async_v3(torch.cuda.current_stream().cuda_stream)
    return y
    # SOLUTION END stub: return torch.zeros(1, device="cuda")


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32)
        self.c2, self.b2 = nn.Conv2d(32, 64, 3, padding=1, stride=2), nn.BatchNorm2d(64)
        self.fc = nn.Linear(64, 10)

    def forward(self, x):
        x = torch.relu(self.b1(self.c1(x)))
        x = torch.relu(self.b2(self.c2(x)))
        return self.fc(x.mean((2, 3)))


STATE = {}


def setup():
    if "model" in STATE:
        return STATE
    torch.manual_seed(0)
    model = Net().cuda().eval()
    d = tempfile.mkdtemp()
    path = os.path.join(d, "net.onnx")
    torch.onnx.export(model, (torch.randn(2, 3, 32, 32, device="cuda"),), path, input_names=["input"],
                      output_names=["output"], dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}})
    runtime = trt.Runtime(LOGGER)
    STATE.update(model=model, path=path, runtime=runtime)
    for prec in ("fp32", "fp16"):
        blob = build_engine(path, fp16=(prec == "fp16"))
        assert blob, "build_engine must return the serialized engine"
        engine = runtime.deserialize_cuda_engine(blob)
        STATE[prec] = (engine, engine.create_execution_context())
    return STATE


def test_outputs_match_torch():
    if not torch.cuda.is_available():
        raise Skip("no GPU")
    s = setup()
    x = torch.randn(8, 3, 32, 32, device="cuda")
    with torch.no_grad():
        want = s["model"](x)
    y32 = infer(s["fp32"][1], x)
    y16 = infer(s["fp16"][1], x)
    torch.cuda.synchronize()
    assert y32.shape == want.shape, f"dynamic batch 8: got {tuple(y32.shape)}"
    assert torch.allclose(y32, want, atol=1e-3), f"fp32 engine max diff {(y32 - want).abs().max():.2e}"
    assert torch.allclose(y16, want, atol=5e-2), f"fp16 engine max diff {(y16 - want).abs().max():.2e}"
    print(f"  max |diff| vs torch: fp32 {(y32 - want).abs().max():.1e}, fp16 {(y16 - want).abs().max():.1e}")


def test_fusion_and_latency():
    if not torch.cuda.is_available():
        raise Skip("no GPU")
    import onnx
    s = setup()
    n_onnx = len(onnx.load(s["path"]).graph.node)
    engine, ctx = s["fp16"]
    info = json.loads(engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    layers = info.get("Layers", [])
    names = [ly["Name"] if isinstance(ly, dict) else str(ly) for ly in layers]
    print(f"  ONNX nodes {n_onnx} -> engine layers {len(layers)}")
    for nm in names[:6]:
        print(f"    {nm[:90]}")
    assert 0 < len(layers) < n_onnx, "TensorRT fuses: fewer engine layers than ONNX nodes"

    x = torch.randn(1, 3, 32, 32, device="cuda")
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def time_us(fn, reps=200):
        for _ in range(20):
            fn()
        torch.cuda.synchronize()
        a.record()
        for _ in range(reps):
            fn()
        b.record()
        torch.cuda.synchronize()
        return 1e3 * a.elapsed_time(b) / reps

    with torch.no_grad():
        t_torch = time_us(lambda: s["model"](x))
    t32 = time_us(lambda: infer(s["fp32"][1], x))
    t16 = time_us(lambda: infer(ctx, x))
    print(f"  batch 1: torch eager {t_torch:.0f} us, TensorRT fp32 {t32:.0f} us, fp16 {t16:.0f} us")


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "60_tensorrt_engine"))
