# 59 Profiling: read Nsight Compute counters instead of guessing (and the Nsight Systems step before it)
# ---------------------------------------------------------------------------
# WHY: Every drill so far timed kernels with events. A profiler tells you WHY a kernel is slow.
# The workflow:
#   1. Nsight Systems, whole program timeline:  nsys profile --stats=true ./app
#      gaps between kernels (launch-bound? -> drill 06), copies not overlapped (07), CPU stalls.
#   2. Nsight Compute, one hot kernel's counters:  ncu --metrics <list> --csv --print-units base ./app
#      compare each number with its limit:
#        gpu__time_duration.sum                                   ns
#        dram__bytes_read.sum + dram__bytes_write.sum             bytes -> / time = achieved GB/s vs peak
#        l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum           32-byte sectors loaded
#        l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum          load instructions (per warp)
#            sectors / request: 4 = a warp's 32 floats in 128 contiguous bytes (drill 01 good case),
#            32 = every lane in a different sector (drill 01 bad case)
#        smsp__thread_inst_executed_per_inst_executed.ratio       active lanes per warp instruction:
#            32 = no divergence; ~16 = half the lanes masked (drill 55)
#        sm__warps_active.avg.pct_of_peak_sustained_active        achieved occupancy (drill 05)
# ncu's CSV has one row per (kernel launch, metric): columns "Kernel Name", "Metric Name",
# "Metric Value". Values can carry thousands separators ("33,554,432"); the program's own output and
# "==PROF==" lines are mixed into the same stream, so skip everything before the header row.
# --print-units base keeps units fixed (ns, byte) instead of auto-scaling to us / MB.
# On Colab the counters usually work; if ncu reports ERR_NVGPUCTRPERM the GPU's counters are locked
# and the live test is skipped (the parser test still runs).
#
# TASK: parse_ncu_csv(text) -> {kernel: {metric: float}}: start at the first line that contains
#   "Metric Name" (the header), read the rest with csv.DictReader; kernel = "Kernel Name" up to
#   the first "(" (stripped); value = float(value with "," removed), skip rows whose value doesn't
#   parse ("n/a"). If a kernel appears in several launches, the last one wins.
#   summarize(m) -> {"us": time / 1e3, "gbs": (dram read + write bytes) / time_ns,
#   "sectors_per_request": sectors / requests, "lanes_per_inst": the ratio metric}.
# SAY IT: "I start with Nsight Systems to see where the time goes on the timeline, then Nsight
# Compute on the hot kernel: achieved bandwidth against peak, sectors per request for coalescing,
# active lanes per instruction for divergence, and occupancy. Each number points to one fix."
import csv
import io
import os
import shutil
import subprocess
import sys
import tempfile

from drillcheck import Skip, run_tests

METRICS = ["gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum",
           "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
           "smsp__thread_inst_executed_per_inst_executed.ratio",
           "sm__warps_active.avg.pct_of_peak_sustained_active"]


def parse_ncu_csv(text: str) -> dict:
    # SOLUTION BEGIN
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if "Metric Name" in ln), None)
    if start is None:
        return {}
    out: dict = {}
    for row in csv.DictReader(io.StringIO("\n".join(lines[start:]))):
        name = (row.get("Kernel Name") or "").split("(")[0].strip()
        metric = row.get("Metric Name")
        try:
            value = float((row.get("Metric Value") or "").replace(",", ""))
        except ValueError:
            continue
        if name and metric:
            out.setdefault(name, {})[metric] = value
    return out
    # SOLUTION END stub: return {}


def summarize(m: dict) -> dict:
    # SOLUTION BEGIN
    t = m["gpu__time_duration.sum"]
    return {"us": t / 1e3,
            "gbs": (m["dram__bytes_read.sum"] + m["dram__bytes_write.sum"]) / t,
            "sectors_per_request": m["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"]
            / m["l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum"],
            "lanes_per_inst": m["smsp__thread_inst_executed_per_inst_executed.ratio"]}
    # SOLUTION END stub: return {}


SAMPLE = '''==PROF== Connected to process 4242 (/tmp/app)
==PROF== Profiling "copy_coalesced" - 0: 0%....50%....100% - 9 passes
program says: done
==PROF== Disconnected from process 4242
"ID","Process ID","Process Name","Host Name","Kernel Name","Context","Stream","Block Size","Grid Size","Device","CC","Section Name","Metric Name","Metric Unit","Metric Value"
"0","4242","app","127.0.0.1","copy_coalesced(const float *, float *, int, int)","1","7","(256, 1, 1)","(16384, 1, 1)","0","7.5","Command line profiler metrics","dram__bytes_read.sum","byte","16,793,600"
"0","4242","app","127.0.0.1","copy_coalesced(const float *, float *, int, int)","1","7","(256, 1, 1)","(16384, 1, 1)","0","7.5","Command line profiler metrics","dram__bytes_write.sum","byte","16,777,216"
"0","4242","app","127.0.0.1","copy_coalesced(const float *, float *, int, int)","1","7","(256, 1, 1)","(16384, 1, 1)","0","7.5","Command line profiler metrics","gpu__time_duration.sum","ns","130,112"
"0","4242","app","127.0.0.1","copy_coalesced(const float *, float *, int, int)","1","7","(256, 1, 1)","(16384, 1, 1)","0","7.5","Command line profiler metrics","l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum","","131,072"
"0","4242","app","127.0.0.1","copy_coalesced(const float *, float *, int, int)","1","7","(256, 1, 1)","(16384, 1, 1)","0","7.5","Command line profiler metrics","l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum","sector","524,288"
"0","4242","app","127.0.0.1","copy_coalesced(const float *, float *, int, int)","1","7","(256, 1, 1)","(16384, 1, 1)","0","7.5","Command line profiler metrics","smsp__thread_inst_executed_per_inst_executed.ratio","","32"
"0","4242","app","127.0.0.1","copy_coalesced(const float *, float *, int, int)","1","7","(256, 1, 1)","(16384, 1, 1)","0","7.5","Command line profiler metrics","sm__warps_active.avg.pct_of_peak_sustained_active","%","88.41"
"1","4242","app","127.0.0.1","copy_strided(const float *, float *, int, int)","1","7","(256, 1, 1)","(16384, 1, 1)","0","7.5","Command line profiler metrics","dram__bytes_read.sum","byte","134,217,728"
"1","4242","app","127.0.0.1","copy_strided(const float *, float *, int, int)","1","7","(256, 1, 1)","(16384, 1, 1)","0","7.5","Command line profiler metrics","dram__bytes_write.sum","byte","16,777,216"
"1","4242","app","127.0.0.1","copy_strided(const float *, float *, int, int)","1","7","(256, 1, 1)","(16384, 1, 1)","0","7.5","Command line profiler metrics","gpu__time_duration.sum","ns","1,040,896"
"1","4242","app","127.0.0.1","copy_strided(const float *, float *, int, int)","1","7","(256, 1, 1)","(16384, 1, 1)","0","7.5","Command line profiler metrics","l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum","","131,072"
"1","4242","app","127.0.0.1","copy_strided(const float *, float *, int, int)","1","7","(256, 1, 1)","(16384, 1, 1)","0","7.5","Command line profiler metrics","l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum","sector","4,194,304"
"1","4242","app","127.0.0.1","copy_strided(const float *, float *, int, int)","1","7","(256, 1, 1)","(16384, 1, 1)","0","7.5","Command line profiler metrics","smsp__thread_inst_executed_per_inst_executed.ratio","","32"
"1","4242","app","127.0.0.1","copy_strided(const float *, float *, int, int)","1","7","(256, 1, 1)","(16384, 1, 1)","0","7.5","Command line profiler metrics","sm__warps_active.avg.pct_of_peak_sustained_active","%","n/a"
'''

# Given: the program we profile. Drill 01's two access patterns plus drill 55's divergent branch.
APP = r"""
#include <cstdio>
__global__ void copy_coalesced(const float* in, float* out, int R, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < R * C) out[i] = in[i];
}
__global__ void copy_strided(const float* in, float* out, int R, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // lane walks rows: addresses C floats apart
    if (i < R * C) { int r = i % R, c = i / R; out[r * C + c] = in[r * C + c]; }
}
__device__ float spin(float x, float a) { for (int k = 0; k < 64; ++k) x = x * a + 0.001f; return x; }
__global__ void branch_divergent(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (i & 1) ? spin(in[i], 0.999f) : spin(in[i], 1.001f);
}
__global__ void branch_uniform(const float* in, float* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = ((i >> 5) & 1) ? spin(in[i], 0.999f) : spin(in[i], 1.001f);
}
int main() {
    const int R = 2048, C = 2048, n = R * C;
    float *a, *b;
    cudaMalloc(&a, n * sizeof(float)); cudaMalloc(&b, n * sizeof(float));
    cudaMemset(a, 0, n * sizeof(float));
    copy_coalesced<<<n / 256, 256>>>(a, b, R, C);
    copy_strided<<<n / 256, 256>>>(a, b, R, C);
    branch_divergent<<<n / 256, 256>>>(a, b, n);
    branch_uniform<<<n / 256, 256>>>(a, b, n);
    cudaDeviceSynchronize();
    printf("app: %s\n", cudaGetErrorString(cudaGetLastError()));
    cudaFree(a); cudaFree(b);
    return 0;
}
"""


def build_app(d):
    """Given: compile APP with nvcc into d/app (arch from nvidia-smi, like tools/run.sh)."""
    src, exe = os.path.join(d, "app.cu"), os.path.join(d, "app")
    with open(src, "w") as f:
        f.write(APP)
    cc = subprocess.run(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
                        capture_output=True, text=True).stdout.split("\n")[0].replace(".", "").strip() or "75"
    subprocess.run(["nvcc", "-O3", f"-arch=sm_{cc}", "-o", exe, src], check=True)
    return exe


def test_parse_sample():
    m = parse_ncu_csv(SAMPLE)
    assert set(m) == {"copy_coalesced", "copy_strided"}, f"kernel names up to '(': got {sorted(m)}"
    assert m["copy_coalesced"]["dram__bytes_read.sum"] == 16793600.0, "strip the thousands separators"
    assert "sm__warps_active.avg.pct_of_peak_sustained_active" not in m["copy_strided"], "skip 'n/a'"
    assert m["copy_coalesced"]["sm__warps_active.avg.pct_of_peak_sustained_active"] == 88.41


def test_summarize_sample():
    m = parse_ncu_csv(SAMPLE)
    good, bad = summarize(m["copy_coalesced"]), summarize(m["copy_strided"])
    assert good["sectors_per_request"] == 4.0 and bad["sectors_per_request"] == 32.0, f"{good} {bad}"
    assert abs(good["us"] - 130.112) < 1e-9 and abs(good["gbs"] - (16793600 + 16777216) / 130112) < 1e-9
    assert good["lanes_per_inst"] == 32.0


def test_live_profile():
    for tool in ("nvcc", "ncu", "nvidia-smi"):
        if not shutil.which(tool):
            raise Skip(f"{tool} not found (on Colab: /usr/local/cuda/bin)")
    with tempfile.TemporaryDirectory() as d:
        exe = build_app(d)
        r = subprocess.run(["ncu", "--metrics", ",".join(METRICS), "--csv", "--print-units", "base", exe],
                           capture_output=True, text=True)
        text = r.stdout + r.stderr
        if "ERR_NVGPUCTRPERM" in text:
            raise Skip("GPU performance counters are locked on this machine")
        m = parse_ncu_csv(r.stdout)
        assert {"copy_coalesced", "copy_strided", "branch_divergent", "branch_uniform"} <= set(m), \
            f"ncu output not parsed; first lines:\n{text[:800]}"
        s = {k: summarize(v) for k, v in m.items()}
        print(f"  {'kernel':18s} {'us':>8s} {'GB/s':>7s} {'sect/req':>8s} {'lanes/inst':>10s}")
        for k, v in s.items():
            print(f"  {k:18s} {v['us']:8.1f} {v['gbs']:7.1f} {v['sectors_per_request']:8.1f} {v['lanes_per_inst']:10.1f}")
        assert s["copy_strided"]["sectors_per_request"] > 4 * s["copy_coalesced"]["sectors_per_request"]
        assert s["branch_divergent"]["lanes_per_inst"] < s["branch_uniform"]["lanes_per_inst"]
        if shutil.which("nsys"):  # the timeline step, for reference
            q = subprocess.run(["nsys", "profile", "--stats=true", "-o", os.path.join(d, "p"), exe],
                               capture_output=True, text=True)
            rows = [ln for ln in q.stdout.splitlines() if "copy_" in ln or "branch_" in ln]
            print("  nsys kernel summary:\n    " + "\n    ".join(rows[:4]))


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "59_ncu_profile"))
