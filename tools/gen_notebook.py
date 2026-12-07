#!/usr/bin/env python3
"""Regenerate colab/drills.ipynb from the drill headers in drills/solutions (title + SAY IT)."""
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parent.parent
SECTIONS = {1: "CUDA kernels", 25: "PyTorch / Triton bridges", 27: "Graph passes (numpy IR)",
            33: "torch.fx, ONNX surgery, ONNX Runtime", 40: "Latency measurement",
            41: "Compiler passes: fusion, memory planning, schedules", 47: "Quantization",
            55: "SIMT, batching, numerics, tensor-core utilization, profiling, TensorRT, LightGBM",
            62: "Fix it: working but slow code, you find what is wrong and make it fast"}
EXTRA = {60: "!pip install -q tensorrt   # once per Colab session (large)\n"}


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.splitlines(keepends=True)}


def header(path):
    lines = path.read_text().splitlines()
    mark = "//" if path.suffix == ".cu" else "#"
    comment = []
    for ln in lines:
        if not ln.startswith(mark):
            break
        comment.append(ln[len(mark):].strip())
    title = comment[0]
    say, on = [], False
    for c in comment:
        if c.startswith("SAY IT:"):
            on, c = True, c[len("SAY IT:"):].strip()
        if on:
            say.append(c)
    return title, " ".join(say)


cells = [md(
    "# CUDA + inference-stack drills on Colab\n\n"
    "1. **Runtime → Change runtime type → T4 GPU** (`sm_75`).\n"
    "2. Run the setup cell. It mounts Google Drive and clones the repo into `MyDrive/cuda-low-playground`, "
    "so your edits survive a disconnect. (Private repo: put a GitHub token in the URL, or upload the folder to Drive yourself.)\n"
    "3. Run `make verify` once: every solution should print `ok` (or `skipped`).\n"
    "4. For each drill: open `drills/NN_*` (`.cu` or `.py`) in the file browser on the left (double-click; it saves as you type), "
    "fill in the TODO, run its cell. `make sNN` runs the reference solution.\n\n"
    "Drills 01-26 are CUDA kernels; 27-54 are the graph-compiler, deployment and quantization side "
    "(pure numpy unless the header says torch / onnx); 55-61 close the remaining gaps (divergence, batching, "
    "Kahan, tensor-core utilization, Nsight Compute, TensorRT, real LightGBM). The 12-day plan is `drills/schedule.md`.\n\n"
    "Push your work from Drive with `!git add -A && git commit -m ... && git push` (needs credentials), or just keep it in Drive.\n"),
    code("from google.colab import drive\ndrive.mount('/content/drive')\nimport os\n"
         "REPO_URL = 'https://github.com/D-K-E/cuda-low-playground.git'\n"
         "DIR = '/content/drive/MyDrive/cuda-low-playground'\n"
         "if not os.path.exists(DIR):\n    !git clone $REPO_URL \"$DIR\"\n%cd \"$DIR\"\n"
         "!pip install -q onnx onnxruntime onnxscript lightgbm   # drills 36-39, 60, 61 (torch, numpy, triton come with Colab)\n"
         "!nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv\n!nvcc --version | tail -n 2"),
    code("# kit self-test: builds every solution and every fresh stub (a few minutes)\n!make verify")]

for f in sorted((ROOT / "drills" / "solutions").glob("[0-9][0-9]_*")):
    n = int(f.name[:2])
    if n in SECTIONS:
        cells.append(md(f"# {SECTIONS[n]}"))
    title, say = header(f)
    cells.append(md(f"## {title}\nEdit `drills/{f.name}`.\n\n> {say}"))
    cells.append(code(EXTRA.get(n, "") + f"!make {n:02d}\n# !make s{n:02d}    # reference solution"))

cells += [md("## Look at the machine code\n`make sass N=11` prints the SASS of your drill 11 (look for the FFMA block); "
             "`make ptx N=11` the PTX."),
          code("!make sass N=24 | grep -E 'SHFL|FFMA|CS2R' | head -20")]

nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 0,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                   "language_info": {"name": "python"}}}
out = ROOT / "colab" / "drills.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")
print(f"wrote {out} ({len(cells)} cells)")
