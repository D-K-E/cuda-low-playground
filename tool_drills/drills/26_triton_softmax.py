# 26 Triton: write the row softmax as a BLOCK program, let the compiler do the threads
# ---------------------------------------------------------------------------
# WHY: In CUDA you write what ONE thread does and arrange coalescing, shared memory and warp
# reductions by hand (drill 15). In Triton you write what one PROGRAM does to a whole BLOCK of
# data (a tile, as a tensor); the compiler picks the thread mapping, vectorises the loads, and
# emits the warp shuffles for tl.max / tl.sum. You still choose the tiling, the fusion, and
# the num_warps; it is a fast way to get a fused kernel at ~CUDA speed, and the backend of
# torch.compile (Inductor generates Triton). Here: one program per row, the whole row in one
# block (BLOCK = next power of 2 >= n_cols, masked):
#     x = tl.load(ptrs, mask=mask, other=-inf)   (padding with -inf: exp(-inf) = 0, no effect)
#     x = x - tl.max(x, axis=0); num = tl.exp(x); y = num / tl.sum(num, axis=0); tl.store(...)
# Read once, write once: half the traffic of eager torch's separate max / exp / sum / divide.
# Needs a GPU Triton supports (Colab's T4 works).
#
# TASK: the body of softmax_kernel: row = tl.program_id(0); offs = tl.arange(0, BLOCK);
#   mask = offs < n_cols; load row * stride + offs with other=-inf; the 3 lines above; store
#   y_ptr + row * stride + offs with the same mask.
# SAY IT: "Triton is tile-level: I write the per-block math and the compiler maps it onto threads
# and warps. For a memory-bound fused op like softmax it gets close to a hand-written kernel
# with a fraction of the code; I drop to CUDA when I need control Triton doesn't give."
import sys

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    print("26_triton_softmax: SKIPPED (triton not installed)")
    sys.exit(0)


@triton.jit
def softmax_kernel(x_ptr, y_ptr, n_cols, stride, BLOCK: tl.constexpr):
    # SOLUTION BEGIN
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_cols
    x = tl.load(x_ptr + row * stride + offs, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    y = num / tl.sum(num, axis=0)
    tl.store(y_ptr + row * stride + offs, y, mask=mask)
    # SOLUTION END stub: pass


def softmax(x):
    rows, cols = x.shape
    y = torch.empty_like(x)
    softmax_kernel[(rows,)](x, y, cols, x.stride(0), BLOCK=triton.next_power_of_2(cols))
    return y


fails = total = 0


def check(cond, msg):
    global fails, total
    total += 1
    if not cond:
        fails += 1
        print(f"  FAIL: {msg}")


def time_ms(f, reps=50):
    f()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        f()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / reps


def eager_softmax(x):  # what eager torch does without a fused kernel
    m = x.max(dim=1, keepdim=True).values
    e = (x - m).exp()
    return e / e.sum(dim=1, keepdim=True)


def main():
    if not torch.cuda.is_available():
        print("26_triton_softmax: SKIPPED (no GPU)")
        return 0
    torch.manual_seed(0)
    for rows, cols, scale in [(7, 10, 1.0), (300, 1000, 1000.0)]:
        x = torch.randn(rows, cols, device="cuda") * scale
        y = softmax(x)
        ok = torch.allclose(y, torch.softmax(x, dim=1), atol=1e-6, rtol=1e-4) and not torch.isnan(y).any()
        check(bool(ok), f"{rows} x {cols}, logits * {scale:g}: matches torch.softmax, no NaN")
    x = torch.randn(8192, 2048, device="cuda")
    t_tr = time_ms(lambda: softmax(x))
    t_eager = time_ms(lambda: eager_softmax(x))
    t_torch = time_ms(lambda: torch.softmax(x, dim=1))
    gb = 2 * x.numel() * 4 / 1e9
    print(f"  8192 x 2048: Triton {t_tr:.3f} ms ({gb / t_tr * 1e3:.0f} GB/s), "
          f"torch.softmax {t_torch:.3f} ms, eager 4-op {t_eager:.3f} ms")
    print(f"26_triton_softmax: {'all %d checks passed' % total if not fails else '%d of %d checks FAILED' % (fails, total)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
