// 24 Inline PTX and the cost of a warp shuffle (and how to read SASS)
// ---------------------------------------------------------------------------
// WHY: PTX is the virtual ISA nvcc emits; ptxas turns it into SASS, the real machine code
// (register allocation, scheduling). You write PTX inline when C++ has no name for what you
// want: special registers (%laneid, %smid, %globaltimer), cache hints (ld.global.nc,
// ld.global.cs), or exact instructions (mma.sync, cp.async). Syntax:
//     asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));      // %% = a literal %
//     asm("add.s32 %0, %1, %2;" : "=r"(c) : "r"(a), "r"(b));   // "r" = 32-bit register
// And you READ SASS to check what the compiler did: `make sass N=24` (cuobjdump -sass)
// shows SHFL.BFLY for the shuffles here; in drill 13 look for LDG.E.128 (the float4 loads);
// in drill 11 count the FFMAs in the unrolled block.
// Second half: latency of one instruction, from a DEPENDENT chain timed with clock64(): each
// step needs the previous result, so cycles / steps = latency. Typical: FFMA ~4 cycles,
// SHFL ~20-30 cycles. A 5-step warp reduction is ~5 shuffle latencies: cheap, but not free,
// which matters in a kernel that runs for a few microseconds.
//
// TASK:
//   lane_id(): inline PTX reading %laneid into an unsigned (asm volatile, "=r").
//   shfl_chain(out, iters): one warp; v = lane_id(); t0 = clock64();
//     for i < iters: v = __shfl_xor_sync(0xffffffff, v, 1);
//     out[lane] = v; if lane == 0: cycles[0] = clock64() - t0  (cycles = (long long*)(out + 32)).
// SAY IT: "PTX is the virtual ISA and SASS is what runs; I use inline PTX for special registers or
// instructions C++ doesn't expose, and I read the SASS to confirm vector loads, unrolling and
// shuffles. Instruction latency I measure with a dependent chain and clock64."
#include <cstring>

#include "check.cuh"

__device__ unsigned lane_id() {
    // SOLUTION BEGIN
    unsigned r;
    asm volatile("mov.u32 %0, %%laneid;" : "=r"(r));
    return r;
    // SOLUTION END stub: return 99u;
}

__global__ void shfl_chain(unsigned* out, int iters) {
    // SOLUTION BEGIN
    long long* cycles = reinterpret_cast<long long*>(out + 32);
    unsigned lane = lane_id();
    unsigned v = lane;
    long long t0 = clock64();
    for (int i = 0; i < iters; ++i) v = __shfl_xor_sync(0xffffffffu, v, 1);
    out[lane] = v;
    if (lane == 0) cycles[0] = clock64() - t0;
    // SOLUTION END stub:
}

// Given: the same measurement for a dependent FMA chain.
__global__ void fma_chain(float* out, long long* cycles, int iters) {
    float v = threadIdx.x;
    long long t0 = clock64();
    for (int i = 0; i < iters; ++i) v = v * 1.0001f + 0.5f;
    out[threadIdx.x] = v;
    if (threadIdx.x == 0) *cycles = clock64() - t0;
}

__global__ void lanes(unsigned* out) { out[threadIdx.x] = lane_id(); }

int main() {
    {
        Dev<unsigned> d(64);
        d.zero();
        lanes<<<1, 64>>>(d.p);
        CUDA_OK(cudaGetLastError());
        auto h = d.down();
        bool ok = true;
        for (int i = 0; i < 64; ++i) ok &= h[i] == unsigned(i % 32);
        CHECK(ok, "%laneid == threadIdx.x % 32 for 64 threads");
    }
    {
        const int iters = 10000;  // even: every lane ends with its own value again
        Dev<unsigned> d(32 + 2);  // 32 lane values + one long long of cycles
        d.zero();
        shfl_chain<<<1, 32>>>(d.p, iters);
        shfl_chain<<<1, 32>>>(d.p, iters);  // second run: instruction cache warm
        CUDA_OK(cudaGetLastError());
        auto h = d.down();
        bool ok = true;
        for (int i = 0; i < 32; ++i) ok &= h[i] == unsigned(i);
        long long cyc;
        std::memcpy(&cyc, &h[32], sizeof cyc);
        CHECK(ok, "an even number of xor-1 swaps gives every lane its own value back");
        CHECK(cyc > iters, "the shuffle chain was timed (more than 1 cycle per shuffle)");

        Dev<float> f(32);
        Dev<long long> fc(1);
        fma_chain<<<1, 32>>>(f.p, fc.p, iters);
        fma_chain<<<1, 32>>>(f.p, fc.p, iters);
        CUDA_OK(cudaGetLastError());
        std::printf("  dependent SHFL.BFLY: %.1f cycles each, dependent FFMA: %.1f cycles each\n",
                    double(cyc) / iters, double(fc.down()[0]) / iters);
        std::printf("  see the instructions: make sass N=24 | grep -E 'SHFL|FFMA|CS2R'\n");
    }
    return report("24_ptx_and_shuffle_cost");
}
