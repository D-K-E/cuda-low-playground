// 23 Memory latency by pointer chasing: L1, L2 and DRAM in clock cycles
// ---------------------------------------------------------------------------
// WHY: Bandwidth numbers (drills 01, 13) say how fast a warp-full of loads streams. LATENCY is
// how long ONE dependent load takes, and it is what a single-sample, low-latency kernel feels
// (tree traversal, drill 19, is exactly a chain of dependent loads). Measure it with a chain
// where each load's address is the previous load's value, so nothing can overlap:
//     j = next[j]  repeated, one thread, timed with clock64()
// The chain must defeat the caches' and prefetchers' guesses: a RANDOM cycle that visits one
// element per 128-byte line, over a working set of a chosen size. Rough T4 numbers to expect:
//     working set 8 KB (fits L1) ~30-40 cycles,  512 KB (L2) ~200-300,  64 MB (DRAM) ~400-600+
// Write the final j to memory, or the compiler deletes the whole loop; store it BEFORE the
// second clock64() so the clock is read after the last load's data has arrived.
//
// TASK:
//   make_chain(lines, seed) on the host: next has lines * 32 entries (32 unsigned = 128 B per
//     line). order = 0 .. lines-1 shuffled with std::shuffle(.., std::mt19937(seed));
//     for i < lines: next[order[i] * 32] = order[(i + 1) % lines] * 32.  (one random cycle)
//   chase(next, iters, sink, cycles): one thread; j = 0; t0 = clock64();
//     for i < iters: j = next[j];  *sink = j;  *cycles = clock64() - t0.
// SAY IT: "I measure latency with a dependent pointer chase over a random cycle, one element per
// cache line, sweeping the working-set size; the steps in cycles per load show L1, L2 and DRAM.
// For a latency-bound kernel that tells me what each dependent miss costs."
#include <algorithm>
#include <numeric>

#include "check.cuh"

std::vector<unsigned> make_chain(int lines, unsigned seed) {
    // SOLUTION BEGIN
    std::vector<unsigned> next(size_t(lines) * 32, 0u), order(lines);
    std::iota(order.begin(), order.end(), 0u);
    std::shuffle(order.begin(), order.end(), std::mt19937(seed));
    for (int i = 0; i < lines; ++i) next[size_t(order[i]) * 32] = order[(i + 1) % lines] * 32;
    return next;
    // SOLUTION END stub: return std::vector<unsigned>(size_t(lines) * 32, 0u);
}

__global__ void chase(const unsigned* next, int iters, unsigned* sink, long long* cycles) {
    // SOLUTION BEGIN
    unsigned j = 0;
    long long t0 = clock64();
    for (int i = 0; i < iters; ++i) j = next[j];
    *sink = j;
    *cycles = clock64() - t0;
    // SOLUTION END stub:
}

double cycles_per_load(int bytes, int iters) {
    int lines = bytes / 128;
    auto h = make_chain(lines, 7);
    Dev<unsigned> next(h), sink(1);
    Dev<long long> cyc(1);
    cyc.zero();
    chase<<<1, 1>>>(next.p, iters, sink.p, cyc.p);  // warm-up: fills the caches (and the TLB)
    chase<<<1, 1>>>(next.p, iters, sink.p, cyc.p);
    CUDA_OK(cudaGetLastError());
    return double(cyc.down()[0]) / iters;
}

int main() {
    {   // the chain is one cycle through every line
        auto next = make_chain(16, 3);
        unsigned j = 0;
        std::vector<int> seen(16, 0);
        for (int i = 0; i < 16; ++i) seen[(j = next[j]) / 32]++;
        bool one_cycle = j == 0 && std::all_of(seen.begin(), seen.end(), [](int s) { return s == 1; });
        CHECK(one_cycle, "make_chain(16): 16 hops visit every line once and come back to 0");
        CHECK(next[1] == 0 && next[33] == 0, "only the first element of each line is used");
    }
    std::printf("  working set   cycles per dependent load\n");
    double small = 0, big = 0;
    for (int kb : {8, 32, 256, 1024, 8192, 65536}) {
        double c = cycles_per_load(kb * 1024, kb <= 1024 ? 200000 : 50000);
        std::printf("  %7d KB   %6.0f\n", kb, c);
        if (kb == 8) small = c;
        if (kb == 65536) big = c;
    }
    CHECK(small > 0 && big > 2 * small, "64 MB (DRAM) is much slower per load than 8 KB (L1)");
    return report("23_pointer_chase");
}
