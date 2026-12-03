// 20 Oblivious trees: the same split on every node of a level -> branch-free leaf index
// ---------------------------------------------------------------------------
// WHY: An OBLIVIOUS (symmetric) tree, as in CatBoost, uses ONE (feature, threshold) per level.
// Then the path is just D comparison bits and the leaf index is built arithmetically:
//     idx = sum_d (x[feat[d]] > thr[d]) << d          leaves stored in an array of 2^D
// Trace, D = 3, comparisons (level 0, 1, 2) = (true, false, true):
//     idx = 1<<0 | 0<<1 | 1<<2 = 1 + 4 = 5  -> leaf[5]
// No pointers (the D loads of (feat, thr) don't depend on each other, so they can all be in
// flight at once), no divergence (every lane runs the same D steps), fixed work per tree.
// The model is a bit less flexible per tree, so it may need more trees for the same accuracy:
// this is the "shape the model so it runs well on the hardware" conversation with researchers.
// This drill evaluates the SAME model both ways: as a pointer tree (drill 19's kernel) and as
// an oblivious tree. The results must match exactly; only the speed differs.
//
// TASK: predict_oblivious(ofeat, othr, oleaf, T, D, x, N, out), x feature-major:
//   i = global tid; return if i >= N; s = 0;
//   for t < T: idx = 0; for d < D: idx |= int(x[ofeat[t*D + d] * N + i] > othr[t*D + d]) << d;
//              s += oleaf[t * (1 << D) + idx];
//   out[i] = s.
// SAY IT: "With oblivious trees every level uses one split, so the leaf index is D comparison
// bits: no pointer chasing, no divergence, independent loads. It is a model choice that buys
// predictable GPU latency, and I would measure the accuracy cost with the researchers."
#include "check.cuh"

__global__ void predict_oblivious(const int* ofeat, const float* othr, const float* oleaf, int T, int D,
                                  const float* x, int N, float* out) {
    // SOLUTION BEGIN
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float s = 0.f;
    for (int t = 0; t < T; ++t) {
        int idx = 0;
        for (int d = 0; d < D; ++d) idx |= int(x[size_t(ofeat[t * D + d]) * N + i] > othr[t * D + d]) << d;
        s += oleaf[t * (1 << D) + idx];
    }
    out[i] = s;
    // SOLUTION END stub:
}

// Given: drill 19's pointer-tree kernel (feature-major input).
__global__ void predict_ptr(const int* feat, const float* thr, const int* left, const int* right, const float* val,
                            const int* roots, int T, const float* x, int N, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float s = 0.f;
    for (int t = 0; t < T; ++t) {
        int n = roots[t];
        while (feat[n] >= 0) n = (x[size_t(feat[n]) * N + i] <= thr[n]) ? left[n] : right[n];
        s += val[n];
    }
    out[i] = s;
}

struct Forest {
    std::vector<int> feat, left, right, roots;
    std::vector<float> thr, val;
};

// Expand oblivious tree t into an ordinary pointer tree: going RIGHT at level d sets bit d.
int expand(Forest& f, const std::vector<int>& ofeat, const std::vector<float>& othr, const std::vector<float>& oleaf,
           int t, int D, int d, int idx) {
    int n = int(f.feat.size());
    f.feat.push_back(-1), f.thr.push_back(0), f.left.push_back(-1), f.right.push_back(-1), f.val.push_back(0);
    if (d == D) {
        f.val[n] = oleaf[t * (1 << D) + idx];
        return n;
    }
    f.feat[n] = ofeat[t * D + d];
    f.thr[n] = othr[t * D + d];
    int l = expand(f, ofeat, othr, oleaf, t, D, d + 1, idx);
    int r = expand(f, ofeat, othr, oleaf, t, D, d + 1, idx | (1 << d));
    f.left[n] = l, f.right[n] = r;
    return n;
}

int main() {
    const int N = 200000, F = 32, T = 300, D = 6;
    std::mt19937 g(110);
    std::vector<int> ofeat(T * D);
    for (auto& v : ofeat) v = int(g() % F);
    auto othr = random_vec(T * D, 111, -0.8f, 0.8f), oleaf = random_vec(size_t(T) << D, 112, -0.1f, 0.1f);
    Forest f;
    for (int t = 0; t < T; ++t) f.roots.push_back(expand(f, ofeat, othr, oleaf, t, D, 0, 0));
    auto x = random_vec(size_t(N) * F, 113);  // feature-major

    Dev<int> dofeat(ofeat), feat(f.feat), left(f.left), right(f.right), roots(f.roots);
    Dev<float> dothr(othr), doleaf(oleaf), thr(f.thr), val(f.val), dx(x), out(N), ref(N);
    out.zero();
    auto ptr = [&] { predict_ptr<<<ceil_div(N, 128), 128>>>(feat.p, thr.p, left.p, right.p, val.p, roots.p, T, dx.p, N, ref.p); };
    auto obl = [&] { predict_oblivious<<<ceil_div(N, 128), 128>>>(dofeat.p, dothr.p, doleaf.p, T, D, dx.p, N, out.p); };
    ptr();
    obl();
    CUDA_OK(cudaGetLastError());
    CHECK(out.down() == ref.down(), "oblivious evaluation == pointer evaluation of the same model, bit for bit");
    {   // the trace from the header: comparisons (true, false, true) -> leaf 5
        std::vector<int> f1 = {0, 1, 2};
        std::vector<float> t1 = {0.f, 0.f, 0.f}, l1(8), x1 = {1.f, -1.f, 1.f};  // N = 1, feature-major
        for (int k = 0; k < 8; ++k) l1[k] = float(k);
        Dev<int> df(f1);
        Dev<float> dt(t1), dl(l1), dx1(x1), o1(1);
        o1.zero();
        predict_oblivious<<<1, 32>>>(df.p, dt.p, dl.p, 1, 3, dx1.p, 1, o1.p);
        CUDA_OK(cudaGetLastError());
        CHECK(o1.down()[0] == 5.f, "x > thr at levels 0 and 2 -> leaf index 5");
    }
    float tp = time_ms(ptr, 10), to = time_ms(obl, 10);
    std::printf("  %d trees of depth %d, %d samples: pointer %.3f ms, oblivious %.3f ms (%.1fx)\n", T, D, N, tp, to,
                tp / to);
    return report("20_oblivious_trees");
}
