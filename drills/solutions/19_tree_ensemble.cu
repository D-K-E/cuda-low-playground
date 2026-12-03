// 19 Gradient-boosted trees on the GPU: one thread per sample, flattened trees, feature-major input
// ---------------------------------------------------------------------------
// WHY: LightGBM / XGBoost models are hundreds of small trees; prediction = sum over trees of
// the leaf each sample lands in. A tree is pointer chasing with data-dependent branches, which
// is the opposite of what GPUs like, so the LAYOUT decides the speed:
//   - Flatten all trees into arrays (structure of arrays): feat[n] (-1 = leaf), thr[n],
//     left[n], right[n], val[n]; roots[t] = index of tree t's root. No pointers, no recursion.
//   - Thread per sample, all trees in a loop: the trees are shared by every thread (they stay
//     in L1/L2; small models fit in shared or constant memory).
//   - Input FEATURE-MAJOR, x[f * N + i]: at the top levels all 32 lanes of a warp sit at the same
//     node and read the same feature f for 32 consecutive samples -> one coalesced load.
//     Sample-major x[i * F + f] makes the same read 32 scattered sectors (drill 01 again).
//   - Divergence: lanes go left or right differently, so deeper levels serialise. LightGBM grows
//     trees leaf-wise (unbalanced, depth varies); drill 20 shows the branch-free alternative.
// Production references: RAPIDS FIL (Forest Inference Library), Treelite / TL2cgen.
//
// TASK: predict_fm(feat, thr, left, right, val, roots, T, x, N, out), x feature-major:
//   i = global tid; return if i >= N; s = 0;
//   for t < T: n = roots[t]; while feat[n] >= 0: n = (x[feat[n] * N + i] <= thr[n]) ? left[n] : right[n];
//              s += val[n];
//   out[i] = s.
// SAY IT: "I flatten the ensemble into arrays, run a thread per sample over all trees, and store
// the features feature-major so a warp at the same node reads one coalesced line. The cost is
// divergence and dependent loads per level, which is why tree depth and tree shape are
// hardware choices as much as modelling choices."
#include "check.cuh"

struct Forest {
    std::vector<int> feat, left, right, roots;
    std::vector<float> thr, val;
};

int build(Forest& f, std::mt19937& g, int depth, int max_depth, int F) {
    std::uniform_real_distribution<float> u(-1.f, 1.f), p(0.f, 1.f);
    int n = int(f.feat.size());
    f.feat.push_back(-1), f.thr.push_back(0), f.left.push_back(-1), f.right.push_back(-1), f.val.push_back(0);
    if (depth == max_depth || (depth >= 2 && p(g) < 0.3f)) {  // leaf: unbalanced, like leaf-wise growth
        f.val[n] = u(g) * 0.1f;
        return n;
    }
    f.feat[n] = int(g() % F);
    f.thr[n] = u(g) * 0.8f;
    int l = build(f, g, depth + 1, max_depth, F);
    int r = build(f, g, depth + 1, max_depth, F);
    f.left[n] = l, f.right[n] = r;
    return n;
}

__global__ void predict_fm(const int* feat, const float* thr, const int* left, const int* right, const float* val,
                           const int* roots, int T, const float* x, int N, float* out) {
    // SOLUTION BEGIN
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float s = 0.f;
    for (int t = 0; t < T; ++t) {
        int n = roots[t];
        while (feat[n] >= 0) n = (x[size_t(feat[n]) * N + i] <= thr[n]) ? left[n] : right[n];
        s += val[n];
    }
    out[i] = s;
    // SOLUTION END stub:
}

// Given: the same traversal with sample-major input x[i * F + f].
__global__ void predict_sm(const int* feat, const float* thr, const int* left, const int* right, const float* val,
                           const int* roots, int T, const float* x, int N, int F, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float s = 0.f;
    for (int t = 0; t < T; ++t) {
        int n = roots[t];
        while (feat[n] >= 0) n = (x[size_t(i) * F + feat[n]] <= thr[n]) ? left[n] : right[n];
        s += val[n];
    }
    out[i] = s;
}

int main() {
    const int N = 200000, F = 32, T = 300, D = 8;
    Forest f;
    std::mt19937 g(100);
    for (int t = 0; t < T; ++t) f.roots.push_back(build(f, g, 0, D, F));
    auto xs = random_vec(size_t(N) * F, 101);  // sample-major
    std::vector<float> xf(xs.size());          // feature-major copy
    for (int i = 0; i < N; ++i)
        for (int k = 0; k < F; ++k) xf[size_t(k) * N + i] = xs[size_t(i) * F + k];

    std::vector<float> ref(N);
    for (int i = 0; i < N; ++i) {
        float s = 0.f;
        for (int t = 0; t < T; ++t) {
            int n = f.roots[t];
            while (f.feat[n] >= 0) n = xs[size_t(i) * F + f.feat[n]] <= f.thr[n] ? f.left[n] : f.right[n];
            s += f.val[n];
        }
        ref[i] = s;
    }

    Dev<int> feat(f.feat), left(f.left), right(f.right), roots(f.roots);
    Dev<float> thr(f.thr), val(f.val), dxs(xs), dxf(xf), out(N), out_sm(N);
    out.zero();
    auto fm = [&] { predict_fm<<<ceil_div(N, 128), 128>>>(feat.p, thr.p, left.p, right.p, val.p, roots.p, T, dxf.p, N, out.p); };
    auto sm = [&] { predict_sm<<<ceil_div(N, 128), 128>>>(feat.p, thr.p, left.p, right.p, val.p, roots.p, T, dxs.p, N, F, out_sm.p); };
    fm();
    CUDA_OK(cudaGetLastError());
    CHECK(max_err(out.down(), ref) < 1e-6, "feature-major prediction == CPU traversal");

    float tfm = time_ms(fm, 10), tsm = time_ms(sm, 10);
    std::printf("  %d trees (%zu nodes), %d samples x %d features\n", T, f.feat.size(), N, F);
    std::printf("  sample-major %.3f ms, feature-major %.3f ms  (%.1f M samples/s)\n", tsm, tfm, N / tfm / 1e3);
    return report("19_tree_ensemble");
}
