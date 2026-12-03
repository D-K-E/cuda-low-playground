# 61 A REAL LightGBM model -> drill 19's flat arrays -> the same predictions, then on the GPU
# ---------------------------------------------------------------------------
# WHY: Drill 19 predicted with synthetic trees. With a researcher's model the work starts with
# the export: booster.dump_model() returns JSON, one nested dict per tree:
#     internal node: {"split_feature": f, "threshold": t, "decision_type": "<=",
#                     "default_left": bool, "missing_type": "None"|"Zero"|"NaN",
#                     "left_child": {...}, "right_child": {...}}
#     leaf:          {"leaf_value": v}       (a one-leaf tree is just {"leaf_value": v})
#     rule: go LEFT if x[f] <= t
# Flatten every tree into drill 19's structure of arrays, pre-order (node, then its left subtree,
# then its right subtree), appending tree after tree:
#     feature[i] (-1 for a leaf), threshold[i], left[i], right[i] (-1 for a leaf), value[i]
#     roots[t] = index of tree t's first node
# The raw prediction is the sum of the leaves reached (for regression LightGBM already folds the
# starting average into the first tree), so it must match booster.predict(X, raw_score=True) to
# rounding. Keep thresholds in float64: LightGBM compares in double, and an fp32 threshold can
# flip a sample whose feature sits right at the split. Simplifications to say out loud: no NaN
# inputs here (real code must follow default_left / missing_type) and numerical splits only
# (categorical splits use bitsets).
# predict_flat: vectorised over samples, one tree at a time: node = roots[t] for all samples,
# then repeat "internal = feature[node] >= 0; step those samples left or right" until no sample
# is at an internal node. The GPU version (given) runs the same loop in torch over all
# (sample, tree) pairs at once: one level per step, like a warp walking drill 19's arrays.
#
# TASK: flatten(dump) -> dict of numpy arrays "feature" (int32), "threshold" (float64), "left",
#   "right" (int32), "value" (float64), "roots" (int32); assert every decision_type is "<=".
#   predict_flat(f, X) -> float64 array of raw scores, as above.
# SAY IT: "To run a researcher's LightGBM model on the GPU I export the trees from dump_model into
# flat arrays, feature, threshold, children and leaf values, and check bit-for-bit against
# LightGBM's own raw scores before timing anything. Thresholds stay in double, and missing-value
# rules and categorical splits are where a port usually breaks."
import sys
import time

from drillcheck import Skip, run_tests, skipped

try:
    import lightgbm as lgb
    import numpy as np
except ImportError:
    sys.exit(skipped("61_lightgbm_to_gpu", "pip install lightgbm"))


def flatten(dump: dict) -> dict:
    # SOLUTION BEGIN
    feature, threshold, left, right, value, roots = [], [], [], [], [], []

    def add(node) -> int:
        i = len(feature)
        feature.append(-1), threshold.append(0.0), left.append(-1), right.append(-1), value.append(0.0)
        if "leaf_value" in node:
            value[i] = node["leaf_value"]
            return i
        assert node["decision_type"] == "<=", f"only numerical '<=' splits: {node['decision_type']}"
        feature[i] = node["split_feature"]
        threshold[i] = node["threshold"]
        left[i] = add(node["left_child"])
        right[i] = add(node["right_child"])
        return i

    for tree in dump["tree_info"]:
        roots.append(add(tree["tree_structure"]))
    return {"feature": np.array(feature, np.int32), "threshold": np.array(threshold, np.float64),
            "left": np.array(left, np.int32), "right": np.array(right, np.int32),
            "value": np.array(value, np.float64), "roots": np.array(roots, np.int32)}
    # SOLUTION END stub: return {}


def predict_flat(f: dict, X) -> np.ndarray:
    # SOLUTION BEGIN
    X = np.asarray(X, dtype=np.float64)
    rows = np.arange(len(X))
    out = np.zeros(len(X))
    for r in f["roots"]:
        node = np.full(len(X), r, dtype=np.int64)
        while True:
            feat = f["feature"][node]
            internal = feat >= 0
            if not internal.any():
                break
            go_left = X[rows, np.maximum(feat, 0)] <= f["threshold"][node]
            nxt = np.where(go_left, f["left"][node], f["right"][node])
            node = np.where(internal, nxt, node)
        out += f["value"][node]
    return out
    # SOLUTION END stub: return np.zeros(len(X))


def predict_torch(f: dict, X, device="cuda"):
    """Given: all (sample, tree) pairs at once, one tree level per step, on the GPU."""
    import torch
    t = {k: torch.as_tensor(v, device=device) for k, v in f.items()}
    X = torch.as_tensor(np.asarray(X, np.float64), device=device)
    n, T = X.shape[0], len(f["roots"])
    node = t["roots"].long().expand(n, T).clone()
    rows = torch.arange(n, device=device).unsqueeze(1).expand(n, T)
    while True:
        feat = t["feature"][node].long()
        internal = feat >= 0
        if not bool(internal.any()):
            break
        go_left = X[rows, feat.clamp(min=0)] <= t["threshold"][node]
        nxt = torch.where(go_left, t["left"][node], t["right"][node]).long()
        node = torch.where(internal, nxt, node)
    return t["value"][node].sum(1)


def make_model():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5000, 12))
    y = np.sin(X[:, 0]) + X[:, 1] * X[:, 2] + 0.5 * (X[:, 3] > 0) + 0.1 * rng.normal(size=5000)
    params = {"objective": "regression", "num_leaves": 31, "learning_rate": 0.1, "verbose": -1, "seed": 0}
    booster = lgb.train(params, lgb.Dataset(X, y), num_boost_round=100)
    return booster, rng.normal(size=(3000, 12))


STATE = {}


def model():
    if not STATE:
        STATE["booster"], STATE["X"] = make_model()
    return STATE["booster"], STATE["X"]


def test_flatten_structure():
    booster, _ = model()
    f = flatten(booster.dump_model())
    assert set(f) >= {"feature", "threshold", "left", "right", "value", "roots"}, f"got {sorted(f)}"
    assert len(f["roots"]) == booster.num_trees() == 100
    leaves = f["feature"] < 0
    assert np.all(f["left"][leaves] == -1) and np.all(f["left"][~leaves] > np.flatnonzero(~leaves)), \
        "pre-order: children come after their parent"
    n_leaves = sum(t["num_leaves"] for t in booster.dump_model()["tree_info"])
    assert leaves.sum() == n_leaves, f"{leaves.sum()} leaves flattened, LightGBM has {n_leaves}"
    assert f["threshold"].dtype == np.float64, "keep thresholds in double"


def test_single_leaf_tree():
    dump = {"tree_info": [{"tree_structure": {"leaf_value": 0.5}},
                          {"tree_structure": {"split_feature": 1, "threshold": 0.0, "decision_type": "<=",
                                              "left_child": {"leaf_value": -1.0},
                                              "right_child": {"leaf_value": 2.0}}}]}
    f = flatten(dump)
    assert list(f["roots"]) == [0, 1] and list(f["feature"]) == [-1, 1, -1, -1], f"got {f}"
    got = predict_flat(f, np.array([[9.0, -1.0], [9.0, 0.0], [9.0, 0.5]]))
    assert np.allclose(got, [-0.5, -0.5, 2.5]), f"x <= threshold goes left; got {got}"


def test_matches_lightgbm():
    booster, X = model()
    f = flatten(booster.dump_model())
    t0 = time.perf_counter()
    want = booster.predict(X, raw_score=True)
    t_lgb = time.perf_counter() - t0
    got = predict_flat(f, X)
    assert np.allclose(got, want, rtol=0, atol=1e-9), f"max diff {np.abs(got - want).max():.2e}"
    print(f"  100 trees, 3000 samples: matches LightGBM (max diff {np.abs(got - want).max():.1e}); "
          f"LightGBM CPU {1e3 * t_lgb:.1f} ms")


def test_gpu_matches():
    try:
        import torch
    except ImportError:
        raise Skip("needs torch")
    if not torch.cuda.is_available():
        raise Skip("no GPU")
    booster, X = model()
    f = flatten(booster.dump_model())
    want = booster.predict(X, raw_score=True)
    got = predict_torch(f, X).cpu().numpy()
    assert np.allclose(got, want, atol=1e-9), f"GPU max diff {np.abs(got - want).max():.2e}"
    big = np.random.default_rng(1).normal(size=(100_000, 12))
    for name, fn in (("LightGBM CPU", lambda: booster.predict(big, raw_score=True)),
                     ("torch GPU", lambda: (predict_torch(f, big), torch.cuda.synchronize()))):
        fn()
        t0 = time.perf_counter()
        fn()
        print(f"  100k samples, {name:12s} {1e3 * (time.perf_counter() - t0):7.1f} ms")
    print("  (a dedicated kernel, drill 19 with these arrays in fp32 features, is the next step)")


if __name__ == "__main__":
    sys.exit(run_tests(globals(), "61_lightgbm_to_gpu"))
