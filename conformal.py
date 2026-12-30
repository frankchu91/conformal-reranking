"""Split-conformal prediction sets for reranking. Pure numpy, no deps beyond stdlib+numpy.

Each query: pool of m candidates with reranker scores, gold set (ids in pool).
Coverage event: prediction set contains >=1 gold. Nonconformity uses the
best (highest-scored) gold in the pool; queries with no gold in pool are
excluded from calibration/evaluation and counted as pool misses.
"""
import math
import numpy as np

METHODS = ["rank", "thresh", "aps"]


def softmax(x, T=1.0):
    z = np.asarray(x, dtype=float) / T
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def query_features(scores, gold_mask):
    """scores: list[float] pool order; gold_mask: list[bool].
    Returns dict or None if no gold in pool."""
    s = np.asarray(scores, dtype=float)
    g = np.asarray(gold_mask, dtype=bool)
    if not g.any():
        return None
    order = np.argsort(-s, kind="stable")
    s_sorted = s[order]
    g_sorted = g[order]
    best_rank = int(np.argmax(g_sorted)) + 1          # 1-based rank of best gold
    best_score = float(s_sorted[best_rank - 1])
    cum = np.cumsum(softmax(s_sorted, T=1.0))
    cum2 = np.cumsum(softmax(s_sorted, T=2.0))
    return {
        "m": len(s),
        "scores_sorted": s_sorted,
        "cum_softmax": cum,
        "cum_softmax_T2": cum2,
        "best_rank": best_rank,
        "best_score": best_score,
        "n_gold_in_pool": int(g.sum()),
        "top1_score": float(s_sorted[0]),
        "margin12": float(s_sorted[0] - s_sorted[1]) if len(s) > 1 else 0.0,
        "score_std": float(s.std()),
        "nc": {  # nonconformity scores
            "rank": float(best_rank),
            "thresh": -best_score,
            "margin": float(s_sorted[0] - best_score),
            "z": float(-(best_score - s.mean()) / (s.std() + 1e-9)),
            "aps": float(cum[best_rank - 1]),
            "aps_T2": float(cum2[best_rank - 1]),
            "aps_T3": float(np.cumsum(softmax(s_sorted, T=3.0))[best_rank - 1]),
            "aps_T5": float(np.cumsum(softmax(s_sorted, T=5.0))[best_rank - 1]),
            "aps_T10": float(np.cumsum(softmax(s_sorted, T=10.0))[best_rank - 1]),
        },
    }


def conformal_quantile(cal_scores, alpha):
    """ceil((n+1)(1-alpha))-th smallest; inf if index exceeds n."""
    a = np.sort(np.asarray(cal_scores, dtype=float))
    n = len(a)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return float("inf")
    return float(a[k - 1])


def predict_size_and_cover(feat, method, qhat):
    """Returns (set_size, covered, empty_before_forcing)."""
    m = feat["m"]
    if method == "rank":
        size = m if math.isinf(qhat) else min(m, int(qhat))
        return size, feat["best_rank"] <= size, False
    if method == "thresh":
        if math.isinf(qhat):
            return m, True, False
        thr = -qhat
        size_raw = int(np.sum(feat["scores_sorted"] >= thr))
        size = max(1, size_raw)  # force top-1 (superset, preserves coverage)
        covered = feat["best_score"] >= thr or feat["best_rank"] == 1
        return size, bool(covered), size_raw == 0
    if method == "margin":
        if math.isinf(qhat):
            return m, True, False
        thr = feat["top1_score"] - qhat
        size = max(1, int(np.sum(feat["scores_sorted"] >= thr)))
        return size, bool(feat["best_score"] >= thr or feat["best_rank"] == 1), False
    if method == "z":
        if math.isinf(qhat):
            return m, True, False
        s = feat["scores_sorted"]
        z = (s - s.mean()) / (s.std() + 1e-9)
        size_raw = int(np.sum(z >= -qhat))
        size = max(1, size_raw)
        return size, bool(feat["nc"]["z"] <= qhat or feat["best_rank"] == 1), size_raw == 0
    if method.startswith("aps"):
        T = 1.0 if method == "aps" else float(method.split("_T")[1])
        cum = np.cumsum(softmax(feat["scores_sorted"], T=T))
        if math.isinf(qhat):
            return m, True, False
        size = int(np.searchsorted(cum, qhat, side="left")) + 1
        size = min(m, max(1, size))
        return size, feat["best_rank"] <= size, False
    raise ValueError(method)


def evaluate(cal_feats, test_feats, alphas=(0.05, 0.10, 0.20),
             methods=("rank", "thresh", "aps")):
    out = {}
    for alpha in alphas:
        out[str(alpha)] = {}
        for method in methods:
            qhat = conformal_quantile([f["nc"][method] for f in cal_feats], alpha)
            sizes, covers, empties = [], [], []
            for f in test_feats:
                size, cov, empty = predict_size_and_cover(f, method, qhat)
                sizes.append(size); covers.append(cov); empties.append(empty)
            sizes = np.array(sizes, dtype=float); covers = np.array(covers, dtype=float)
            out[str(alpha)][method] = {
                "qhat": None if math.isinf(qhat) else qhat,
                "coverage": float(covers.mean()),
                "mean_size": float(sizes.mean()),
                "median_size": float(np.median(sizes)),
                "p90_size": float(np.percentile(sizes, 90)),
                "frac_size1": float(np.mean(sizes == 1)),
                "frac_size_full": float(np.mean(sizes == test_feats[0]["m"])),
                "empty_rate": float(np.mean(empties)),
                "mean_size_covered": float(sizes[covers == 1].mean()) if covers.any() else None,
                "mean_size_missed": float(sizes[covers == 0].mean()) if (covers == 0).any() else None,
            }
    return out


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))
