#!/usr/bin/env python3
"""W conformal reranking: full analysis from data/*.jsonl score files.

Domains: SciFact (cal=train queries, test=test queries), Amazon Beauty /
Sports known-item pools (deterministic 400/400 cal/test split, seed 42).
All coverage is conditional on gold in pool; pool-hit rate reported apart.
"""
import json, math, os, random, statistics, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conformal import (query_features, evaluate, conformal_quantile,
                       predict_size_and_cover, wilson_ci)

ROOT = os.path.dirname(os.path.abspath(__file__))
METHODS = ["rank", "thresh", "margin", "z", "aps", "aps_T5"]
rng = np.random.default_rng(42)

def load_scifact():
    cal, test, cal_bm, test_bm = [], [], [], []
    stats = {}
    rows = [json.loads(l) for l in open(f"{ROOT}/data/scifact_scores.jsonl")]
    for split, feats, feats_bm in [("train", cal, cal_bm), ("test", test, test_bm)]:
        sub = [r for r in rows if r["split"] == split]
        miss = 0
        for r in sub:
            gold = set(r["gold"])
            mask = [c in gold for c in r["cand"]]
            f = query_features(r["sc"], mask)
            fb = query_features(r["bm25"], mask)
            if f is None:
                miss += 1
            else:
                f["query_len"] = len(r["query"].split()); feats.append(f)
            if fb is not None:
                feats_bm.append(fb)
        stats[split] = {"n_queries": len(sub), "pool_hit": len(sub) - miss,
                        "pool_hit_rate": (len(sub) - miss) / len(sub)}
    return cal, test, cal_bm, test_bm, stats

def load_amazon(name):
    rows = [json.loads(l) for l in open(f"{ROOT}/data/amazon_{name}.jsonl")]
    rows.sort(key=lambda r: r["pool"])
    idx = list(range(len(rows))); random.Random(42).shuffle(idx)
    half = len(rows) // 2
    cal_idx, test_idx = set(idx[:half]), set(idx[half:])
    cal, test = [], []
    for i, r in enumerate(rows):
        mask = [c == r["target_id"] for c in r["cand"]]
        f = query_features(r["sc"], mask)
        assert f is not None  # gold in pool by construction
        f["query_len"] = len(r["query"].split())
        (cal if i in cal_idx else test).append(f)
    return cal, test, {"n_pools": len(rows), "pool_hit_rate": 1.0}

def domain_summary(feats):
    ranks = [f["best_rank"] for f in feats]
    return {
        "n": len(feats),
        "rank1_frac": float(np.mean([r == 1 for r in ranks])),
        "median_best_rank": float(np.median(ranks)),
        "mean_best_rank": float(np.mean(ranks)),
        "mean_best_gold_score": float(np.mean([f["best_score"] for f in feats])),
        "mean_top1_score": float(np.mean([f["top1_score"] for f in feats])),
        "mean_margin12": float(np.mean([f["margin12"] for f in feats])),
        "fixed_topk_coverage": {str(k): float(np.mean([r <= k for r in ranks]))
                                for k in [1, 3, 5, 10, 20]},
    }

def eval_with_ci(cal, test, alphas=(0.05, 0.10, 0.20)):
    res = evaluate(cal, test, alphas=alphas, methods=METHODS)
    for a in res:
        for m in res[a]:
            k = round(res[a][m]["coverage"] * len(test))
            lo, hi = wilson_ci(k, len(test))
            res[a][m]["coverage_wilson95"] = [lo, hi]
    return res

def paired_size_diff(cal, test, alpha=0.10, m1="margin", m2="rank", n_boot=2000):
    q1 = conformal_quantile([f["nc"][m1] for f in cal], alpha)
    q2 = conformal_quantile([f["nc"][m2] for f in cal], alpha)
    d = np.array([predict_size_and_cover(f, m1, q1)[0] -
                  predict_size_and_cover(f, m2, q2)[0] for f in test], dtype=float)
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return {"mean_diff": float(d.mean()),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}

def split_half(feats, alpha=0.10, reps=200):
    """Repeated random cal/test split-half: exchangeable-regime check."""
    out = {m: {"cov": [], "size": []} for m in METHODS}
    n = len(feats)
    for rep in range(reps):
        idx = rng.permutation(n); half = n // 2
        cal = [feats[i] for i in idx[:half]]; test = [feats[i] for i in idx[half:]]
        r = evaluate(cal, test, alphas=(alpha,), methods=METHODS)[str(alpha)]
        for m in METHODS:
            out[m]["cov"].append(r[m]["coverage"]); out[m]["size"].append(r[m]["mean_size"])
    return {m: {"cov_mean": float(np.mean(v["cov"])), "cov_sd": float(np.std(v["cov"])),
                "cov_p5": float(np.percentile(v["cov"], 5)),
                "size_mean": float(np.mean(v["size"])), "size_sd": float(np.std(v["size"]))}
            for m, v in out.items()}

def strata(cal, test, method="margin", alpha=0.10):
    q = conformal_quantile([f["nc"][method] for f in cal], alpha)
    res = {}
    for feat_name in ["margin12", "top1_score", "score_std"]:
        vals = np.array([f[feat_name] for f in test])
        cuts = np.percentile(vals, [33.3, 66.7])
        groups = []
        for gi in range(3):
            sub = [f for f, v in zip(test, vals)
                   if (v <= cuts[0] if gi == 0 else v > cuts[1] if gi == 2
                       else cuts[0] < v <= cuts[1])]
            sizes = [predict_size_and_cover(f, method, q)[0] for f in sub]
            covs = [predict_size_and_cover(f, method, q)[1] for f in sub]
            groups.append({"n": len(sub), "coverage": float(np.mean(covs)),
                           "mean_size": float(np.mean(sizes))})
        res[feat_name] = {"cuts": [float(c) for c in cuts], "terciles": groups}
    return res

def cal_size_sensitivity(cal_pool, test, alpha=0.10, reps=200):
    out = {}
    for n in [25, 50, 100, 200, 400]:
        if n > len(cal_pool): continue
        per = {m: {"cov": [], "size": []} for m in ["rank", "margin", "thresh"]}
        for rep in range(reps):
            idx = rng.choice(len(cal_pool), n, replace=False)
            cal = [cal_pool[i] for i in idx]
            r = evaluate(cal, test, alphas=(alpha,),
                         methods=list(per))[str(alpha)]
            for m in per:
                per[m]["cov"].append(r[m]["coverage"]); per[m]["size"].append(r[m]["mean_size"])
        out[str(n)] = {m: {"cov_mean": float(np.mean(v["cov"])),
                           "cov_sd": float(np.std(v["cov"])),
                           "size_mean": float(np.mean(v["size"])),
                           "size_sd": float(np.std(v["size"]))} for m, v in per.items()}
    return out

def recalibration(source_cal, target_cal_pool, target_test, alpha=0.10, reps=200):
    """Coverage on target_test when calibrating on source vs n target examples."""
    out = {"source_only": evaluate(source_cal, target_test, alphas=(alpha,),
                                   methods=METHODS)[str(alpha)]}
    for n in [25, 50, 100, 200]:
        if n > len(target_cal_pool): continue
        per = {m: {"cov": [], "size": []} for m in ["rank", "margin", "thresh"]}
        for rep in range(reps):
            idx = rng.choice(len(target_cal_pool), n, replace=False)
            cal = [target_cal_pool[i] for i in idx]
            r = evaluate(cal, target_test, alphas=(alpha,),
                         methods=list(per))[str(alpha)]
            for m in per:
                per[m]["cov"].append(r[m]["coverage"]); per[m]["size"].append(r[m]["mean_size"])
        out[f"target_n{n}"] = {m: {"cov_mean": float(np.mean(v["cov"])),
                                   "cov_sd": float(np.std(v["cov"])),
                                   "size_mean": float(np.mean(v["size"]))}
                               for m, v in per.items()}
    return out


def transform_feats(feats, shift=0.0, scale=1.0):
    """Rebuild feats with scores transformed; gold identity tracked via best_rank
    is NOT sufficient (need full mask) -- instead transform sorted scores and
    keep best_rank, which is invariant under shift/positive scale."""
    out = []
    for f in feats:
        s = f["scores_sorted"] * scale + shift
        mask = [False] * len(s); mask[f["best_rank"] - 1] = True
        # only best gold marked: coverage event (best gold in set) unchanged
        nf = query_features(list(s), mask)
        out.append(nf)
    return out

def shift_scale(cal, test, alpha=0.10):
    out = {}
    for name, kw in [("shift+2", dict(shift=2.0)), ("shift-2", dict(shift=-2.0)),
                     ("shift+5", dict(shift=5.0)), ("scale0.5", dict(scale=0.5)),
                     ("scale2", dict(scale=2.0))]:
        tt = transform_feats(test, **kw)
        out[name] = evaluate(cal, tt, alphas=(alpha,), methods=METHODS)[str(alpha)]
    return out

def mondrian(cal, test, method="margin", alpha=0.10, feat_name="margin12"):
    vals = np.array([f[feat_name] for f in cal])
    cuts = np.percentile(vals, [33.3, 66.7])
    def grp(v):
        return 0 if v <= cuts[0] else 2 if v > cuts[1] else 1
    qhats = []
    for gi in range(3):
        sub = [f for f in cal if grp(f[feat_name]) == gi]
        qhats.append(conformal_quantile([f["nc"][method] for f in sub], alpha))
    sizes, covs, per = [], [], {0: [[], []], 1: [[], []], 2: [[], []]}
    for f in test:
        gi = grp(f[feat_name])
        size, cov, _ = predict_size_and_cover(f, method, qhats[gi])
        sizes.append(size); covs.append(cov)
        per[gi][0].append(size); per[gi][1].append(cov)
    return {"cuts": [float(c) for c in cuts], "qhats": qhats,
            "overall_coverage": float(np.mean(covs)),
            "overall_mean_size": float(np.mean(sizes)),
            "per_group": {str(k): {"n": len(v[0]), "coverage": float(np.mean(v[1])),
                                   "mean_size": float(np.mean(v[0]))}
                          for k, v in per.items()}}

def main():
    sf_cal, sf_test, sf_cal_bm, sf_test_bm, sf_stats = load_scifact()
    be_cal, be_test, be_stats = load_amazon("beauty")
    sp_cal, sp_test, sp_stats = load_amazon("sports")
    beh_cal, beh_test, beh_stats = load_amazon("beauty_hard")
    sph_cal, sph_test, sph_stats = load_amazon("sports_hard")
    domains = {"scifact": (sf_cal, sf_test), "beauty_hard": (beh_cal, beh_test),
               "sports_hard": (sph_cal, sph_test),
               "beauty_easy": (be_cal, be_test), "sports_easy": (sp_cal, sp_test)}
    R = {"pool_stats": {"scifact": sf_stats, "beauty_easy": be_stats,
                        "sports_easy": sp_stats, "beauty_hard": beh_stats,
                        "sports_hard": sph_stats},
         "domain_summary": {}, "within": {}, "drift_alpha010": {},
         "drift_alpha005": {}}
    for name, (cal, test) in domains.items():
        R["domain_summary"][name] = {"cal": domain_summary(cal),
                                     "test": domain_summary(test)}
        R["within"][name] = eval_with_ci(cal, test)
        print(name, "cal", len(cal), "test", len(test),
              "rank1", round(R["domain_summary"][name]["test"]["rank1_frac"], 3),
              flush=True)
        for a in ["0.05", "0.1", "0.2"]:
            for m in METHODS:
                r = R["within"][name][a][m]
                print(f"  {name} a={a} {m:7s} cov={r['coverage']:.3f} "
                      f"size={r['mean_size']:.2f} med={r['median_size']:.0f}", flush=True)
    # drift matrix
    for alpha, key in [(0.10, "drift_alpha010"), (0.05, "drift_alpha005")]:
        for cname, (cal, _) in domains.items():
            for tname, (_, test) in domains.items():
                R[key][f"{cname}->{tname}"] = evaluate(
                    cal, test, alphas=(alpha,), methods=METHODS)[str(alpha)]
        print(key, "done", flush=True)
        for pair, r in R[key].items():
            print(" ", pair, {m: (round(r[m]["coverage"], 3),
                                  round(r[m]["mean_size"], 1)) for m in METHODS},
                  flush=True)
    # BM25-score conformal baseline (SciFact)
    R["scifact_bm25_within"] = eval_with_ci(sf_cal_bm, sf_test_bm)
    # paired size diffs
    R["paired_size_diff_alpha010"] = {
        name: {f"{m}_minus_rank": paired_size_diff(cal, test, 0.10, m, "rank")
               for m in ["margin", "thresh", "z", "aps"]}
        for name, (cal, test) in domains.items()}
    # exchangeable split-half (SciFact pooled pool-hit + beauty pooled)
    R["split_half_scifact_pooled"] = split_half(sf_cal + sf_test)
    R["split_half_beauty_hard_pooled"] = split_half(beh_cal + beh_test)
    print("split-half", json.dumps(R["split_half_scifact_pooled"], indent=1), flush=True)
    # strata (margin, alpha .10)
    R["strata_margin_alpha010"] = {name: strata(cal, test)
                                   for name, (cal, test) in domains.items()}
    # calibration size
    R["cal_size_scifact"] = cal_size_sensitivity(sf_cal, sf_test)
    R["cal_size_beauty_hard"] = cal_size_sensitivity(beh_cal, beh_test)
    # recalibration remedies
    R["recal_beautyhard_to_sportshard"] = recalibration(beh_cal, sph_cal, sph_test)
    R["recal_sportshard_to_beautyhard"] = recalibration(sph_cal, beh_cal, beh_test)
    R["recal_scifact_to_beautyhard"] = recalibration(sf_cal, beh_cal, beh_test)
    R["recal_beautyhard_to_scifact"] = recalibration(beh_cal, sf_cal, sf_test)
    R["recal_beautyeasy_to_scifact"] = recalibration(be_cal, sf_cal, sf_test)
    # alpha sweep frontier (within, margin vs rank vs thresh)
    sweep = {}
    for name, (cal, test) in domains.items():
        alphas = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
        sweep[name] = evaluate(cal, test, alphas=alphas,
                               methods=["rank", "margin", "thresh"])
    R["alpha_sweep"] = sweep
    R["shift_scale_alpha010"] = {name: shift_scale(cal, test)
                                 for name, (cal, test) in domains.items()}
    R["mondrian_margin_alpha010"] = {name: mondrian(cal, test)
                                     for name, (cal, test) in domains.items()}
    json.dump(R, open(f"{ROOT}/results/full_summary.json", "w"), indent=1)
    print("DONE -> results/full_summary.json")

if __name__ == "__main__":
    main()
