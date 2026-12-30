#!/usr/bin/env python3
"""Pilot: SciFact only, from paper16 CE cache (train 121 cal / test 300 eval)."""
import json, sys
from collections import defaultdict
sys.path.insert(0, "/home/hatch/workspace/eb1a-papers/paper18-conformal-reranking")
from conformal import query_features, evaluate

BASE = "/home/hatch/workspace/eb1a-papers/paper3-judge-family-bias/data/scifact"
CACHE = "/home/hatch/workspace/eb1a-papers/paper16-exposure-gini/results"

def load_qrels(split):
    q = defaultdict(set)
    for i, line in enumerate(open(f"{BASE}/qrels/{split}.tsv")):
        if i == 0: continue
        a, b, s = line.strip().split("\t")
        if int(s) > 0: q[a].add(b)
    return q

def load_feats(split):
    qrels = load_qrels(split)
    feats, misses, total = [], 0, 0
    for line in open(f"{CACHE}/ce_cache_{split}.jsonl"):
        r = json.loads(line); total += 1
        gold = qrels.get(r["q"], set())
        mask = [c in gold for c in r["cand"]]
        f = query_features(r["sc"], mask)
        if f is None: misses += 1
        else: feats.append(f)
    return feats, misses, total

for split in ["train", "test"]:
    feats, misses, total = load_feats(split)
    ranks = [f["best_rank"] for f in feats]
    import statistics
    print(split, "total", total, "pool_hit", len(feats), "miss", misses,
          "hit_rate", round(len(feats)/total,3),
          "rank1_frac", round(sum(r==1 for r in ranks)/len(ranks),3),
          "median_best_rank", statistics.median(ranks),
          "mean_best_score", round(statistics.mean(f["best_score"] for f in feats),2))

cal, _, _ = load_feats("train")
test, _, _ = load_feats("test")
res = evaluate(cal, test)
print(json.dumps(res, indent=1))
# fixed top-k baselines on test (conditional on pool hit)
for k in [1,3,5,10,20]:
    cov = sum(f["best_rank"]<=k for f in test)/len(test)
    print(f"fixed top-{k}: conditional coverage {cov:.3f}")
json.dump(res, open("/home/hatch/workspace/eb1a-papers/paper18-conformal-reranking/results/pilot_scifact.json","w"), indent=1)
