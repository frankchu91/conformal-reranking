#!/usr/bin/env python3
"""Amazon-hard: same pools as build_data.py, but query = first 8 content
keywords of target BODY excluding title tokens, candidate text = title only.
Cross-field matching; pilot showed title-keyword known-item is degenerate
(99% rank-1, K4). Run with paper2 venv python."""
import argparse, importlib.util, json, os, time
ROOT = "/home/hatch/workspace/eb1a-papers/paper18-conformal-reranking"
spec = importlib.util.spec_from_file_location(
    "rexp", "/home/hatch/workspace/eb1a-papers/paper2-marketing-copy-bias/run_experiment.py")
rexp = importlib.util.module_from_spec(spec); spec.loader.exec_module(rexp)
from build_data import load_amazon

def hard_query(item):
    title_toks = set(rexp.content_tokens(item["title"]))
    seen, kws = set(), []
    for t in rexp.content_tokens(item["body"]):
        if t not in seen and t not in title_toks:
            seen.add(t); kws.append(t)
        if len(kws) >= 8:
            break
    return " ".join(kws)

def run(scorer, name, fname, main_cat, n_pools):
    items = load_amazon(fname, main_cat)
    by_id = {it["id"]: it for it in items}
    pools = [json.loads(l) for l in open(f"{ROOT}/data/amazon_{name}.jsonl")]
    pools.sort(key=lambda r: r["pool"])
    pools = pools[:n_pools]
    out_path = f"{ROOT}/data/amazon_{name}_hard.jsonl"
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path):
            done.add(json.loads(l)["pool"])
    fout = open(out_path, "a"); t0 = time.time(); skipped = 0
    for r in pools:
        if r["pool"] in done:
            continue
        target = by_id[r["target_id"]]
        q = hard_query(target)
        if len(q.split()) < 4:
            skipped += 1; continue
        pairs = [(q, by_id[c]["title"]) for c in r["cand"]]
        sc = scorer.score(pairs, batch=64)
        fout.write(json.dumps({"pool": r["pool"], "query": q,
                               "target_id": r["target_id"],
                               "cand": r["cand"], "sc": sc}) + "\n")
        fout.flush()
        if r["pool"] % 100 == 0:
            print(name, r["pool"], f"{time.time()-t0:.0f}s", flush=True)
    fout.close()
    print(name, "done skipped", skipped, f"{time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pools", type=int, default=400)
    ap.add_argument("--what", default="all")
    a = ap.parse_args()
    scorer = rexp.CrossEncoder()
    if a.what in ("beauty", "all"):
        run(scorer, "beauty", "meta_All_Beauty_head.jsonl", "All Beauty", a.n_pools)
    if a.what in ("sports", "all"):
        run(scorer, "sports", "meta_Sports_and_Outdoors_head.jsonl",
            "Sports & Outdoors", a.n_pools)
    print("HARD BUILD DONE")
