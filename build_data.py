#!/usr/bin/env python3
"""Build score files for W conformal reranking. Local CPU only, zero spend.

SciFact: BM25 top-30 pool for ALL train (809) + test (300) queries with
qrels; MiniLM cross-encoder scores (reuse paper16 cache where candidate
list matches, score the rest). Also stores BM25 scores for baseline.
Amazon: known-item pools (target + 29 hard negatives) for All_Beauty and
Sports_and_Outdoors metadata heads; same cross-encoder.
Run with paper2 venv python (onnxruntime/tokenizers).
"""
import argparse, importlib.util, json, math, os, random, re, time
from collections import Counter, defaultdict

ROOT = "/home/hatch/workspace/eb1a-papers/paper18-conformal-reranking"
spec = importlib.util.spec_from_file_location(
    "rexp", "/home/hatch/workspace/eb1a-papers/paper2-marketing-copy-bias/run_experiment.py")
rexp = importlib.util.module_from_spec(spec); spec.loader.exec_module(rexp)

# ---------------- SciFact ----------------
SF = "/home/hatch/workspace/eb1a-papers/paper3-judge-family-bias/data/scifact"
CACHE16 = "/home/hatch/workspace/eb1a-papers/paper16-exposure-gini/results"

def scifact(scorer, limit=None):
    corpus = [json.loads(l) for l in open(SF + "/corpus.jsonl")]
    docs = {d["_id"]: (d.get("title", "") + " " + d.get("text", ""))[:1200] for d in corpus}
    queries = {}
    for l in open(SF + "/queries.jsonl"):
        r = json.loads(l); queries[r["_id"]] = r["text"]
    tok = lambda t: re.findall(r"[a-z0-9]+", t.lower())
    dtoks = {i: tok(t) for i, t in docs.items()}
    N = len(docs); df = Counter()
    for t in dtoks.values():
        for w in set(t): df[w] += 1
    avg = sum(len(t) for t in dtoks.values()) / N
    inv = defaultdict(list)
    for i, t in dtoks.items():
        for w in set(t): inv[w].append(i)
    dtf = {i: Counter(t) for i, t in dtoks.items()}
    dlen = {i: len(t) for i, t in dtoks.items()}

    def bm25(query, k=30):
        scores = Counter(); qt = tok(query)
        for w in set(qt):
            if w not in df: continue
            idf = math.log(1 + (N - df[w] + 0.5) / (df[w] + 0.5))
            for i in inv.get(w, []):
                tf = dtf[i][w]
                scores[i] += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * dlen[i] / avg))
        ranked = sorted(scores, key=lambda i: (-scores[i], i))[:k]
        return ranked, [scores[i] for i in ranked]

    out_path = f"{ROOT}/data/scifact_scores.jsonl"
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path):
            r = json.loads(l); done.add((r["split"], r["q"]))
    cache = {}
    for split in ["train", "test"]:
        p = f"{CACHE16}/ce_cache_{split}.jsonl"
        if os.path.exists(p):
            for l in open(p):
                r = json.loads(l); cache[(split, r["q"])] = (r["cand"], r["sc"])
    fout = open(out_path, "a")
    for split in ["train", "test"]:
        qrels = defaultdict(set)
        for i, line in enumerate(open(f"{SF}/qrels/{split}.tsv")):
            if i == 0: continue
            a, b, s = line.strip().split("\t")
            if int(s) > 0: qrels[a].add(b)
        qids = sorted([q for q in qrels if q in queries], key=lambda x: int(x))
        if limit: qids = qids[:limit]
        n_new = n_cache = n_skip = 0; t0 = time.time()
        for qi, q in enumerate(qids):
            if (split, q) in done:
                n_skip += 1; continue
            cand, bm = bm25(queries[q], 30)
            if (split, q) in cache and cache[(split, q)][0] == cand:
                sc = cache[(split, q)][1]; n_cache += 1
            else:
                sc = scorer.score([(queries[q], docs[i][:300]) for i in cand], batch=64)
                n_new += 1
            fout.write(json.dumps({"split": split, "q": q, "query": queries[q],
                                   "cand": cand, "sc": sc, "bm25": bm,
                                   "gold": sorted(qrels[q])}) + "\n")
            fout.flush()
            if qi % 100 == 0:
                print(f"scifact {split} {qi}/{len(qids)} new={n_new} cache={n_cache} "
                      f"skip={n_skip} {time.time()-t0:.0f}s", flush=True)
        print(f"scifact {split} done new={n_new} cache={n_cache} skip={n_skip} "
              f"{time.time()-t0:.0f}s", flush=True)
    fout.close()

# ---------------- Amazon ----------------
AMZ = "/home/hatch/workspace/eb1a-papers/paper2-marketing-copy-bias/data"

def load_amazon(fname, main_cat):
    items = []
    for line in open(f"{AMZ}/{fname}", encoding="utf-8", errors="ignore"):
        try: r = json.loads(line)
        except json.JSONDecodeError: continue
        if r.get("main_category") != main_cat: continue
        title = (r.get("title") or "").strip()
        body = " ".join((r.get("features") or []) + (r.get("description") or []))
        body = re.sub(r"\s+", " ", body).strip()
        if len(title.split()) >= 4 and len(body.split()) >= 15 and r.get("parent_asin"):
            items.append({"id": r["parent_asin"], "title": title, "body": body})
    seen, out = set(), []
    for it in items:
        if it["id"] not in seen:
            seen.add(it["id"]); out.append(it)
    return out

def amazon(scorer, name, fname, main_cat, n_pools=800, pool_size=30, seed=42):
    items = load_amazon(fname, main_cat)
    print(f"amazon {name}: eligible items={len(items)}", flush=True)
    pools = rexp.build_pools(items, n_pools, pool_size, seed)
    print(f"amazon {name}: pools={len(pools)}", flush=True)
    out_path = f"{ROOT}/data/amazon_{name}.jsonl"
    done = set()
    if os.path.exists(out_path):
        for l in open(out_path):
            done.add(json.loads(l)["pool"])
    fout = open(out_path, "a"); t0 = time.time()
    for pi, pool in enumerate(pools):
        if pi in done: continue
        pairs = [(pool["query"], rexp.candidate_text(c)) for c in pool["candidates"]]
        sc = scorer.score(pairs, batch=64)
        fout.write(json.dumps({
            "pool": pi, "query": pool["query"],
            "target_id": pool["candidates"][0]["id"],
            "cand": [c["id"] for c in pool["candidates"]],
            "sc": sc}) + "\n")
        fout.flush()
        if pi % 100 == 0:
            print(f"amazon {name} {pi}/{len(pools)} {time.time()-t0:.0f}s", flush=True)
    fout.close()
    print(f"amazon {name} done {time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", choices=["scifact", "beauty", "sports", "all"], default="all")
    ap.add_argument("--n-pools", type=int, default=800)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    scorer = rexp.CrossEncoder()
    if a.what in ("scifact", "all"): scifact(scorer, a.limit)
    if a.what in ("beauty", "all"):
        amazon(scorer, "beauty", "meta_All_Beauty_head.jsonl", "All Beauty", a.n_pools)
    if a.what in ("sports", "all"):
        amazon(scorer, "sports", "meta_Sports_and_Outdoors_head.jsonl",
               "Sports & Outdoors", a.n_pools)
    print("BUILD DONE")
