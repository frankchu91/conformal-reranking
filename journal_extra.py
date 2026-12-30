#!/usr/bin/env python3
"""Journal-expansion extra analyses for W conformal reranking.

Uses ONLY existing score files in data/ (cross-encoder scores everywhere;
stored BM25 scores for SciFact). Amazon BM25 scores do not exist in data/,
so they are computed here from the source metadata heads in paper2
(meta_*_head.jsonl) with the exact candidate text the cross-encoder saw
(easy: title+body truncated to 80 words; hard: title only), BM25
k1=1.2/b=0.75, idf over the eligible-item corpus of the category -- the
same BM25 formula build_data.py used for SciFact. Computed Amazon BM25
scores are dumped to data/amazon_bm25.jsonl for reproducibility.

Analyses (results/journal_extra.json):
 1 pool_size_truncation   m=10/20/30 (top-m by ranker score; plus SciFact
                          BM25-pool-order truncation sensitivity)
 2 alpha_fine_grid        alpha in 0.01..0.50, within-domain, 6 methods
 3 bm25_second_ranker     BM25 within + 5x5 drift + CE agreement + paired diffs
 4 score_transforms       sigmoid / temperature, recalibrated vs test-only,
                          APS temperature grid
 5 conditional_strata     cal-tercile/quintile strata, set-size bins,
                          Mondrian vs global, worst-stratum coverage
 6 recalibration_curves   target-n curve (target-only vs source+target pooled)
 7 bootstrap_ci           test bootstrap, paired diffs, calibration bootstrap
 8 set_size_distribution  full histograms, quantiles, covered/missed split

Coverage is conditional on gold in (truncated) pool unless labelled
unconditional. Splits replicate run_experiment.py exactly (SciFact
train/test; Amazon sort-by-pool + Random(42) shuffle half/half).
Sanity: m=30 / alpha=0.10 within-domain CE and SciFact-BM25 numbers are
checked against results/full_summary.json and reported in meta.sanity.
"""
import json, math, os, random, re
from collections import Counter
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
METHODS = ["rank", "thresh", "margin", "z", "aps", "aps_T5"]
DOMAINS = ["scifact", "beauty_hard", "sports_hard", "beauty_easy", "sports_easy"]
rng = np.random.default_rng(20261230)

# ---------------------------------------------------------------- loading
def load_raw():
    """records[domain] = {'cal': [...], 'test': [...]}; each record:
    {query, cand, mask(list bool), ce(list), bm25(list or None), query_len}"""
    out = {}
    rows = [json.loads(l) for l in open(f"{ROOT}/data/scifact_scores.jsonl")]
    rec = {"cal": [], "test": []}
    for r in rows:
        gold = set(r["gold"])
        rec["cal" if r["split"] == "train" else "test"].append({
            "query": r["query"], "cand": r["cand"],
            "mask": [c in gold for c in r["cand"]],
            "ce": r["sc"], "bm25": r["bm25"],
            "query_len": len(r["query"].split()), "n_gold": len(gold)})
    out["scifact"] = rec
    for name, fname in [("beauty_easy", "amazon_beauty"), ("sports_easy", "amazon_sports"),
                        ("beauty_hard", "amazon_beauty_hard"),
                        ("sports_hard", "amazon_sports_hard")]:
        rows = [json.loads(l) for l in open(f"{ROOT}/data/{fname}.jsonl")]
        rows.sort(key=lambda r: r["pool"])
        idx = list(range(len(rows))); random.Random(42).shuffle(idx)
        half = len(rows) // 2
        cal_idx = set(idx[:half])
        rec = {"cal": [], "test": []}
        for i, r in enumerate(rows):
            rec["cal" if i in cal_idx else "test"].append({
                "query": r["query"], "cand": r["cand"], "pool": r["pool"],
                "mask": [c == r["target_id"] for c in r["cand"]],
                "ce": r["sc"], "bm25": None,
                "query_len": len(r["query"].split()), "n_gold": 1})
        out[name] = rec
    return out

# ------------------------------------------------- Amazon BM25 (computed)
AMZ_META = {"beauty": ("meta_All_Beauty_head.jsonl", "All Beauty"),
            "sports": ("meta_Sports_and_Outdoors_head.jsonl", "Sports & Outdoors")}
AMZ_DIR = "/home/hatch/workspace/eb1a-papers/paper2-marketing-copy-bias/data"
tok = lambda t: re.findall(r"[a-z0-9]+", t.lower())

def amazon_items(cat):
    """Replicates build_data.load_amazon eligibility + dedup."""
    fname, main_cat = AMZ_META[cat]
    items = []
    for line in open(f"{AMZ_DIR}/{fname}", encoding="utf-8", errors="ignore"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("main_category") != main_cat:
            continue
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

def bm25_index(docs):
    """docs: list of token lists. Returns (idf dict, avgdl, doc tf/len lists)."""
    N = len(docs); df = Counter()
    for t in docs:
        for w in set(t):
            df[w] += 1
    idf = {w: math.log(1 + (N - c + 0.5) / (c + 0.5)) for w, c in df.items()}
    avgdl = sum(len(t) for t in docs) / N
    return idf, avgdl

def bm25_score(qtoks, dtoks, idf, avgdl):
    tf = Counter(dtoks); dl = len(dtoks); s = 0.0
    for w in set(qtoks):
        if w not in idf or w not in tf:
            continue
        f = tf[w]
        s += idf[w] * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * dl / avgdl))
    return s

def add_amazon_bm25(raw):
    """Fill bm25 for Amazon records; return provenance dict. Candidate text =
    what CE saw: easy title+body[:80 words], hard title only. Corpus/idf over
    eligible items rendered the same way."""
    prov = {}
    dump = []
    for cat in ["beauty", "sports"]:
        items = amazon_items(cat)
        by_id = {it["id"]: it for it in items}
        texts = {
            "easy": {it["id"]: " ".join(f"{it['title']}. {it['body']}".split()[:80])
                     for it in items},
            "hard": {it["id"]: it["title"] for it in items},
        }
        for kind in ["easy", "hard"]:
            docs = [tok(texts[kind][it["id"]]) for it in items]
            idf, avgdl = bm25_index(docs)
            dtoks = {it["id"]: tok(texts[kind][it["id"]]) for it in items}
            domain = f"{cat}_{kind}"
            missing = 0; n = 0
            for split in ["cal", "test"]:
                for r in raw[domain][split]:
                    qt = tok(r["query"]); scores = []
                    for c in r["cand"]:
                        if c not in dtoks:
                            missing += 1; scores.append(0.0)
                        else:
                            scores.append(bm25_score(qt, dtoks[c], idf, avgdl))
                    r["bm25"] = scores; n += 1
                    dump.append({"domain": domain, "split": split,
                                 "pool": r.get("pool"), "bm25": scores})
            prov[domain] = {"corpus_n_eligible": len(items), "avgdl": avgdl,
                            "n_queries_scored": n, "missing_candidates": missing,
                            "candidate_text": ("title+body 80w" if kind == "easy"
                                               else "title only")}
            print(f"bm25 {domain}: corpus={len(items)} avgdl={avgdl:.1f} "
                  f"queries={n} missing={missing}", flush=True)
    with open(f"{ROOT}/data/amazon_bm25.jsonl", "w") as f:
        for d in dump:
            f.write(json.dumps(d) + "\n")
    return prov

# ------------------------------------------------------- matrix representation
class Feats:
    """Sorted-score matrices for one (domain, split, ranker, transform, m)."""
    def __init__(self, records, score_key="ce", transform=None, m=30,
                 truncate="score"):
        S, best_rank, gold_in, qlen, ngold = [], [], [], [], []
        for r in records:
            s = np.asarray(r[score_key], dtype=float)
            if transform is not None:
                s = transform(s)
            mask = np.asarray(r["mask"], dtype=bool)
            if truncate == "score":
                keep = np.argsort(-s, kind="stable")[:m]
            else:  # pool order
                keep = np.arange(min(m, len(s)))
            s, mask = s[keep], mask[keep]
            order = np.argsort(-s, kind="stable")
            s, mask = s[order], mask[order]
            S.append(s)
            gold_in.append(bool(mask.any()))
            best_rank.append(int(np.argmax(mask)) + 1 if mask.any() else m + 1)
            qlen.append(r["query_len"]); ngold.append(r["n_gold"])
        self.S = np.array(S); self.m = m
        self.best_rank = np.array(best_rank); self.gold_in = np.array(gold_in)
        self.query_len = np.array(qlen, dtype=float)
        self.n_gold = np.array(ngold, dtype=float)
        self.n = len(records)
        self.top1 = self.S[:, 0]
        self.margin12 = self.S[:, 0] - self.S[:, 1] if m > 1 else np.zeros(self.n)
        self.mean = self.S.mean(1); self.std = self.S.std(1)
        self.best_score = np.where(self.gold_in,
                                   self.S[np.arange(self.n),
                                          np.minimum(self.best_rank, m) - 1],
                                   np.nan)
        self.nc = {
            "rank": self.best_rank.astype(float),
            "thresh": -self.best_score,
            "margin": self.top1 - self.best_score,
            "z": -(self.best_score - self.mean) / (self.std + 1e-9),
        }
        for T in [0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0]:
            name = "aps" if T == 1.0 else f"aps_T{int(T) if T == int(T) else T}"
            cum = self.cum_softmax(T)
            self.nc[name] = cum[np.arange(self.n),
                                np.minimum(self.best_rank, m) - 1]
        # per-query sorted margin-to-top (ascending) for fast size(qhat)
        self.D = self.top1[:, None] - self.S          # ascending rows
        self.Z = (self.S - self.mean[:, None]) / (self.std[:, None] + 1e-9)

    def cum_softmax(self, T):
        z = self.S / T; z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return np.cumsum(e / e.sum(1, keepdims=True), axis=1)

    def sizes(self, method, qhat):
        """qhat scalar -> (n,) sizes for ALL queries (gold or not)."""
        if math.isinf(qhat):
            return np.full(self.n, self.m)
        if method == "rank":
            return np.full(self.n, min(self.m, int(qhat)))
        if method == "thresh":
            return np.maximum(1, (self.S >= -qhat).sum(1))
        if method == "margin":
            return np.maximum(1, (self.D <= qhat).sum(1))
        if method == "z":
            return np.maximum(1, (self.Z >= -qhat).sum(1))
        if method.startswith("aps"):
            T = 1.0 if method == "aps" else float(method.split("_T")[1])
            cum = self.cum_softmax(T)
            return np.minimum(self.m, (cum < qhat).sum(1) + 1)
        raise ValueError(method)

    def covered(self, method, qhat):
        return self.gold_in & (self.best_rank <= self.sizes(method, qhat))

def qhat_of(cal, method, alpha):
    a = np.sort(cal.nc[method][cal.gold_in])
    n = len(a); k = math.ceil((n + 1) * (1 - alpha))
    return float("inf") if k > n else float(a[k - 1])

def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]

def eval_pair(cal, test, alpha, methods=METHODS):
    out = {}
    for meth in methods:
        q = qhat_of(cal, meth, alpha)
        sizes = test.sizes(meth, q); cov = test.covered(meth, q)
        gi = test.gold_in
        out[meth] = {
            "qhat": None if math.isinf(q) else q,
            "n_test": int(test.n), "n_test_gold_in_pool": int(gi.sum()),
            "pool_hit_rate": float(gi.mean()),
            "coverage_cond": float(cov[gi].mean()) if gi.any() else None,
            "coverage_cond_wilson95": wilson(int(cov[gi].sum()), int(gi.sum())),
            "coverage_uncond": float(cov.mean()),
            "mean_size_cond": float(sizes[gi].mean()) if gi.any() else None,
            "mean_size_all": float(sizes.mean()),
            "median_size_cond": float(np.median(sizes[gi])) if gi.any() else None,
            "p90_size_cond": float(np.percentile(sizes[gi], 90)) if gi.any() else None,
            "frac_size1_cond": float((sizes[gi] == 1).mean()) if gi.any() else None,
            "frac_size_full_cond": float((sizes[gi] == test.m).mean()) if gi.any() else None,
        }
    return out

def domain_rank_stats(feats):
    gi = feats.gold_in; r = feats.best_rank[gi]
    return {"n": int(feats.n), "n_gold_in_pool": int(gi.sum()),
            "pool_hit_rate": float(gi.mean()),
            "rank1_frac_cond": float((r == 1).mean()),
            "median_best_rank_cond": float(np.median(r)),
            "mean_best_rank_cond": float(r.mean()),
            "fixed_topk_coverage_cond": {
                str(k): float((r <= k).mean()) for k in [1, 3, 5, 10, 20, 30] if k <= feats.m},
            "mean_top1_score": float(feats.top1.mean()),
            "mean_margin12": float(feats.margin12.mean())}

# ---------------------------------------------------------------- analyses
def main():
    raw = load_raw()
    prov_bm25 = add_amazon_bm25(raw)
    R = {"meta": {
        "script": "journal_extra.py", "seed": 20261230,
        "domains": DOMAINS, "methods": METHODS,
        "splits": "SciFact train(cal)/test; Amazon sort-by-pool + Random(42) half/half (replicates run_experiment.py)",
        "coverage": "conditional on gold in pool unless *_uncond",
        "amazon_bm25_provenance": prov_bm25,
        "scifact_bm25_provenance": "stored bm25 field in data/scifact_scores.jsonl (pool = BM25 top-30, so BM25 ranker is evaluated inside its own pool)",
        "truncation_primary": "top-m by ranker score; gold may fall out (pool_hit_rate reported); cal excludes gold-out queries",
    }}
    F = {(d, sp, rk): Feats(raw[d][sp], rk) for d in DOMAINS
         for sp in ["cal", "test"] for rk in ["ce", "bm25"]}

    # sanity vs full_summary.json
    full = json.load(open(f"{ROOT}/results/full_summary.json"))
    san = {}
    for d in DOMAINS:
        e = eval_pair(F[(d, "cal", "ce")], F[(d, "test", "ce")], 0.10)
        san[d] = {m: {"cov_diff": e[m]["coverage_cond"] - full["within"][d]["0.1"][m]["coverage"],
                      "size_diff": e[m]["mean_size_cond"] - full["within"][d]["0.1"][m]["mean_size"]}
                  for m in METHODS}
    e = eval_pair(F[("scifact", "cal", "bm25")], F[("scifact", "test", "bm25")], 0.10)
    san["scifact_bm25"] = {m: {"cov_diff": e[m]["coverage_cond"] - full["scifact_bm25_within"]["0.1"][m]["coverage"],
                               "size_diff": e[m]["mean_size_cond"] - full["scifact_bm25_within"]["0.1"][m]["mean_size"]}
                           for m in METHODS}
    maxdiff = max(abs(v["cov_diff"]) for d in san.values() for v in d.values())
    R["meta"]["sanity_vs_full_summary_alpha010"] = {"max_abs_cov_diff": maxdiff, "detail": san}
    print(f"sanity max |cov diff| vs full_summary = {maxdiff:.2e}", flush=True)

    # ---- 1. pool-size truncation
    trunc = {}
    for d in DOMAINS:
        trunc[d] = {}
        for m in [10, 20, 30]:
            cal = Feats(raw[d]["cal"], "ce", m=m); test = Feats(raw[d]["test"], "ce", m=m)
            trunc[d][str(m)] = {
                "cal_n": cal.n, "cal_gold_in": int(cal.gold_in.sum()),
                "cal_pool_hit_rate": float(cal.gold_in.mean()),
                "test_pool_hit_rate": float(test.gold_in.mean()),
                "alpha_0.05": eval_pair(cal, test, 0.05),
                "alpha_0.10": eval_pair(cal, test, 0.10)}
    # SciFact retrieval-pool-order truncation (cand order = BM25 order), CE scores
    sf_order = {}
    for m in [10, 20, 30]:
        cal = Feats(raw["scifact"]["cal"], "ce", m=m, truncate="pool")
        test = Feats(raw["scifact"]["test"], "ce", m=m, truncate="pool")
        sf_order[str(m)] = {"cal_gold_in": int(cal.gold_in.sum()),
                            "test_pool_hit_rate": float(test.gold_in.mean()),
                            "alpha_0.10": eval_pair(cal, test, 0.10)}
    R["pool_size_truncation"] = {"by_ce_score_top_m": trunc,
                                 "scifact_by_bm25_pool_order": sf_order}
    for d in DOMAINS:
        for m in ["10", "20", "30"]:
            t = trunc[d][m]; a = t["alpha_0.10"]
            print(f"trunc {d} m={m} hit={t['test_pool_hit_rate']:.3f} "
                  f"margin cov_c={a['margin']['coverage_cond']:.3f} cov_u={a['margin']['coverage_uncond']:.3f} "
                  f"size={a['margin']['mean_size_cond']:.2f} rank size={a['rank']['mean_size_cond']:.1f} "
                  f"rank cov_u={a['rank']['coverage_uncond']:.3f}", flush=True)

    # ---- 2. alpha fine grid (CE within)
    alphas = [0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    grid = {}
    for d in DOMAINS:
        grid[d] = {str(a): eval_pair(F[(d, "cal", "ce")], F[(d, "test", "ce")], a)
                   for a in alphas}
    R["alpha_fine_grid"] = {"alphas": alphas, "within_ce": grid}
    for d in DOMAINS:
        print(f"alpha-grid {d} margin:", " ".join(
            f"a={a}:cov{grid[d][str(a)]['margin']['coverage_cond']:.3f}/sz{grid[d][str(a)]['margin']['mean_size_cond']:.1f}"
            for a in alphas), flush=True)

    # ---- 3. BM25 second ranker, all domains
    bm = {"rank_stats": {}, "within": {}, "drift_alpha_0.10": {},
          "ce_vs_bm25_agreement": {}, "paired_margin_bm25_minus_ce_alpha_0.10": {}}
    for d in DOMAINS:
        bm["rank_stats"][d] = {"ce_test": domain_rank_stats(F[(d, "test", "ce")]),
                               "bm25_test": domain_rank_stats(F[(d, "test", "bm25")]),
                               "ce_cal": domain_rank_stats(F[(d, "cal", "ce")]),
                               "bm25_cal": domain_rank_stats(F[(d, "cal", "bm25")])}
        bm["within"][d] = {f"alpha_{a}": eval_pair(F[(d, "cal", "bm25")],
                                                   F[(d, "test", "bm25")], a)
                           for a in [0.05, 0.10, 0.20]}
        # agreement on test pools (pool order scores)
        sp, top1_agree, gold_rank_corr = [], [], []
        for r in raw[d]["test"]:
            ce = np.asarray(r["ce"]); b = np.asarray(r["bm25"])
            # Spearman via rank correlation
            rc = np.argsort(np.argsort(-ce)); rb = np.argsort(np.argsort(-b))
            sp.append(np.corrcoef(rc, rb)[0, 1])
            top1_agree.append(int(np.argmax(ce) == np.argmax(b)))
        fce, fbm = F[(d, "test", "ce")], F[(d, "test", "bm25")]
        both = fce.gold_in & fbm.gold_in
        bm["ce_vs_bm25_agreement"][d] = {
            "mean_spearman_per_query": float(np.nanmean(sp)),
            "top1_agreement_frac": float(np.mean(top1_agree)),
            "gold_best_rank_pearson": float(np.corrcoef(
                fce.best_rank[both], fbm.best_rank[both])[0, 1])}
        # paired margin size/coverage diff (cond on gold in pool; same pool)
        q_ce = qhat_of(F[(d, "cal", "ce")], "margin", 0.10)
        q_bm = qhat_of(F[(d, "cal", "bm25")], "margin", 0.10)
        gi = fce.gold_in
        dsize = (fbm.sizes("margin", q_bm) - fce.sizes("margin", q_ce))[gi].astype(float)
        dcov = (fbm.covered("margin", q_bm).astype(float)
                - fce.covered("margin", q_ce).astype(float))[gi]
        B = 10000; idx = rng.integers(0, len(dsize), (B, len(dsize)))
        bs = dsize[idx].mean(1); bc = dcov[idx].mean(1)
        bm["paired_margin_bm25_minus_ce_alpha_0.10"][d] = {
            "n": int(gi.sum()), "mean_size_diff": float(dsize.mean()),
            "size_diff_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
            "coverage_diff": float(dcov.mean()),
            "coverage_diff_ci95": [float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))]}
    for cd in DOMAINS:
        for td in DOMAINS:
            bm["drift_alpha_0.10"][f"{cd}->{td}"] = eval_pair(
                F[(cd, "cal", "bm25")], F[(td, "test", "bm25")], 0.10)
    R["bm25_second_ranker"] = bm
    for d in DOMAINS:
        a = bm["within"][d]["alpha_0.1"]
        print(f"bm25 {d} rank1={bm['rank_stats'][d]['bm25_test']['rank1_frac_cond']:.3f} "
              f"(ce {bm['rank_stats'][d]['ce_test']['rank1_frac_cond']:.3f}) "
              f"margin cov={a['margin']['coverage_cond']:.3f} size={a['margin']['mean_size_cond']:.2f} "
              f"rank size={a['rank']['mean_size_cond']:.1f} thresh cov={a['thresh']['coverage_cond']:.3f} "
              f"size={a['thresh']['mean_size_cond']:.2f}", flush=True)
    for pair, a in bm["drift_alpha_0.10"].items():
        print(f"bm25-drift {pair} margin cov={a['margin']['coverage_cond']:.3f} sz={a['margin']['mean_size_cond']:.1f} "
              f"thresh cov={a['thresh']['coverage_cond']:.3f} sz={a['thresh']['mean_size_cond']:.1f} "
              f"rank cov={a['rank']['coverage_cond']:.3f}", flush=True)

    # ---- 4. score transforms
    sigmoid = lambda s: 1.0 / (1.0 + np.exp(-np.clip(s, -60, 60)))
    transforms = {
        "raw": None,
        "sigmoid": sigmoid,
        "sigmoid_T0.5": lambda s: sigmoid(s / 0.5),
        "sigmoid_T2": lambda s: sigmoid(s / 2.0),
        "sigmoid_T5": lambda s: sigmoid(s / 5.0),
        "linear_T0.5": lambda s: s / 0.5,
        "linear_T2": lambda s: s / 2.0,
        "linear_T5": lambda s: s / 5.0,
    }
    tr = {"recalibrated_alpha_0.10": {}, "test_only_alpha_0.10": {},
          "aps_temperature_grid_alpha_0.10": {}}
    for d in DOMAINS:
        tr["recalibrated_alpha_0.10"][d] = {}
        tr["test_only_alpha_0.10"][d] = {}
        for name, fn in transforms.items():
            cal_t = Feats(raw[d]["cal"], "ce", transform=fn)
            test_t = Feats(raw[d]["test"], "ce", transform=fn)
            tr["recalibrated_alpha_0.10"][d][name] = eval_pair(cal_t, test_t, 0.10)
            # test-only: qhat from raw cal, applied in transformed units
            out = {}
            for meth in METHODS:
                q = qhat_of(F[(d, "cal", "ce")], meth, 0.10)
                sizes = test_t.sizes(meth, q); cov = test_t.covered(meth, q)
                gi = test_t.gold_in
                out[meth] = {"qhat_raw_units": q,
                             "coverage_cond": float(cov[gi].mean()),
                             "mean_size_cond": float(sizes[gi].mean())}
            tr["test_only_alpha_0.10"][d][name] = out
        aps_methods = ["aps_T0.5", "aps", "aps_T2", "aps_T3", "aps_T5", "aps_T10", "aps_T20"]
        tr["aps_temperature_grid_alpha_0.10"][d] = eval_pair(
            F[(d, "cal", "ce")], F[(d, "test", "ce")], 0.10, methods=aps_methods)
    R["score_transforms"] = tr
    for d in ["scifact", "beauty_hard"]:
        for name in transforms:
            a = tr["recalibrated_alpha_0.10"][d][name]
            b = tr["test_only_alpha_0.10"][d][name]
            print(f"transform {d} {name}: recal margin cov={a['margin']['coverage_cond']:.3f} sz={a['margin']['mean_size_cond']:.2f} "
                  f"thresh cov={a['thresh']['coverage_cond']:.3f} sz={a['thresh']['mean_size_cond']:.2f} | "
                  f"test-only margin cov={b['margin']['coverage_cond']:.3f} sz={b['margin']['mean_size_cond']:.2f} "
                  f"thresh cov={b['thresh']['coverage_cond']:.3f} sz={b['thresh']['mean_size_cond']:.2f}", flush=True)
        print(f"aps-T {d}:", " ".join(
            f"{m}:cov{v['coverage_cond']:.3f}/sz{v['mean_size_cond']:.1f}"
            for m, v in tr["aps_temperature_grid_alpha_0.10"][d].items()), flush=True)

    # ---- 5. conditional strata + Mondrian
    def strata_block(d, method, alpha=0.10, n_bins=3):
        cal, test = F[(d, "cal", "ce")], F[(d, "test", "ce")]
        q = qhat_of(cal, method, alpha)
        sizes, cov = test.sizes(method, q), test.covered(method, q)
        gi = test.gold_in
        feats = {"margin12": (cal.margin12, test.margin12),
                 "top1_score": (cal.top1, test.top1),
                 "score_std": (cal.std, test.std),
                 "query_len": (cal.query_len, test.query_len)}
        if d == "scifact":
            feats["n_gold"] = (cal.n_gold, test.n_gold)
        out = {}
        for fname, (cv, tv) in feats.items():
            cuts = np.percentile(cv[cal.gold_in],
                                 [100 * i / n_bins for i in range(1, n_bins)])
            grp = np.searchsorted(cuts, tv, side="left")
            groups = []
            for g in range(n_bins):
                sel = gi & (grp == g)
                groups.append({
                    "n": int(sel.sum()),
                    "coverage": float(cov[sel].mean()) if sel.any() else None,
                    "coverage_wilson95": wilson(int(cov[sel].sum()), int(sel.sum())),
                    "mean_size": float(sizes[sel].mean()) if sel.any() else None})
            covs = [g["coverage"] for g in groups if g["coverage"] is not None]
            out[fname] = {"cal_cuts": [float(c) for c in cuts], "groups": groups,
                          "worst_group_coverage": min(covs),
                          "coverage_range": max(covs) - min(covs)}
        # set-size bins (self-diagnostic)
        bins = [(1, 1), (2, 5), (6, 10), (11, 20), (21, 30)]
        out["predicted_set_size_bin"] = {"groups": [
            {"bin": f"{lo}-{hi}", "n": int((gi & (sizes >= lo) & (sizes <= hi)).sum()),
             "coverage": (float(cov[gi & (sizes >= lo) & (sizes <= hi)].mean())
                          if (gi & (sizes >= lo) & (sizes <= hi)).any() else None),
             "mean_size": (float(sizes[gi & (sizes >= lo) & (sizes <= hi)].mean())
                           if (gi & (sizes >= lo) & (sizes <= hi)).any() else None)}
            for lo, hi in bins]}
        return out

    def mondrian_block(d, method, alpha=0.10, fname="margin12", n_bins=3):
        cal, test = F[(d, "cal", "ce")], F[(d, "test", "ce")]
        cv = {"margin12": cal.margin12, "top1_score": cal.top1}[fname]
        tv = {"margin12": test.margin12, "top1_score": test.top1}[fname]
        cuts = np.percentile(cv[cal.gold_in],
                             [100 * i / n_bins for i in range(1, n_bins)])
        cgrp = np.searchsorted(cuts, cv, side="left")
        tgrp = np.searchsorted(cuts, tv, side="left")
        qhats = []
        for g in range(n_bins):
            a = np.sort(cal.nc[method][cal.gold_in & (cgrp == g)])
            k = math.ceil((len(a) + 1) * (1 - alpha))
            qhats.append(float("inf") if k > len(a) else float(a[k - 1]))
        sizes = np.zeros(test.n, dtype=int); cov = np.zeros(test.n, dtype=bool)
        for g in range(n_bins):
            sel = tgrp == g
            sub = Feats.__new__(Feats)
            # reuse full-test sizes then mask (sizes are per-query independent)
            sizes[sel] = test.sizes(method, qhats[g])[sel]
        cov = test.gold_in & (test.best_rank <= sizes)
        gi = test.gold_in
        per = []
        for g in range(n_bins):
            sel = gi & (tgrp == g)
            per.append({"n": int(sel.sum()),
                        "coverage": float(cov[sel].mean()) if sel.any() else None,
                        "mean_size": float(sizes[sel].mean()) if sel.any() else None})
        return {"cuts": [float(c) for c in cuts],
                "qhats": [None if math.isinf(q) else q for q in qhats],
                "overall_coverage": float(cov[gi].mean()),
                "overall_mean_size": float(sizes[gi].mean()),
                "worst_group_coverage": min(p["coverage"] for p in per),
                "per_group": per}

    cond = {"strata_tercile_alpha_0.10": {}, "strata_quintile_margin12_alpha_0.10": {},
            "mondrian_margin12_tercile_alpha_0.10": {}}
    for d in DOMAINS:
        cond["strata_tercile_alpha_0.10"][d] = {
            m: strata_block(d, m) for m in ["margin", "thresh", "rank", "z"]}
        cond["strata_quintile_margin12_alpha_0.10"][d] = {
            m: strata_block(d, m, n_bins=5)["margin12"] for m in ["margin", "thresh"]}
        cond["mondrian_margin12_tercile_alpha_0.10"][d] = {
            m: mondrian_block(d, m) for m in ["margin", "thresh", "rank", "z"]}
    R["conditional_strata"] = cond
    for d in DOMAINS:
        s = cond["strata_tercile_alpha_0.10"][d]["margin"]
        mo = cond["mondrian_margin12_tercile_alpha_0.10"][d]["margin"]
        print(f"strata {d} margin by margin12 tercile cov="
              f"{[round(g['coverage'],3) for g in s['margin12']['groups']]} "
              f"size={[round(g['mean_size'],1) for g in s['margin12']['groups']]} "
              f"worst={s['margin12']['worst_group_coverage']:.3f} | mondrian cov={mo['overall_coverage']:.3f} "
              f"sz={mo['overall_mean_size']:.2f} worst={mo['worst_group_coverage']:.3f} "
              f"per={[round(p['coverage'],3) for p in mo['per_group']]}", flush=True)

    # ---- 6. recalibration curves (target-only vs source+target pooled)
    def recal_curve(src, tgt, alpha=0.10, reps=500):
        scal, tcal, ttest = F[(src, "cal", "ce")], F[(tgt, "cal", "ce")], F[(tgt, "test", "ce")]
        methods = ["margin", "thresh", "rank", "z"]
        out = {"source_only": eval_pair(scal, ttest, alpha, methods),
               "target_cal_pool_n": int(tcal.gold_in.sum()), "curve": {}}
        tpool = np.where(tcal.gold_in)[0]
        for n in [10, 25, 50, 75, 100, 150, 200, 300]:
            if n > len(tpool):
                continue
            entry = {}
            for variant in ["target_only", "source_plus_target"]:
                per = {m: {"cov": [], "size": []} for m in methods}
                # qhat per rep
                qhats = {m: [] for m in methods}
                for rep in range(reps):
                    sel = rng.choice(tpool, n, replace=False)
                    for m in methods:
                        a = tcal.nc[m][sel]
                        if variant == "source_plus_target":
                            a = np.concatenate([scal.nc[m][scal.gold_in], a])
                        a = np.sort(a); k = math.ceil((len(a) + 1) * (1 - alpha))
                        qhats[m].append(float("inf") if k > len(a) else float(a[k - 1]))
                gi = ttest.gold_in
                for m in methods:
                    qs = np.array(qhats[m])
                    # vectorized sizes/cov over reps: (reps, n_test)
                    if m == "margin":
                        sz = np.maximum(1, (ttest.D[None, :, :] <= qs[:, None, None]).sum(2))
                        cv = (ttest.nc[m][None, :] <= qs[:, None]) | (ttest.best_rank[None, :] == 1)
                    elif m == "thresh":
                        sz = np.maximum(1, (ttest.S[None, :, :] >= -qs[:, None, None]).sum(2))
                        cv = (ttest.nc[m][None, :] <= qs[:, None]) | (ttest.best_rank[None, :] == 1)
                    elif m == "z":
                        sz = np.maximum(1, (ttest.Z[None, :, :] >= -qs[:, None, None]).sum(2))
                        cv = (ttest.nc[m][None, :] <= qs[:, None]) | (ttest.best_rank[None, :] == 1)
                    else:  # rank
                        sz = np.tile(np.minimum(ttest.m, qs.astype(int))[:, None], (1, ttest.n))
                        cv = ttest.nc[m][None, :] <= qs[:, None]
                    cv = cv & gi[None, :]
                    per[m]["cov"] = cv[:, gi].mean(1)
                    per[m]["size"] = sz[:, gi].mean(1)
                entry[variant] = {m: {
                    "cov_mean": float(np.mean(per[m]["cov"])),
                    "cov_sd": float(np.std(per[m]["cov"])),
                    "cov_p5": float(np.percentile(per[m]["cov"], 5)),
                    "cov_p95": float(np.percentile(per[m]["cov"], 95)),
                    "size_mean": float(np.mean(per[m]["size"])),
                    "size_sd": float(np.std(per[m]["size"]))} for m in methods}
            out["curve"][str(n)] = entry
        return out

    pairs = [("scifact", "beauty_hard"), ("scifact", "sports_hard"),
             ("beauty_hard", "scifact"), ("sports_hard", "scifact"),
             ("beauty_easy", "scifact"), ("beauty_hard", "sports_hard"),
             ("sports_hard", "beauty_hard")]
    R["recalibration_curves"] = {f"{s}->{t}": recal_curve(s, t) for s, t in pairs}
    for s, t in pairs:
        rc = R["recalibration_curves"][f"{s}->{t}"]
        line = f"recal {s}->{t} margin src cov={rc['source_only']['margin']['coverage_cond']:.3f} sz={rc['source_only']['margin']['mean_size_cond']:.1f} | "
        for n, e in rc["curve"].items():
            line += (f"n{n}:tgt {e['target_only']['margin']['cov_mean']:.3f}±{e['target_only']['margin']['cov_sd']:.3f}/"
                     f"{e['target_only']['margin']['size_mean']:.1f} pool {e['source_plus_target']['margin']['cov_mean']:.3f}/"
                     f"{e['source_plus_target']['margin']['size_mean']:.1f}  ")
        print(line, flush=True)

    # ---- 7. bootstrap CIs
    boot = {"test_bootstrap_alpha_0.10": {}, "paired_vs_rank_alpha_0.10": {},
            "calibration_bootstrap_alpha_0.10": {}}
    B = 10000
    for d in DOMAINS:
        cal, test = F[(d, "cal", "ce")], F[(d, "test", "ce")]
        gi = np.where(test.gold_in)[0]
        idx = rng.integers(0, len(gi), (B, len(gi)))
        boot["test_bootstrap_alpha_0.10"][d] = {}
        sizes_d, cov_d = {}, {}
        for m in METHODS:
            q = qhat_of(cal, m, 0.10)
            sizes_d[m] = test.sizes(m, q)[gi].astype(float)
            cov_d[m] = test.covered(m, q)[gi].astype(float)
            bc = cov_d[m][idx].mean(1); bs = sizes_d[m][idx].mean(1)
            boot["test_bootstrap_alpha_0.10"][d][m] = {
                "n": int(len(gi)), "coverage": float(cov_d[m].mean()),
                "coverage_ci95": [float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))],
                "mean_size": float(sizes_d[m].mean()),
                "mean_size_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        boot["paired_vs_rank_alpha_0.10"][d] = {}
        for m in ["margin", "thresh", "z", "aps", "aps_T5"]:
            ds = sizes_d[m] - sizes_d["rank"]; dc = cov_d[m] - cov_d["rank"]
            bs = ds[idx].mean(1); bc = dc[idx].mean(1)
            boot["paired_vs_rank_alpha_0.10"][d][f"{m}_minus_rank"] = {
                "size_diff": float(ds.mean()),
                "size_diff_ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                "frac_boot_size_diff_lt0": float((bs < 0).mean()),
                "coverage_diff": float(dc.mean()),
                "coverage_diff_ci95": [float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))]}
        # calibration bootstrap: resample cal nc (with replacement, same n),
        # recompute qhat, evaluate on fixed test
        boot["calibration_bootstrap_alpha_0.10"][d] = {}
        Bc = 2000
        cal_gi = np.where(cal.gold_in)[0]
        for m in ["margin", "thresh", "rank", "z"]:
            nc_cal = cal.nc[m][cal.gold_in]
            qs = []
            for rep in range(Bc):
                a = np.sort(rng.choice(nc_cal, len(nc_cal), replace=True))
                k = math.ceil((len(a) + 1) * 0.90)
                qs.append(float("inf") if k > len(a) else float(a[k - 1]))
            qs = np.array(qs)
            gi_mask = test.gold_in
            if m == "margin":
                sz = np.maximum(1, (test.D[None, :, :] <= qs[:, None, None]).sum(2))
                cv = (test.nc[m][None, :] <= qs[:, None]) | (test.best_rank[None, :] == 1)
            elif m == "thresh":
                sz = np.maximum(1, (test.S[None, :, :] >= -qs[:, None, None]).sum(2))
                cv = (test.nc[m][None, :] <= qs[:, None]) | (test.best_rank[None, :] == 1)
            elif m == "z":
                sz = np.maximum(1, (test.Z[None, :, :] >= -qs[:, None, None]).sum(2))
                cv = (test.nc[m][None, :] <= qs[:, None]) | (test.best_rank[None, :] == 1)
            else:
                sz = np.tile(np.minimum(test.m, np.where(np.isinf(qs), test.m, qs).astype(int))[:, None],
                             (1, test.n))
                cv = test.nc[m][None, :] <= qs[:, None]
            covs = (cv & gi_mask[None, :])[:, gi_mask].mean(1)
            sizes_m = sz[:, gi_mask].mean(1)
            boot["calibration_bootstrap_alpha_0.10"][d][m] = {
                "cal_n": int(len(nc_cal)),
                "qhat_point": qhat_of(cal, m, 0.10),
                "qhat_ci95": [float(np.percentile(qs[np.isfinite(qs)], 2.5)),
                              float(np.percentile(qs[np.isfinite(qs)], 97.5))],
                "coverage_mean": float(covs.mean()), "coverage_sd": float(covs.std()),
                "coverage_ci95": [float(np.percentile(covs, 2.5)), float(np.percentile(covs, 97.5))],
                "mean_size_mean": float(sizes_m.mean()),
                "mean_size_ci95": [float(np.percentile(sizes_m, 2.5)),
                                   float(np.percentile(sizes_m, 97.5))]}
    R["bootstrap_ci"] = boot
    for d in DOMAINS:
        b = boot["test_bootstrap_alpha_0.10"][d]["margin"]
        p = boot["paired_vs_rank_alpha_0.10"][d]["margin_minus_rank"]
        c = boot["calibration_bootstrap_alpha_0.10"][d]["margin"]
        print(f"boot {d} margin cov={b['coverage']:.3f} CI{[round(x,3) for x in b['coverage_ci95']]} "
              f"size={b['mean_size']:.2f} CI{[round(x,2) for x in b['mean_size_ci95']]} | "
              f"vs rank dsize={p['size_diff']:.2f} CI{[round(x,2) for x in p['size_diff_ci95']]} "
              f"dcov={p['coverage_diff']:.3f} | cal-boot cov sd={c['coverage_sd']:.3f} "
              f"CI{[round(x,3) for x in c['coverage_ci95']]}", flush=True)

    # ---- 8. set-size distribution
    dist = {}
    for d in DOMAINS:
        cal, test = F[(d, "cal", "ce")], F[(d, "test", "ce")]
        gi = test.gold_in
        dist[d] = {}
        for alpha in [0.05, 0.10, 0.20]:
            dist[d][f"alpha_{alpha}"] = {}
            for m in METHODS:
                q = qhat_of(cal, m, alpha)
                sizes = test.sizes(m, q)[gi]; cov = test.covered(m, q)[gi]
                hist = np.bincount(sizes, minlength=31)[1:31]
                dist[d][f"alpha_{alpha}"][m] = {
                    "n": int(gi.sum()), "coverage": float(cov.mean()),
                    "histogram_size_1_to_30": [int(x) for x in hist],
                    "mean": float(sizes.mean()), "sd": float(sizes.std()),
                    "quantiles": {f"p{p}": float(np.percentile(sizes, p))
                                  for p in [10, 25, 50, 75, 90, 95, 99]},
                    "frac_le": {str(k): float((sizes <= k).mean())
                                for k in [1, 3, 5, 10, 20]},
                    "frac_full30": float((sizes == 30).mean()),
                    "mean_size_covered": float(sizes[cov].mean()) if cov.any() else None,
                    "mean_size_missed": float(sizes[~cov].mean()) if (~cov).any() else None,
                    "corr_size_best_rank": (float(np.corrcoef(
                        sizes, test.best_rank[gi])[0, 1]) if sizes.std() > 0 else None),
                    "corr_size_margin12": (float(np.corrcoef(
                        sizes, test.margin12[gi])[0, 1])
                        if sizes.std() > 0 and test.margin12[gi].std() > 0 else None),
                }
    R["set_size_distribution"] = dist
    for d in DOMAINS:
        a = dist[d]["alpha_0.1"]["margin"]
        print(f"dist {d} margin a=.10 mean={a['mean']:.2f} sd={a['sd']:.2f} "
              f"q={ {k: round(v,1) for k,v in a['quantiles'].items()} } "
              f"frac<=5={a['frac_le']['5']:.3f} full={a['frac_full30']:.3f} "
              f"cov_sz={a['mean_size_covered']:.2f} miss_sz={a['mean_size_missed']}", flush=True)

    with open(f"{ROOT}/results/journal_extra.json", "w") as f:
        json.dump(R, f, indent=1)
    print("DONE -> results/journal_extra.json + data/amazon_bm25.jsonl")

if __name__ == "__main__":
    main()
