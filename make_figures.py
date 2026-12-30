#!/usr/bin/env python3
"""Figures from results/full_summary.json."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(f"{ROOT}/results/full_summary.json"))

# Fig 1: coverage-size frontier (alpha sweep), 3 domains
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for ax, dom in zip(axes, ["scifact", "beauty_hard", "sports_hard"]):
    for m, style in [("rank", "o-"), ("margin", "s-"), ("thresh", "^--")]:
        pts = [(R["alpha_sweep"][dom][a][m]["mean_size"],
                R["alpha_sweep"][dom][a][m]["coverage"])
               for a in R["alpha_sweep"][dom]]
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], style, label=m, ms=4)
    ax.axhline(0.9, color="gray", lw=0.8, ls=":")
    ax.set_title(dom); ax.set_xlabel("mean set size"); ax.grid(alpha=0.3)
axes[0].set_ylabel("empirical coverage"); axes[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(f"{ROOT}/fig_frontier.pdf"); plt.close(fig)

# Fig 2: drift coverage heatmap-ish bars at alpha=0.10, margin vs thresh
pairs = list(R["drift_alpha010"].keys())
fig, ax = plt.subplots(figsize=(10, 3.6))
x = np.arange(len(pairs)); w = 0.38
ax.bar(x - w/2, [R["drift_alpha010"][p]["margin"]["coverage"] for p in pairs], w, label="margin")
ax.bar(x + w/2, [R["drift_alpha010"][p]["thresh"]["coverage"] for p in pairs], w, label="thresh")
ax.axhline(0.9, color="red", lw=1, ls="--", label="target 0.90")
ax.set_xticks(x); ax.set_xticklabels(pairs, rotation=30, ha="right", fontsize=8)
ax.set_ylabel("coverage at $\\alpha=0.10$"); ax.set_ylim(0, 1.05); ax.legend()
ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(f"{ROOT}/fig_drift.pdf"); plt.close(fig)
print("figures done")
