# Conformal Reranking

Code for *Conformal Reranking: Adaptive Prediction Sets with Coverage Guarantees, and How Calibration Drift Breaks Them*.

Split conformal prediction turns a reranker's fixed top-k into an adaptive set with a finite-sample coverage guarantee. The margin-to-top nonconformity score is efficient and robust to cross-domain calibration drift.

## Files
- `conformal.py` — core conformal scores
- `run_experiment.py`, `journal_extra.py` — main experiments
- `build_data.py`, `build_amazon_hard.py`, `pilot_scifact.py` — data preparation
- `make_figures.py` — figures
