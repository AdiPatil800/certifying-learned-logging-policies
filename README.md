# Certifying Learned Logging Policies: Finite-Sample Quadratic-Risk Guarantees for Bootstrapped RL Targets

**AAAI-27 Main Technical Track**  
**Author:** Aditya Satish Patil (Department of Mechanical Engineering, University of Minnesota -- Twin Cities)  
**Contact:** `patil255@umn.edu`

- **Project Website:** https://adipatil800.github.io/certifying-learned-logging-policies/
- **Paper (Author Copy, AAAI-27):** https://adipatil800.github.io/certifying-learned-logging-policies/static/pdfs/Patil_AAAI27.pdf
- **Technical Supplement (full proofs, range derivations, and experiment protocols):** [`paper/supplement.pdf`](paper/supplement.pdf) ([LaTeX source](paper/supplement.tex))

## Overview

Learned behavior (or logging) policies can reduce the variance of importance-sampling (IS) estimators, but finite-data fitting may instead make an individual fitted logger worse by undersampling rare, high-impact actions. This repository provides the complete implementation, experiment configurations, logged results, unit tests, and technical supplement for our AAAI-27 post-training logging-policy audit:

- **Paired change-of-measure audit & exact on-policy fallback** (`src/robust_bpo.py`): Simultaneous empirical-Bernstein upper bounds, predictable betting $e$-processes for optional stopping, and budget-aware deployment certificates for scalar or vector estimators with a common mean.
- **Candidate-aware full-horizon verification lower bound** ($\Omega(2^H)$) and **frozen $K$-step bootstrapped targets** whose mean is logger-invariant without assuming bootstrap accuracy.
- **Reproducible benchmarks** (`scripts/`, `configs/`, `results/`):
  - Learned DOpt two-stage stochastic fork (including pairing, Hoeffding, alpha-spending, betting, and budget-aware comparisons)
  - 20-seed stochastic continuous-state CartPole ($K \in \{3, 5, 10\}$ value and policy-gradient risk certification, held-out and direct deployment checks, dynamics shifts, neural models, ablations, and downstream value regression)
  - Audit of the unmodified public BPO implementation and one-step clipped contextual FQE residual targets across 10 actors
  - Public Gymnasium tasks (CliffWalking, Blackjack, Taxi, FrozenLake) and continuous-action Gaussian density bands

## Repository Structure

```text
.
├── src/                # Core paired audit, bounds, betting e-process, and benchmark utilities
├── configs/            # Immutable JSON experiment configurations
├── scripts/            # Experiment runners and figure generation script
├── experiments/        # Provenance-logged runner and append-only execution ledger
├── results/            # Saved experiment results and replicate records
├── figures/            # Paper figure generated from saved results
├── tests/              # Deterministic unit tests for identities, bounds, and artifacts
├── paper/
│   ├── supplement.pdf  # Compiled Technical Supplement (proofs & experiment details)
│   ├── supplement.tex  # Technical Supplement LaTeX source
│   └── BUILD.md        # Detailed experiment reproduction instructions
├── environment.yml     # Conda environment specification
└── LICENSE             # MIT License
```

## Quick Start

Create the Python environment:

```bash
conda env create -f environment.yml
conda activate robust-bpo-audit
```

Run the unit tests and regenerate the main paper figure from saved results:

```bash
PYTHONPATH=. python3 -m unittest tests/test_robust_bpo.py -v
PYTHONPATH=. python3 scripts/build_robust_bpo_figures.py
```

For commands to rerun every experiment (including the isolated upstream BPO environment pinned to commit `e20ea9bf31aea0b67230fcbee387f1b9d8fa2034`), see [`paper/BUILD.md`](paper/BUILD.md).

## Citation

```bibtex
@inproceedings{patil2027certifying,
  title     = {Certifying Learned Logging Policies: Finite-Sample Quadratic-Risk Guarantees for Bootstrapped RL Targets},
  author    = {Patil, Aditya Satish},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027}
}
```
