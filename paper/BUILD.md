# Build and Verification Guide

## 1. Principal Python Environment

Create and activate the principal environment for all NumPy/Gymnasium experiments, unit tests, and figure generation:

```bash
conda env create -f environment.yml
conda activate robust-bpo-audit
```

The official BPO runs use an isolated Python 3.10 environment pinned to the upstream commit. Recreate the upstream checkout and runtime if you want to rerun those long experiments (note that upstream `requirements.txt` leaves some transitive dependency versions unpinned; see `paper/supplement.pdf` §8.11 for the exact versions recorded during our runs):

```bash
git clone https://github.com/sacktock/BPO.git third_party/BPO
git -C third_party/BPO checkout e20ea9bf31aea0b67230fcbee387f1b9d8fa2034
python3.10 -m venv .venv-bpo
.venv-bpo/bin/pip install -r third_party/BPO/requirements.txt
```

## 2. Unit Tests and Figure Generation

From the repository root:

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -v
PYTHONPATH=. python3 scripts/build_robust_bpo_figures.py
```

`scripts/build_robust_bpo_figures.py` regenerates `figures/robust_bpo_results.pdf` directly from the saved JSON files in `results/` (cross-checking every plotted summary against the raw records). It uses ReportLab together with the URW Helvetica Type 1 fonts (`uhvr8a`, `uhvb8a`, `uhvro8a`) from TeX Live via `kpsewhich`.

## 3. Rebuilding the Technical Supplement

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
pdflatex -interaction=nonstopmode -halt-on-error supplement.tex
cd ..
```

This builds `paper/supplement.pdf` directly from `paper/supplement.tex`.

## 4. Reproducing Saved Experiment Results

All saved experiment outputs are committed under `results/`; rerun individual scripts only if modifying experiment code:

```bash
PYTHONPATH=. python3 experiments/run_logged.py \
  --config configs/robust_bpo_dopt_audit.json \
  --output results/robust_bpo_dopt_audit.json \
  --seed 20260718 -- \
  python3 scripts/run_robust_bpo_dopt_audit.py
PYTHONPATH=. python3 experiments/run_logged.py \
  --config configs/robust_bpo_continuous_gaussian.json \
  --output results/robust_bpo_continuous_gaussian.json \
  --seed 20260721 -- \
  python3 scripts/run_robust_bpo_continuous_gaussian.py
PYTHONPATH=. python3 experiments/run_logged.py \
  --config configs/robust_bpo_stochastic_cartpole_blocks.json \
  --output results/robust_bpo_stochastic_cartpole_blocks.json \
  --seed 20260727 -- \
  python3 scripts/run_robust_bpo_stochastic_cartpole_blocks.py
PYTHONPATH=. python3 scripts/run_robust_bpo_block_cliffwalking.py
PYTHONPATH=. python3 scripts/run_robust_bpo_block_taxi.py
PYTHONPATH=. python3 scripts/run_robust_bpo_block_blackjack.py
PYTHONPATH=. python3 scripts/run_robust_bpo_frozenlake.py
PYTHONPATH=. python3 scripts/run_robust_bpo_gate.py
PYTHONPATH=. python3 scripts/run_robust_bpo_stagewise.py
PYTHONPATH=. .venv-bpo/bin/python experiments/run_logged.py \
  --config configs/robust_bpo_official_cartpole_audit.json \
  --output results/robust_bpo_official_cartpole_audit.json \
  --seed 0 -- \
  .venv-bpo/bin/python scripts/run_robust_bpo_official_cartpole_audit.py
PYTHONPATH=. .venv-bpo/bin/python experiments/run_logged.py \
  --config configs/robust_bpo_official_cartpole_multiactor_residual.json \
  --output results/robust_bpo_official_cartpole_multiactor_residual.json \
  --seed 20260728 -- \
  .venv-bpo/bin/python scripts/run_robust_bpo_official_cartpole_multiactor_residual.py
PYTHONPATH=. .venv-bpo/bin/python experiments/run_logged.py \
  --config configs/robust_bpo_official_cartpole_residual.json \
  --output results/robust_bpo_official_cartpole_residual.json \
  --seed 20260714 -- \
  .venv-bpo/bin/python scripts/run_robust_bpo_official_cartpole_residual.py
PYTHONPATH=. .venv-bpo/bin/python scripts/run_robust_bpo_official_cartpole_neural_residual.py
PYTHONPATH=. .venv-bpo/bin/python experiments/run_logged.py \
  --config configs/robust_bpo_cartpole_value_learning.json \
  --output results/robust_bpo_cartpole_value_learning.json \
  --seed 20260716 -- \
  .venv-bpo/bin/python scripts/run_robust_bpo_cartpole_value_learning.py
PYTHONPATH=. .venv-bpo/bin/python experiments/run_logged.py \
  --config configs/robust_bpo_cartpole_shift.json \
  --output results/robust_bpo_cartpole_shift.json --seed 20260715 -- \
  .venv-bpo/bin/python scripts/run_robust_bpo_cartpole_shift.py
```
