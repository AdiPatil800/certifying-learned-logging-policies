# Build and verification

Create and activate the principal environment:

```bash
conda env create -f environment.yml
conda activate robust-bpo-audit
```

The official BPO runs use an isolated Python 3.10 environment. Recreate the
ignored upstream checkout and runtime when those long experiments must be
rerun:

```bash
git clone https://github.com/sacktock/BPO.git third_party/BPO
git -C third_party/BPO checkout e20ea9bf31aea0b67230fcbee387f1b9d8fa2034
python3.10 -m venv .venv-bpo
.venv-bpo/bin/pip install -r third_party/BPO/requirements.txt
```

From the repository root:

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -v
PYTHONPATH=. python3 scripts/build_robust_bpo_figures.py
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
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../output/pdf main.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../output/pdf checklist.tex
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=../output/pdf supplement.tex
cd ..
pdftoppm -png -r 150 output/pdf/main.pdf tmp/pdfs/main
pdftoppm -png -r 150 output/pdf/checklist.pdf tmp/pdfs/checklist
pdftoppm -png -r 150 output/pdf/supplement.pdf tmp/pdfs/supplement
pdffonts output/pdf/main.pdf
python3 scripts/build_anonymous_code_appendix.py
```

`main.tex` uses the unmodified `aaai2027.sty` and `aaai2027.bst` from the
official AAAI-27 author kit. The final font audit must show embedded fonts and
no Type 3 fonts. The main paper must remain within seven technical pages and
nine total pages; the checklist and technical supplement are separate PDFs.

The long public runs are already stored under `results/`; rerun them only when
changing experiment code. The figure build and test suite are the normal
manuscript rebuild path.

The appendix builder packages the current working tree, not Git history. It
includes the authoritative code, configurations, results, tests, manuscript
sources, and build instructions while excluding `.git/`, virtual environments,
local caches, archived candidates, and generated build debris. Upload
`output/anonymous_code_appendix.zip`; never zip the repository root directly.
