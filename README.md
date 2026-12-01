# DL_Oriana_Maria

Deep Learning project of the courses PRDL and MLLB (MUTSC, UPM, 2026-2027).
Authors: Oriana Ferraz De Jesus and María Martínez García-Taheño.

Multi-label classification of the five diagnostic superclasses of PTB-XL
(12-lead ECG, 100 Hz) with dense, convolutional, recurrent and Transformer
models, compared under the same data split and evaluation protocol, plus
an autoregressive ECG generator reused for transfer learning, and CLIP
zero-shot.

This repository holds the code, run logs and report sources of the four DL
reports (PRDL-DL and MLLB-DL of each author: `report/oriana_prdl.tex`,
`report/oriana_mllb.tex`, `report/maria_prdl.tex`, `report/maria_mllb.tex`).

## Scope of this repository

It is the reduced version of our full working project, made for the reduced
scope of the reports: the variants and experiments that the reports do not
use as final results are not included here. Nothing was retrained.

Kept: data, EDA, training and evaluation; Dense, CNN, LSTM/GRU, RNN +
attention, self-attention and Transformer, with the validation variants
that support the choice of each final model; the ECG-GPT and LSTM
generators, the causal-mask control and sampling; the CNN on lead II as
the transfer reference; scratch, linear probe and fine-tuning with all the
training labels; CLIP zero-shot.

Not included: transfer with 10 % of the labels, the
learning-rate ablation of the transfer block, the probe study over every
generator, and the Dense, RNN and Transformer models on lead II only.
The code of those experiments was removed from `src/transfer_experiments.py`,
`src/leads_experiments.py` and `src/comparison.py`.

Results:
- The individual run logs kept here are byte-identical to those of the full
  working project; `docs/scope_manifest.json` lists their SHA-256 and the logs
  that were left out.
- `transfer_summary.json` and `comparison_summary.json` were filtered to the
  kept experiments: the values are unchanged and the field `scope_filter`
  records the hash of the original summary.
- Each log records the git commit of the code that produced it, which
  belongs to the full working project and not to this repository.
- `python checks/check_scope.py` checks all of the above without PyTorch.

The notes in `docs/` (decisions, plan, block notes) keep the history of the
full project, including the experiments left out here.

## Structure

```
src/        Python modules (data, models, training, evaluation)
notebooks/  exploratory analysis and CLIP zero-shot
tests/      automated tests (pytest)
checks/     scope checks of this reduced copy (no PyTorch needed)
results/    logs/ (one JSON file per run) and predictions/
report/     sources of the four reports, figures, numbers.tex and its script
docs/       decisions, task plan, AI usage log, block notes, literature
data/       raw data and caches (not committed)
```

## Data

PTB-XL 1.0.3 (CC BY 4.0): https://physionet.org/content/ptb-xl/1.0.3/

The data are not part of this repository. Download the dataset and place
it so that this path exists:

```
data/raw/ptbxl/records100/
data/raw/ptbxl/ptbxl_database.csv
data/raw/ptbxl/scp_statements.csv
```

Only the 100 Hz records are used; `records500/` is not needed.

Check the files and build the cache (about 6 minutes, 1 GB):

```
python -m src.prepare_data
```

`src/dataset.py` builds the train (folds 1-8), validation (fold 9) and test
(fold 10) DataLoaders from the cache.

## Training, evaluation and report numbers

```
python -m src.train --model trivial --fast     # smoke test (not reported)
python -m src.train --model trivial            # full run, validation only
python -m src.train --model trivial --final    # also evaluates the test fold
python -m src.compare RUN_A RUN_B              # paired bootstrap difference
python report/make_numbers.py                  # report/numbers.tex
```

Each run writes `results/logs/<run_id>.json` (configuration, curves,
metrics with bootstrap intervals, software versions) and
`results/predictions/<run_id>.npz`; the best weights go to
`results/checkpoints/` (not committed). `report/make_numbers.py` turns the
logs listed in `report/runs.json` into LaTeX macros. Decisions: D4 and D14
in `docs/DECISIONS.md`.

## Model blocks

Dense network (decision D15): baseline, 11 ablation configurations with 3
seeds on validation, the final model on the test fold, and the summary log,
tables (`report/tables/`) and figures of the block.

```
python -m src.dense_experiments all --fast     # smoke test (not reported)
python -m src.dense_experiments run            # ablations, validation only
python -m src.dense_experiments final          # selected model, test fold
python -m src.dense_experiments report         # summary, tables, figures
```

1D CNN (decision D16): residual baseline, 10 ablation configurations
(kernel size, number of blocks, batch norm, skip connections, global pooling
vs flatten, dropout) with 3 seeds on validation, the final model on the test
fold compared with the final Dense and trivial models, and interpretation
figures (first-layer filters, feature maps, class activation maps).

```
python -m src.cnn_experiments all --fast       # smoke test (not reported)
python -m src.cnn_experiments run              # ablations, validation only
python -m src.cnn_experiments final            # selected model, test fold
python -m src.cnn_experiments report           # summary, tables, figures
```

Recurrent networks (decision D17): LSTM and GRU reading the record as 100
frames of 100 ms, an RNN + attention model, 12 ablation configurations
(cell, depth, direction, last state / mean / attention, attention score,
convolutional front end, 1000 raw steps) with 3 seeds on validation, two
final models on the test fold compared with the final CNN, Dense and
trivial models, and interpretation figures (input sensitivity over time,
attention weights).

```
python -m src.rnn_experiments estimate         # expected run time on this GPU
python -m src.rnn_experiments all --fast       # smoke test (not reported)
python -m src.rnn_experiments run              # ablations, validation only
python -m src.rnn_experiments final            # selected models, test fold
python -m src.rnn_experiments report           # summary, tables, figures
```

Self-attention and Transformer (decision D18): a Pre-LN Transformer encoder
over 100 patches of 100 ms, with multi-head self-attention written by hand
(`src/models/attention.py`, also usable with a causal mask), a step-by-step
study of self-attention (one head alone, several heads, Add & Norm, FFN, a
second block), 15 configurations (depth, heads, positional encoding, patch
length, CLS token, LayerNorm placement) with 3 seeds on validation, the
final model on the test fold compared with the final CNN, RNN, RNN +
attention, Dense and trivial models, and interpretation (patch order, input
sensitivity over time, attention statistics and maps).

```
python -m src.transformer_experiments estimate   # run time and GPU memory
python -m src.transformer_experiments all --fast # smoke test (not reported)
python -m src.transformer_experiments run        # ablations, validation only
python -m src.transformer_experiments final      # selected model, test fold
python -m src.transformer_experiments report     # summary, tables, figures
```

Generative models (decision D19): lead II quantised on the microvolt grid
into 256 tokens, an ECG-GPT (decoder-only Transformer with the causal mask
of `src/models/attention.py`) and an LSTM generator of the same size,
trained to predict the next sample; 8 configurations (architecture, context
length, vocabulary, positional encoding, causal mask) with 3 seeds on
validation, compared in bits per sample with counting baselines; generation
from a 2 s prompt with greedy, temperature and top-k sampling, compared
with the real signal (amplitude, heart rate). The test fold is not used.
The selected model is the self-supervised pre-trained model of the
transfer-learning block (D7).

```
python -m src.generative_experiments estimate   # run time and GPU memory
python -m src.generative_experiments all --fast # smoke test (not reported)
python -m src.generative_experiments run        # 8 configurations x 3 seeds
python -m src.generative_experiments report     # generation, summary,
                                                # tables, figures
```

Learning strategies and final comparison (decision D20). The ECG-GPT is
reused for the five superclasses from lead II in three ways (from scratch,
frozen with a linear probe, fine-tuned) with all the training labels; the
final CNN is trained again on lead II only as the reference; CLIP is tried
zero-shot on CIFAR-100 and on ECG images; and every final model is compared
on the test fold.

```
python -m src.transfer_experiments estimate     # run time and GPU memory
python -m src.transfer_experiments all --fast   # smoke test (not reported)
python -m src.transfer_experiments run          # the three strategies
python -m src.transfer_experiments report       # summary, tables, figures
python -m src.leads_experiments all --fast      # smoke test (not reported)
python -m src.leads_experiments all             # CNN on lead II
python -m src.zero_shot run                     # CLIP zero-shot (T24)
python -m src.comparison report                 # final comparison table
```

`src.zero_shot` and `notebooks/08_zero_shot_clip.ipynb` need two extra
packages, installed after PyTorch (torchvision from the same CUDA index):

```
pip install torchvision --index-url https://download.pytorch.org/whl/cu126
pip install open_clip_torch
```

## Setup (Windows, NVIDIA GPU)

```
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -m src.check_env
python -m pytest -q tests
```

The `cu126` build needs an NVIDIA driver that supports CUDA 12.6 or later
(`nvidia-smi` shows the supported version). Without a GPU, replace the
`torch` line by `pip install torch`.

`requirements-lock.txt` lists the exact versions of the environment that
produced the results (`pip freeze`); the logs also record the versions of
Python, PyTorch, CUDA, NumPy and scikit-learn of each run.

## Reports

Run from the root of the repository after any change to the logs, the plan or the code
excerpts, then compile from `report/` (pdfLaTeX + BibTeX; on Overleaf,
upload `report/` and choose one of the four main files):

```
python report/make_numbers.py              # numbers.tex from results/logs (runs.json)
python report/common/make_floats.py        # one float file per figure and table
python report/common/make_contributions.py # contribution tables from docs/PLAN_DL.md
python report/common/make_code_excerpts.py # code listings copied from src/
cd report
pdflatex oriana_prdl && bibtex oriana_prdl && pdflatex oriana_prdl && pdflatex oriana_prdl
```

The same for `oriana_mllb`, `maria_prdl` and `maria_mllb`. Check the end
of both the `.log` and the `.blg` file.

## Reproduction

Three levels:

1. Clean clone, no data and no GPU: `python -m pytest -q tests` (synthetic
   data; the tests on the real cache are skipped) and
   `python report/make_numbers.py`, which rebuilds `report/numbers.tex`, the
   only input of the reports that comes from the results;
   `python checks/check_scope.py` checks the scope of this copy.
2. With the PTB-XL files and the checkpoints (`results/checkpoints/`, not
   committed, kept in the authors' backup): the `report` step of each block
   rebuilds its summary, tables and figures; the interpretation figures and
   the transfer experiments load checkpoints.
3. Retraining: the commands of each block above, in order (Dense, CNN, RNN,
   Transformer, generative, transfer, leads, zero-shot, comparison). GPU
   runs can differ slightly from the logged ones because PyTorch's fully
   deterministic mode is not enabled (DECISIONS D14).

## Licence

Code: MIT (see `LICENSE`). Data: PTB-XL 1.0.3, CC BY 4.0, not redistributed
here. Cite Wagner et al. 2020 (Scientific Data, doi 10.1038/s41597-020-0495-6),
the dataset (doi 10.13026/kfzx-aw45) and PhysioNet (Pollard et al. 2026).
