# PURLOCK: Enforcing Purpose Limitation for Neural Network Training

Code for the paper *Enforcing Purpose Limitation for Neural Network Training* (Shuofeng Liu, Mengyao Ma, Zihan Wang, Minhui Xue, Guangdong Bai; IEEE Transactions on Information Forensics and Security, under review).

PURLOCK lets a data owner release *locked* features that can only be used to train the declared model: the owner runs a frozen feature extraction module `N_f` once, obfuscates the two released feature levels with secret Haar-random orthogonal keys and a secret dimension reweighting, and purifies the first low-rank layers of the task module `N_t` so that the declared model trains on the obfuscated features exactly as it would on the plaintext ones, while key-oblivious models get nothing beyond feature norms.

## Layout

| File | Purpose |
|---|---|
| `features.py` | Data owner, step 1: run `N_f` once and cache `(f_e, f_i)` (ResNet-18 / TinyCNN for images; BERT, DistilBERT, T5-base for text) |
| `lib.py` | PURLOCK construction: key generation (seeded PRG, QR of a Gaussian with sign fix), obfuscation, exact purification, task module, ablation variants, timing helpers |
| `run_utility.py` | Authorized utility and efficiency vs. non-protection on the same pipeline (Tables I, II, V; `--check-equivalence` verifies the functional equivalence of Theorem 5 in float64) |
| `run_security.py` | Key-oblivious and adaptive adversaries (Table III, Supplementary E) and the label-budget curves (Fig. 3, `--budgets`) |
| `run_ablation.py` | Component ablation (Table VI(a)) |
| `run_attacks.py` | Alignment, inversion, self-supervised attacks and CKA task relatedness (Sec. VI-C, Supplementary E) |
| `run_projection_attack.py` | Learned decoder on the first-layer projections exposed by the transcript (Sec. VI-C, Table VI, Supplementary E, Fig. S1) |
| `run_dp.py` | DP-Adam baseline at several privacy budgets and membership inference (Supplementary F) |
| `run_wsil.py` | Unauthorized weakly-supervised localization with Grad-CAM (Table IV) |
| `run_marianmt.py` | Unauthorized use of a public translation model on obfuscated embeddings (Sec. VI-C) |
| `run_timeseries.py`, `make_ts_figs.py` | Stock-price regression with RNN/LSTM extractors (Sec. VI-E, Figs. 4-5) |
| `run_fhe.py` | FHE baseline with Concrete ML |
| `make_tables.py`, `summarize_projection.py`, `plot_label_budget.py` | Summaries, LaTeX rows and figures from `results/*.json` |
| `run_all.sh`, `rerun.sh`, `rerun2.sh`, `rerun3.sh` | The experiment blocks in the order they were run |
| `new_server.sh`, `katana.pbs` | One-shot environment setup and a PBS job for the projection-decoder attack |
| `results/` | The runs reported in the paper (JSON per seed, `summary.md` with mean +- std and Welch t-tests, example reconstructions) |

## Setup

```bash
pip install -r requirements-full.txt      # or requirements.txt for the projection-decoder attack only
```

Data: CIFAR-10/100 and the ImageNet ResNet-18 weights are downloaded by torchvision; SVHN needs `train_32x32.mat` and `test_32x32.mat` in `$DATA`; CelebA must be placed in `$DATA/celeba` by hand (or set `SKIP_CELEBA=1`); SST (`rotten_tomatoes`) and IMDb come from Hugging Face `datasets`; the AAPL prices come from `yfinance`.

## Running

```bash
DATA=/path/to/data bash run_all.sh p0     # feature caches, Tables I-III, efficiency, label budget
bash run_all.sh p1                         # ablation and scalability
bash run_all.sh p2                         # attacks, DP, WSIL, MarianMT, time series
bash rerun.sh; bash rerun2.sh              # additional runs (T5-base, dropout, SVHN/SST DP, CelebA, FHE)
bash rerun3.sh                             # projection-decoder attack (about one GPU hour)
python make_tables.py --results results --out results/summary.md
```

`new_server.sh` builds a virtual environment, downloads CIFAR-10/100 and the ResNet-18 weights, builds the feature cache and runs `rerun3.sh` on a fresh machine; `katana.pbs` wraps it for a PBS cluster. Every script can be run on its own (usage in its docstring); results are appended per seed, so an interrupted run resumes with the same command.

## Settings used in the paper

- `N_f` is frozen: ImageNet-pre-trained ResNet-18 on 32x32 inputs with `f_e` = output of the first residual stage and `f_i` = output of the second; for text, a pre-trained Transformer encoder with `f_e` and `f_i` the mean-pooled hidden states of its first and last layers.
- Rank `r` = 32 for images and regression, 64 for text; Adam, learning rate 1e-3, batch 256, 15 epochs.
- A fresh key per data set, shared by its training and test splits; five seeds for utility, three for the security and attack experiments; all metrics on held-out test splits.
