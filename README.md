# MobileRec sliding-window popularity

![Python](https://img.shields.io/badge/python-3.12-blue?logo=python&logoColor=white)

Sliding-window popularity recommender (`pop_matrix`) on the
[MobileRec](https://huggingface.co/datasets/recmeapp/mobilerec) dataset, with
the window size tuned by Optuna.

## Installation

Requires Python 3.12.

```bash
python -m venv venv

# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

## Running `optimize_pop_matrix.py`

Run every command from the repository root: the scripts use paths relative
to it (`data/...`).

### 1. Download the dataset

```bash
python download_mobilerec.py
```

Downloads the raw files from HuggingFace into `data/input/`:
`mobilerec_final.csv` (interactions, ~4.4 GB) and `app_meta.csv`. A file that
already exists with the same size as the remote one is not downloaded again
(`--no-skip-existing` forces the download). Use `--files interactions` to
download only the interactions.

### 2. Preprocess

```bash
python preprocessing_mobilerec.py
```

Reads `data/input/mobilerec_final.csv`, keeps users with at least 5
interactions, sorts each user's history chronologically and creates the
per-user leave-one-out split (test = last interaction, validation = second to
last, train = the rest). Saves `data/processed/mobilerec_fe.parquet`.

Options: `--min-date YYYY-MM-DD` (drops interactions before that date),
`--min-user-interactions N`.

### 3. Optimize the window

```bash
python optimize_pop_matrix.py
```

Searches for the window size (`window_days`) that maximizes NDCG@20 on the
validation split, with the interaction matrix built from train only. Every
evaluated window is then re-evaluated on the test split (HR@1/5/10/15/20 and
NDCG@5/10/15/20); this step only measures and does not affect the choice of
window. `window_days = 0` means "the whole train history".

Main options:

| Option | Default | Description |
| --- | --- | --- |
| `--sampler {tpe,grid}` | `tpe` | TPE without repeated windows, or an exhaustive grid |
| `--window-max-days N` | `180` | Search space: `window_days` in `[0, N]` |
| `--grid-step N` | `1` | Grid step (`grid` only) |
| `--n-trials N` | size of the space | Number of trials |
| `--seed N` | `42` | Seed of the sampler and of the random tie-break |
| `--exclude-target-from-blacklist` | off | Removes the target item from the black list (like RecBole), so re-consumption can be a hit |

Example with the full 0-365 day grid:

```bash
python optimize_pop_matrix.py --sampler grid --window-max-days 365
```

Results go to `data/output/popularity_matrix_mobilerec/<sampler>/<seed>/`:

- `optuna_results.csv`: every trial with its validation metrics (rewritten
  after each trial);
- `optuna_study.pkl`: the Optuna study;
- `test_results.csv`: test metrics, one row per window;
- `best_trial.json`: summary of the best trial.

To run the 0-365 day grid for several seeds, use
`python optimize_pop_matrix_seeds.py` (extra arguments are forwarded to
`optimize_pop_matrix.py`).

## Benchmark

| Configuration                          |   HR@1   |   HR@5   |   HR@10  |   HR@15  |   HR@20  |  NDCG@5  |  NDCG@10 |  NDCG@15 |  NDCG@20 |
|----------------------------------------|:--------:|:--------:|:--------:|:--------:|:--------:|:--------:|:--------:|:--------:|:--------:|
| RecBole-Pop (exact count)              | 0.002680 | 0.009841 | 0.015093 | 0.020874 | 0.025557 | 0.006150 | 0.007824 | 0.009312 | 0.010420 |
| RecentPop0 (leaky protocol)         | 0.002680 | 0.009841 | 0.015093 | 0.020874 | 0.025557 | 0.006150 | 0.007824 | 0.009312 | 0.010420 |
| RecentPop0                          | 0.001248 | 0.008293 | 0.012971 | 0.016636 | 0.022011 | 0.004827 | 0.006320 | 0.007283 | 0.008563 |
| RecentPop30 (window of Ji et al.) | 0.002858 | 0.010367 | 0.017084 | 0.022878 | 0.029001 | 0.006605 | 0.008754 | 0.010271 | 0.011718 |
| RecentPop*                          | 0.004386 | 0.030266 | 0.047522 | 0.064513 | 0.078824 | 0.017242 | 0.022742 | 0.027226 | 0.030612 |

### RecentPop - NDCG@20 vs Recent Window
<img width="248" height="187" alt="ndcg-window" src="https://github.com/user-attachments/assets/969be071-49a2-4e1c-b798-08063933dfaf" />
