"""Optimizes the window size (``window``) of the sliding-window popularity
recommender (``pop_matrix`` package) on MobileRec with Optuna -- same base
as ``amazon_pop/optimize_pop_matrix.py``.

The interaction matrix is built ONLY from the train split
(``utils.prepare_train_val_context``); the test split is dropped right at
the start and never used; the black list of each validation query = the
apps the user already consumed in train. The search runs on the
VALIDATION split maximizing NDCG@20; every trial also measures
HR@1/5/10/15/20 and NDCG@5/10/15/20 (mean over validation interactions),
stored as the trial's ``user_attrs``.

Search space: integer ``window_days`` in ``[0, --window-max-days]``.
``window_days=0`` is the "whole train history" sentinel: ``w`` is set to
``data.n_days``.

Samplers (``--sampler``):
- ``tpe``: ``UniqueIntTPESampler`` (TPE without repeating
  ``window_days``), with ``INITIAL_WINDOWS`` enqueued before TPE takes
  over.
- ``grid``: ``GridSampler`` over ``range(0, max + 1, --grid-step)``; the
  grid already includes 0, so nothing is enqueued. Stops on its own once
  the grid is exhausted.

``data``/``P``/black lists/``ts`` do not depend on ``window`` -- they are
built once and reused across all trials. The black list is re-checked
(``utils.verify_blacklist_respected``) on the best trial before saving.

After the search, every evaluated window (including 0) is re-evaluated on
the TEST split (``utils.prepare_train_test_context``): matrix built ONLY
from train (like RecBole's Pop, which is not retrained with validation)
and black list with the user's train + validation. This step only
measures -- it does not influence the choice of window.

Target item in the black list (``--exclude-target-from-blacklist``): by
default an app the user already consumed stays in the black list even
when it is the target itself, so re-consumption is never a hit. With the
flag, the target item is removed from the black list in validation and
test (like RecBole and ``optimize_pop_matrix_leakage.py``). The output
directory is the same in both modes; ``best_trial.json`` records which one
was used.

Saves to ``data/output/popularity_matrix_mobilerec/<sampler>/<seed>/`` the
FULL trial history (CSV, rewritten after every trial), the ``study``
(pickle), the test metrics per window (``test_results.csv``, one row per
``window_days``) and a ``best_trial.json`` summary.

Examples:
    python optimize_pop_matrix.py
    python optimize_pop_matrix.py --sampler grid
    python optimize_pop_matrix.py --sampler grid --grid-step 5 --window-max-days 365
    python optimize_pop_matrix.py --sampler tpe --n-trials 50 --seed 7
    python optimize_pop_matrix.py --sampler grid --window-max-days 365 --exclude-target-from-blacklist
"""

import argparse
import json
import os
import pickle
import time

import optuna
import polars as pl

from pop_matrix import recommend_batch
from utils import (
    PopMatrixContext,
    evaluate_recommendation_metrics,
    prepare_train_test_context,
    prepare_train_val_context,
    rankings_to_predictions,
    verify_blacklist_respected,
)

SEED = 42
N_RECS = 20  # metricas ate @20: as posicoes alem de 20 nao influenciam
WINDOW_MAX_DAYS = 180
GRID_STEP = 1
METRIC = "ndcg@20"
HR_KS = (1, 5, 10, 15, 20)
NDCG_KS = (5, 10, 15, 20)
SAMPLERS = ("tpe", "grid")

# Pontos conhecidos do espaco de busca enfileirados antes do TPE assumir
# (so no sampler tpe); 0 e o sentinela "todo o historico de treino".
INITIAL_WINDOWS = [1, 0, 7, 30, 90, 180]

INTERACTIONS_PATH = "data/processed/mobilerec_fe.parquet"
RESULTS_BASE_DIR = "data/output/popularity_matrix_mobilerec"


class UniqueIntTPESampler(optuna.samplers.TPESampler):
    """Avoids repeating ``window_days`` values across trials sampled by TPE."""

    def _unique_window_value(self, study, trial, value, distribution):
        tried = {
            t.params["window_days"]
            for t in study.get_trials(deepcopy=False)
            if t.number != trial.number and "window_days" in t.params
        }
        if value not in tried:
            return value

        low, high = int(distribution.low), int(distribution.high)
        untried = [candidate for candidate in range(low, high + 1) if candidate not in tried]
        return self._rng.rng.choice(untried).item() if untried else value

    def sample_relative(self, study, trial, search_space):
        params = super().sample_relative(study, trial, search_space)
        distribution = search_space.get("window_days")
        if distribution is not None and "window_days" in params:
            params["window_days"] = self._unique_window_value(
                study, trial, params["window_days"], distribution
            )
        return params

    def sample_independent(self, study, trial, param_name, param_distribution):
        value = super().sample_independent(study, trial, param_name, param_distribution)
        if param_name != "window_days":
            return value
        return self._unique_window_value(study, trial, value, param_distribution)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sampler", choices=SAMPLERS, default="tpe")
    parser.add_argument(
        "--n-trials", type=int, default=None,
        help="tpe: default window_max_days + 1 (cobre o espaco). grid: default = tamanho da grade",
    )
    parser.add_argument("--window-max-days", type=int, default=WINDOW_MAX_DAYS)
    parser.add_argument("--grid-step", type=int, default=GRID_STEP, help="Passo da grade (so --sampler grid)")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--interactions-path", default=INTERACTIONS_PATH)
    parser.add_argument(
        "--exclude-target-from-blacklist", action="store_true",
        help="Tira o item-alvo da black list (como o RecBole): reconsumo pode ser acertado. Default: mantem",
    )
    args = parser.parse_args()
    if args.window_max_days < 0:
        parser.error("--window-max-days deve ser >= 0.")
    if args.grid_step < 1:
        parser.error("--grid-step deve ser >= 1.")
    if args.n_trials is not None and args.n_trials < 1:
        parser.error("--n-trials deve ser >= 1.")
    return args


def build_sampler(name: str, seed: int, window_max_days: int, grid_step: int) -> tuple[optuna.samplers.BaseSampler, int, int]:
    """Returns ``(sampler, n_trials_default, step)``; ``step`` is the step
    used in ``suggest_int`` (must match the grid in GridSampler)."""
    if name == "grid":
        grid = list(range(0, window_max_days + 1, grid_step))
        return optuna.samplers.GridSampler({"window_days": grid}, seed=seed), len(grid), grid_step
    return UniqueIntTPESampler(seed=seed), window_max_days + 1, 1


def recommend_and_predict(ctx: PopMatrixContext, window: int, seed: int):
    rankings = recommend_batch(
        ctx.data,
        ctx.prefix,
        n=N_RECS,
        ts=ctx.ts,
        w=window,
        bl_indptr=ctx.bl_indptr,
        bl_indices=ctx.bl_indices,
        seed=seed,
    )
    return rankings_to_predictions(rankings, ctx.data.apps, ctx.eval_df)


def build_objective(ctx: PopMatrixContext, seed: int, window_max_days: int, step: int):
    def objective(trial: optuna.Trial) -> float:
        window_days = trial.suggest_int("window_days", 0, window_max_days, step=step)
        window = ctx.data.n_days if window_days == 0 else window_days

        start = time.perf_counter()
        predictions = recommend_and_predict(ctx, window, seed)
        metrics = evaluate_recommendation_metrics(
            predictions, ctx.eval_df, n_recs=N_RECS, hr_ks=HR_KS, ndcg_ks=NDCG_KS
        )
        elapsed = time.perf_counter() - start

        trial.set_user_attr("window", window)
        for name, value in metrics.items():
            trial.set_user_attr(name, value)
        trial.set_user_attr("elapsed_s", elapsed)
        print(
            f"[trial {trial.number:03d}] window_days={window_days} (window={window}) "
            f"{METRIC}={metrics[METRIC]:.6f} hr@1={metrics['hr@1']:.6f} "
            f"hr@20={metrics['hr@20']:.6f} tempo={elapsed:.1f}s"
        )
        return metrics[METRIC]

    return objective


def build_save_callback(results_path: str):
    """Rewrites the full history after every trial, so results are not
    lost if a long run is interrupted."""
    def save_callback(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        study.trials_dataframe().to_csv(results_path, index=False)

    return save_callback


def evaluate_test_windows(ctx: PopMatrixContext, window_days_list: list[int], seed: int, results_path: str) -> pl.DataFrame:
    """Measures every window in ``window_days_list`` on the test split
    (``ctx`` from ``prepare_train_test_context``) and writes one row per
    window to ``results_path`` (rewritten after every window)."""
    rows = []
    for window_days in window_days_list:
        window = ctx.data.n_days if window_days == 0 else window_days

        start = time.perf_counter()
        predictions = recommend_and_predict(ctx, window, seed)
        metrics = evaluate_recommendation_metrics(
            predictions, ctx.eval_df, n_recs=N_RECS, hr_ks=HR_KS, ndcg_ks=NDCG_KS
        )
        elapsed = time.perf_counter() - start

        rows.append({"window_days": window_days, "window": window, **metrics, "elapsed_s": elapsed})
        pl.DataFrame(rows).write_csv(results_path)
        print(
            f"[teste] window_days={window_days} (window={window}) "
            f"{METRIC}={metrics[METRIC]:.6f} hr@1={metrics['hr@1']:.6f} "
            f"hr@20={metrics['hr@20']:.6f} tempo={elapsed:.1f}s"
        )
    return pl.DataFrame(rows)


def test_summary(test_df: pl.DataFrame, window_days: int) -> dict | None:
    row = test_df.filter(pl.col("window_days") == window_days)
    if row.is_empty():
        return None
    row = row.row(0, named=True)
    return {name: row[name] for name in [*(f"hr@{k}" for k in HR_KS), *(f"ndcg@{k}" for k in NDCG_KS)]}


def trial_summary(trial: optuna.trial.FrozenTrial) -> dict:
    return {
        "number": trial.number,
        "window_days": trial.params["window_days"],
        "window": trial.user_attrs["window"],
        "metrics": {name: trial.user_attrs[name] for name in [*(f"hr@{k}" for k in HR_KS), *(f"ndcg@{k}" for k in NDCG_KS)]},
    }


def main() -> None:
    args = parse_args()

    if not os.path.isfile(args.interactions_path):
        raise FileNotFoundError(f"Dataset processado nao encontrado: {args.interactions_path}")

    print(f"Lendo {args.interactions_path}...")
    ctx = prepare_train_val_context(args.interactions_path, args.exclude_target_from_blacklist)
    print(f"Matriz: T={ctx.data.n_days} dias, A={ctx.data.n_apps} apps | consultas de validacao: {ctx.eval_df.height:,}")

    sampler, default_n_trials, step = build_sampler(args.sampler, args.seed, args.window_max_days, args.grid_step)
    n_trials = default_n_trials if args.n_trials is None else args.n_trials
    if args.sampler == "grid":
        n_trials = min(n_trials, default_n_trials)

    study = optuna.create_study(direction="maximize", sampler=sampler)
    if args.sampler == "tpe":
        for window_days in INITIAL_WINDOWS:
            if window_days <= args.window_max_days:
                study.enqueue_trial({"window_days": window_days})

    results_dir = f"{RESULTS_BASE_DIR}/{args.sampler}/{args.seed}"
    os.makedirs(results_dir, exist_ok=True)
    results_path = f"{results_dir}/optuna_results.csv"

    objective = build_objective(ctx, args.seed, args.window_max_days, step)
    print(
        f"Rodando {n_trials} trials (sampler={args.sampler}, window_days em [0, {args.window_max_days}]"
        f"{f', passo {step}' if step > 1 else ''}, 0 = todo o historico de treino) -- metrica {METRIC}..."
    )
    study.optimize(objective, n_trials=n_trials, callbacks=[build_save_callback(results_path)])

    best = study.best_trial
    best_window = best.user_attrs["window"]
    print(f"Melhor window_days: {best.params['window_days']} (window={best_window})")
    for name, value in trial_summary(best)["metrics"].items():
        print(f"  {name}: {value:.6f}")

    print("Reconferindo a black list no melhor trial (garantia final antes de salvar)...")
    predictions = recommend_and_predict(ctx, best_window, args.seed)
    verify_blacklist_respected(predictions, ctx.eval_df, [f"rec{j:03d}" for j in range(N_RECS)])

    study.trials_dataframe().to_csv(results_path, index=False)
    print(f"Historico de trials salvo em {results_path}")

    study_path = f"{results_dir}/optuna_study.pkl"
    with open(study_path, "wb") as f:
        pickle.dump(study, f)
    print(f"Study salvo em {study_path}")

    window_days_list = sorted({t.params["window_days"] for t in study.trials if t.value is not None})
    print(
        f"Avaliando {len(window_days_list)} janelas no split de teste "
        "(matriz = treino, black list = treino + validacao)..."
    )
    test_ctx = prepare_train_test_context(args.interactions_path, args.exclude_target_from_blacklist)
    print(f"Matriz: T={test_ctx.data.n_days} dias, A={test_ctx.data.n_apps} apps | consultas de teste: {test_ctx.eval_df.height:,}")
    test_results_path = f"{results_dir}/test_results.csv"
    test_df = evaluate_test_windows(test_ctx, window_days_list, args.seed, test_results_path)
    print(f"Metricas de teste por janela salvas em {test_results_path}")

    print("Reconferindo a black list de teste na melhor janela da validacao...")
    test_predictions = recommend_and_predict(
        test_ctx, test_ctx.data.n_days if best.params["window_days"] == 0 else best.params["window_days"], args.seed
    )
    verify_blacklist_respected(test_predictions, test_ctx.eval_df, [f"rec{j:03d}" for j in range(N_RECS)])

    full_history = [t for t in study.trials if t.params.get("window_days") == 0 and t.value is not None]
    best_summary = trial_summary(best)
    best_summary["test_metrics"] = test_summary(test_df, best.params["window_days"])
    full_history_summary = trial_summary(full_history[0]) if full_history else None
    if full_history_summary is not None:
        full_history_summary["test_metrics"] = test_summary(test_df, 0)
    summary = {
        "sampler": args.sampler,
        "seed": args.seed,
        "window_max_days": args.window_max_days,
        "grid_step": step if args.sampler == "grid" else None,
        "n_trials": len(study.trials),
        "metric": METRIC,
        "exclude_target_from_blacklist": args.exclude_target_from_blacklist,
        "n_days": ctx.data.n_days,
        "n_apps": ctx.data.n_apps,
        "n_queries": ctx.eval_df.height,
        "n_test_queries": test_ctx.eval_df.height,
        "best": best_summary,
        "full_history": full_history_summary,
    }
    summary_path = f"{results_dir}/best_trial.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Resumo salvo em {summary_path}")


if __name__ == "__main__":
    main()
