"""Same optimization as ``optimize_pop_matrix.py`` (Optuna over
``window_days``, NDCG@20 on validation, re-evaluation of every window on
test), but REPLICATING the split and the data leakage of RecBole's Pop:

- data: ``data/processed/mobilerec_recbole_split.parquet``
  (``preprocessing_mobilerec_recbole_split.py``) -- per-user
  leave-one-out with RecBole's ordering (``unix_timestamp``, ties broken
  by CSV order);
- matrix: built from the ENTIRE train split in both stages (validation
  and test), like RecBole's Pop, which is trained on train only;
- leakage: every query uses ``t = T`` (end of the train calendar), so the
  window ``w`` is the last ``w`` days of the whole train set, including
  interactions that come after the user's own validation/test.
  ``window_days = 0`` (``w = T``) is the whole train set = RecBole's Pop
  count (``recbole_batch1``);
- black list: validation -> the user's train apps; test -> the user's
  train + validation apps; in both the target item is removed from the
  black list (same mask as RecBole: ``used_item - positive_item``).

Samplers, grid, metrics, seeds and output format are identical to
``optimize_pop_matrix.py`` (its functions are reused unchanged). Saves to
``data/output/popularity_matrix_mobilerec_leakage/<sampler>/<seed>/``.

Examples:
    python optimize_pop_matrix_leakage.py --sampler grid --window-max-days 365 --seed 42
"""

import argparse
import json
import os
import pickle

import optuna

from optimize_pop_matrix import (
    METRIC,
    N_RECS,
    INITIAL_WINDOWS,
    SAMPLERS,
    SEED,
    WINDOW_MAX_DAYS,
    GRID_STEP,
    build_objective,
    build_sampler,
    build_save_callback,
    evaluate_test_windows,
    recommend_and_predict,
    test_summary,
    trial_summary,
)
from utils import verify_blacklist_respected
from utils.pop_matrix_leakage_context import (
    prepare_leakage_train_test_context,
    prepare_leakage_train_val_context,
)

INTERACTIONS_PATH = "data/processed/mobilerec_recbole_split.parquet"
RESULTS_BASE_DIR = "data/output/popularity_matrix_mobilerec_leakage"


def parse_args_leakage() -> argparse.Namespace:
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
    parser.add_argument("--results-base-dir", default=RESULTS_BASE_DIR)
    args = parser.parse_args()
    if args.window_max_days < 0:
        parser.error("--window-max-days deve ser >= 0.")
    if args.grid_step < 1:
        parser.error("--grid-step deve ser >= 1.")
    if args.n_trials is not None and args.n_trials < 1:
        parser.error("--n-trials deve ser >= 1.")
    return args


def main_leakage() -> None:
    args = parse_args_leakage()

    if not os.path.isfile(args.interactions_path):
        raise FileNotFoundError(
            f"Dataset processado nao encontrado: {args.interactions_path} "
            "(rode preprocessing_mobilerec_recbole_split.py antes)"
        )

    print(f"Lendo {args.interactions_path}...")
    ctx = prepare_leakage_train_val_context(args.interactions_path)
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

    results_dir = f"{args.results_base_dir}/{args.sampler}/{args.seed}"
    os.makedirs(results_dir, exist_ok=True)
    results_path = f"{results_dir}/optuna_results.csv"

    objective = build_objective(ctx, args.seed, args.window_max_days, step)
    print(
        f"Rodando {n_trials} trials (sampler={args.sampler}, window_days em [0, {args.window_max_days}]"
        f"{f', passo {step}' if step > 1 else ''}, 0 = todo o treino; janela ancorada no fim do treino) "
        f"-- metrica {METRIC}..."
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
    test_ctx = prepare_leakage_train_test_context(args.interactions_path)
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
        "split": "recbole (leave-one-out, ordem unix_timestamp + linha do CSV)",
        "leakage": "t = fim do treino para todas as consultas; matriz = treino nas duas etapas",
        "interactions_path": args.interactions_path,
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
    main_leakage()
