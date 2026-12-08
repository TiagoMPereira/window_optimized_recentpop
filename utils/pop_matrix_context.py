"""Shared matrix/evaluation context setup for the scripts that use the
``pop_matrix`` package (``optimize_pop_matrix.py``; the leakage variant in
``utils.pop_matrix_leakage_context`` reuses ``PopMatrixContext``).

It exists so the "which apps has the user already consumed" logic is NOT
duplicated: the scripts ask exactly the same question (given a ``uid``,
which ``app_package`` values already appeared in the splits used to build
the matrix?) and use the answer as the recommendation black list -- a
single implementation, checked once (``verify_blacklist_respected``),
reduces the risk of the scripts silently diverging.

``prepare_pop_matrix_context`` is generic (which splits form the matrix,
which split is evaluated); the wrappers cover the concrete cases:

- ``prepare_train_val_context`` -- train -> validation: used during the
  Optuna optimization (``optimize_pop_matrix.py``); never touches the test
  split.
- ``prepare_train_test_context`` -- train -> test: the final evaluation
  used by ``optimize_pop_matrix.py``; matrix with train only, black list
  with train + validation (approximates RecBole's protocol).
- ``prepare_trainval_test_context`` -- train+validation -> test: kept from
  ``amazon_pop`` (final evaluation with the matrix retrained on
  validation); not used by the scripts in this project.
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import polars as pl

from metrics.interaction_metrics import hr_at_k, ndcg_at_k
from metrics.rank import compute_rank_expr
from pop_matrix import InteractionData, build_blacklist_csr, build_interaction_data, build_prefix_sums


@dataclass
class PopMatrixContext:
    """Everything prediction/optimization on an evaluation split needs,
    resolved once from the interactions parquet.

    Attributes
    ----------
    data : InteractionData
        Interaction matrix built ONLY from the matrix splits (train, or
        train+validation -- see ``prepare_pop_matrix_context``).
    prefix : np.ndarray
        Prefix sums of ``data.matrix``.
    eval_df : pl.DataFrame
        One row per interaction of the evaluation split: ``uid``,
        ``app_package`` (the item actually consumed -- ground truth),
        ``timestamp`` (original ``formated_date``, string), ``date``
        (``pl.Date``) and ``consumed_apps`` (the black list: list of
        ``app_package`` values the user already consumed in the black list
        splits -- ``null`` if the user had no interaction there).
    ts : np.ndarray
        Day index (``t``) of each ``eval_df`` row, relative to
        ``data.start_date`` -- same row order as ``eval_df``.
    bl_indptr, bl_indices : np.ndarray
        Black list of each evaluation interaction (``consumed_apps``) in the
        CSR format expected by ``recommend_batch``, same order as
        ``eval_df``.
    """

    data: InteractionData
    prefix: np.ndarray
    eval_df: pl.DataFrame
    ts: np.ndarray
    bl_indptr: np.ndarray
    bl_indices: np.ndarray


def prepare_pop_matrix_context(
    interactions_path: str,
    matrix_splits: Sequence[str],
    eval_split: str,
    blacklist_splits: Sequence[str] | None = None,
    exclude_target_from_blacklist: bool = False,
) -> PopMatrixContext:
    """
    Reads the interactions parquet, restricts it to the splits actually used
    (``matrix_splits`` + ``blacklist_splits`` + ``eval_split`` -- any other
    split, e.g. test in a train->validation call, is never touched), builds
    the interaction matrix (``M``/``P``) from ``matrix_splits`` and resolves
    what is needed to predict/evaluate ``eval_split``: for each evaluation
    interaction, the black list is exactly the ``app_package`` values that
    ``uid`` already consumed in ``blacklist_splits`` (minus the target item,
    if ``exclude_target_from_blacklist``).

    Parameters
    ----------
    interactions_path : str
        Path to the interactions parquet (columns ``uid``, ``app_package``,
        ``formated_date`` (string "YYYY-MM-DD") and ``split``), e.g.
        ``data/processed/mobilerec_fe.parquet`` from
        ``preprocessing_mobilerec.py``.
    matrix_splits : sequence of str
        Splits used to build the interaction matrix (e.g. ``["train"]`` or
        ``["train", "val"]``); also the black list splits when
        ``blacklist_splits`` is ``None``.
    eval_split : str
        Split used to generate the recommendation queries, one per
        interaction (e.g. ``"val"`` or ``"test"``).
    blacklist_splits : sequence of str, optional
        Splits used for the black list. Default ``None`` = the same as
        ``matrix_splits``. Allows, at test time, a matrix with train only
        and a black list with train + validation (like RecBole).
    exclude_target_from_blacklist : bool, default False
        ``False``: an already consumed app is never recommended, so a
        re-consumption query (target already consumed) is always a miss.
        ``True``: removes the query's own target item from the black list,
        like RecBole (``history_item = used_item - positive_item``), so
        re-consumption can be a hit. ``eval_df.consumed_apps`` becomes the
        black list actually used, so ``verify_blacklist_respected`` checks
        exactly that.

    Returns
    -------
    PopMatrixContext
    """
    if blacklist_splits is None:
        blacklist_splits = matrix_splits
    used_splits = list(dict.fromkeys([*matrix_splits, *blacklist_splits, eval_split]))
    lf = pl.scan_parquet(interactions_path).filter(pl.col("split").is_in(used_splits))

    print(f"Construindo matriz de interacoes (M, P) com os splits {list(matrix_splits)}...")
    matrix_lf = lf.filter(pl.col("split").is_in(matrix_splits)).select(
        pl.col("app_package").cast(pl.Utf8),
        pl.col("formated_date").str.to_date().alias("date"),
    )
    data = build_interaction_data(matrix_lf)
    prefix = build_prefix_sums(data.matrix)

    print(f"Agregando apps ja consumidos por usuario em {list(blacklist_splits)} (black list)...")
    consumed = (
        lf.filter(pl.col("split").is_in(blacklist_splits))
        .group_by("uid")
        .agg(pl.col("app_package").cast(pl.Utf8).alias("consumed_apps"))
    )

    print(f"Selecionando interacoes do split '{eval_split}'...")
    eval_df = (
        lf.filter(pl.col("split") == eval_split)
        .select(
            pl.col("uid"),
            pl.col("app_package").cast(pl.Utf8),
            pl.col("formated_date").alias("timestamp"),
            pl.col("formated_date").str.to_date().alias("date"),
        )
        .join(consumed, on="uid", how="left")
        .collect()
    )
    print(f"OK: {eval_df.height} interacoes de '{eval_split}'")

    n_target_in_bl = int(eval_df["consumed_apps"].list.contains(eval_df["app_package"]).fill_null(False).sum())
    if exclude_target_from_blacklist:
        eval_df = eval_df.with_columns(
            pl.col("consumed_apps").list.set_difference(pl.concat_list("app_package")).alias("consumed_apps")
        )
        print(f"Item-alvo removido da black list (como o RecBole) em {n_target_in_bl:,} consultas de reconsumo")
    else:
        print(f"Item-alvo mantido na black list: {n_target_in_bl:,} consultas de reconsumo nao podem ser acertadas")

    ts = (eval_df["date"] - data.start_date).dt.total_days().cast(pl.Int64).to_numpy()
    # Usuarios "frios" (0 interacoes na matriz, N=2 no split leave-one-out)
    # podem ter a unica interacao anterior a avaliacao fora do calendario
    # da matriz: `t` relativo a `data.start_date` fica negativo. A janela
    # de popularidade fica vazia de qualquer forma (nao ha interacao antes
    # de start_date), entao o dia 0 e equivalente -- clip em vez de deixar
    # `recommend_batch`/`window_bounds` levantar ValueError (t < 0).
    ts = np.maximum(ts, 0)

    black_lists = eval_df["consumed_apps"].to_list()
    bl_indptr, bl_indices = build_blacklist_csr(data, black_lists)

    return PopMatrixContext(data=data, prefix=prefix, eval_df=eval_df, ts=ts, bl_indptr=bl_indptr, bl_indices=bl_indices)


def prepare_train_val_context(interactions_path: str, exclude_target_from_blacklist: bool = False) -> PopMatrixContext:
    """Matrix built ONLY from the train split; evaluation on the validation
    split. Setup used during the Optuna optimization
    (``optimize_pop_matrix.py``) -- never touches the test split."""
    return prepare_pop_matrix_context(
        interactions_path,
        matrix_splits=["train"],
        eval_split="val",
        exclude_target_from_blacklist=exclude_target_from_blacklist,
    )


def prepare_trainval_test_context(interactions_path: str) -> PopMatrixContext:
    """Matrix built from train+validation; evaluation on the test split.
    Final-evaluation setup from ``amazon_pop``, with the ``window`` already
    chosen by Optuna -- run only after the optimization is done. Not used
    by the scripts in this project (``optimize_pop_matrix.py`` uses
    ``prepare_train_test_context``)."""
    return prepare_pop_matrix_context(interactions_path, matrix_splits=["train", "val"], eval_split="test")


def prepare_train_test_context(interactions_path: str, exclude_target_from_blacklist: bool = False) -> PopMatrixContext:
    """Matrix built ONLY from train (like RecBole's Pop, which is not
    retrained with validation); black list = the user's train + validation
    (same mask as RecBole at test time); evaluation on the test split. The
    window still ends on the query's own day (``[t - w, t - 1]``), without
    RecBole's leakage."""
    return prepare_pop_matrix_context(
        interactions_path,
        matrix_splits=["train"],
        eval_split="test",
        blacklist_splits=["train", "val"],
        exclude_target_from_blacklist=exclude_target_from_blacklist,
    )


def evaluate_recommendation_metrics(
    predictions: pl.DataFrame,
    eval_df: pl.DataFrame,
    n_recs: int,
    hr_ks: Sequence[int] = (1, 5, 10, 15, 20),
    ndcg_ks: Sequence[int] = (5, 10, 15, 20),
) -> dict[str, float]:
    """Computes NDCG@K (``ndcg_ks``) and HR@K (``hr_ks``) in a single
    pass -- mean over the interactions of ``eval_df`` (one query per
    interaction). Default: NDCG@5/10/15/20 and HR@1/5/10/15/20.
    ``n_recs`` must be >= the largest K (see ``evaluate_ndcg20``)."""
    max_k = max([*hr_ks, *ndcg_ks])
    if n_recs < max_k:
        raise ValueError(f"n_recs deve ser >= {max_k} para calcular as metricas ate @{max_k}, recebido {n_recs}.")

    ground_truth = eval_df.lazy().select("uid", "timestamp", "app_package")
    joined = ground_truth.join(predictions.lazy(), on=["uid", "timestamp"], how="inner")
    with_rank = joined.with_columns(compute_rank_expr(n_recs=n_recs))

    metric_exprs = [hr_at_k(k) for k in hr_ks] + [ndcg_at_k(k) for k in ndcg_ks]
    metric_columns = [f"hr_at_{k}" for k in hr_ks] + [f"ndcg_at_{k}" for k in ndcg_ks]
    means = with_rank.with_columns(metric_exprs).select(
        [pl.col(column).mean().alias(column) for column in metric_columns]
    ).collect().row(0, named=True)

    return {
        **{f"ndcg@{k}": means[f"ndcg_at_{k}"] for k in ndcg_ks},
        **{f"hr@{k}": means[f"hr_at_{k}"] for k in hr_ks},
    }


def evaluate_ndcg20(predictions: pl.DataFrame, eval_df: pl.DataFrame, n_recs: int) -> float:
    """
    Mean NDCG@20 of the predictions against the ``app_package`` actually
    consumed (``eval_df``), joining on (``uid``, ``timestamp``).

    Reuses ``metrics/rank.py`` and ``metrics/interaction_metrics.py``
    instead of recomputing the metric here -- in memory only, without going
    through a file. Superseded by ``evaluate_recommendation_metrics``
    (which also returns ``ndcg@20``); not used by the scripts in this
    project.

    ``n_recs`` must be the actual number of ``rec000``..``rec{n_recs-1}``
    columns present in ``predictions`` (never the global default of
    ``metrics.rank``, 250): otherwise the rank of a miss would fall inside
    the top-20 and be counted as a hit.

    Parameters
    ----------
    predictions : pl.DataFrame
        Output of ``rankings_to_predictions`` (``uid``, ``timestamp``,
        ``rec000``..``rec{n_recs-1}``).
    eval_df : pl.DataFrame
        ``eval_df`` from ``PopMatrixContext`` (needs ``uid``,
        ``timestamp``, ``app_package``).
    n_recs : int
        Number of recommendation columns in ``predictions`` (``>= 20``,
        otherwise NDCG@20 is ill-defined).

    Returns
    -------
    float
        Mean NDCG@20 over the ``eval_df`` interactions that have a match in
        ``predictions``.
    """
    if n_recs < 20:
        raise ValueError(f"n_recs deve ser >= 20 para NDCG@20 ser bem definido, recebido {n_recs}.")

    ground_truth = eval_df.lazy().select("uid", "timestamp", "app_package")
    joined = ground_truth.join(predictions.lazy(), on=["uid", "timestamp"], how="inner")
    with_rank = joined.with_columns(compute_rank_expr(n_recs=n_recs))
    with_metric = with_rank.with_columns(ndcg_at_k(20))
    return with_metric.select(pl.col("ndcg_at_20").mean()).collect().item()


def rankings_to_predictions(rankings: np.ndarray, apps: np.ndarray, eval_df: pl.DataFrame) -> pl.DataFrame:
    """
    Converts ``(Q, n_recs)`` app indices (``-1`` = no recommendation) into
    a ``pl.DataFrame`` (``uid``, ``timestamp``, ``rec000``..``rec{n-1}``),
    the format expected by ``evaluate_recommendation_metrics`` and
    ``verify_blacklist_respected`` -- ``eval_df`` must be in the SAME row
    order used to generate ``ts`` (``prepare_pop_matrix_context``).
    """
    rec_cols = [f"rec{j:03d}" for j in range(rankings.shape[1])]

    # Sentinela de string vazia (nunca um app_package real -- sao sempre
    # nao vazios) em vez de `None`/dtype object: `np.append(apps, "")`
    # preserva o array como unicode nativo (`<U*`), nao promove pra
    # `object`. Um ndarray unicode -> pl.DataFrame e sempre `String`, sem
    # ambiguidade nenhuma -- diferente de um ndarray `object` com `None`
    # misturado, cujo dtype inferido (Object, Int64, ...) ja se mostrou
    # dependente da versao de numpy/pyarrow/polars instalada (foi a causa
    # de um ComputeError em producao: "cannot compare string with numeric
    # type" ao comparar `app_package` com uma coluna `recXXX` que virou
    # i64 numa combinacao de versoes diferente desta). Trocar a sentinela
    # por null e feito depois, ja dentro do polars.
    apps_or_sentinel = np.append(apps, "")
    rec_values = apps_or_sentinel[rankings]

    predictions = pl.DataFrame(rec_values, schema=rec_cols)
    predictions = predictions.with_columns(
        [pl.when(pl.col(c) == "").then(None).otherwise(pl.col(c)).alias(c) for c in rec_cols]
    )
    predictions = predictions.insert_column(0, eval_df["timestamp"])
    predictions = predictions.insert_column(0, eval_df["uid"])
    return predictions


def verify_blacklist_respected(predictions: pl.DataFrame, eval_df: pl.DataFrame, rec_cols: Sequence[str]) -> None:
    """
    Checks, in a vectorized way (no Python loop over users), that NO
    recommendation in ``predictions`` is an app in the user's own black
    list (``eval_df.consumed_apps``) -- the core black list guarantee
    (``pop_matrix/instructions.md``, section 6.3: black-listed apps can
    never be recommended).

    Parameters
    ----------
    predictions : pl.DataFrame
        Output of ``rankings_to_predictions`` (``uid`` + the ``rec_cols``
        columns).
    eval_df : pl.DataFrame
        Evaluation context (``PopMatrixContext.eval_df``), with ``uid``
        and ``consumed_apps``.
    rec_cols : sequence of str
        Names of the recommendation columns to check.

    Raises
    ------
    AssertionError
        If any prediction recommends an app from the user's black list.
    """
    joined = predictions.join(eval_df.select("uid", "consumed_apps"), on="uid", how="left")

    violation_cols = [f"_violates_{c}" for c in rec_cols]
    violations = (
        joined.with_columns(
            [
                pl.col("consumed_apps").list.contains(pl.col(c)).fill_null(False).alias(v)
                for c, v in zip(rec_cols, violation_cols)
            ]
        )
        .select(pl.sum_horizontal(violation_cols).alias("n_violations"))
        .filter(pl.col("n_violations") > 0)
    )

    n_rows_com_violacao = violations.height
    if n_rows_com_violacao:
        n_total = int(violations["n_violations"].sum())
        raise AssertionError(
            f"Black list violada: {n_total} recomendacoes (em {n_rows_com_violacao} "
            "predicoes) sao apps que o proprio usuario ja consumiu na matriz."
        )
    print("OK: nenhuma recomendacao viola a black list (apps ja consumidos na matriz).")
