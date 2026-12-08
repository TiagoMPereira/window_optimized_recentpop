"""Matrix/evaluation context that REPLICATES the data leakage of RecBole's
Pop.

In RecBole (per-user leave-one-out split), popularity is counted over the
ENTIRE train split, including interactions of other users that, on the
calendar, come after the evaluated user's validation/test. To reproduce
this with ``pop_matrix``:

- the matrix is built from ``matrix_splits`` (train) -- same as
  ``utils.prepare_pop_matrix_context``;
- ALL queries use ``t = T`` (``data.n_days``, the day after the last train
  day) instead of the day of the evaluation interaction itself. The window
  of size ``w`` becomes ``[T - w, T - 1]``: the last ``w`` days of the whole
  train set, regardless of the user's validation/test date. With ``w = T``
  (``window_days = 0``) it is the whole train set, exactly RecBole's Pop
  count;
- the black list comes from ``blacklist_splits``, which may differ from
  the matrix splits: at test time RecBole counts popularity with train
  only, but removes the user's train AND validation items;
- by default the query's target item is NOT in the black list (RecBole:
  ``history_item = used_item - positive_item``), even on re-consumption.

Copies the logic of ``utils.prepare_pop_matrix_context`` (which is left
unchanged) and only changes the queries' ``t`` and the source of the black
list.
"""

from typing import Sequence

import numpy as np
import polars as pl

from pop_matrix import build_blacklist_csr, build_interaction_data, build_prefix_sums

from .pop_matrix_context import PopMatrixContext


def prepare_leakage_context(
    interactions_path: str,
    matrix_splits: Sequence[str],
    blacklist_splits: Sequence[str],
    eval_split: str,
    exclude_target_from_blacklist: bool = True,
) -> PopMatrixContext:
    """
    Reads the interactions parquet (``uid``, ``app_package``,
    ``formated_date``, ``split``), builds the matrix (``M``/``P``) from
    ``matrix_splits`` and resolves the ``eval_split`` queries with
    ``t = data.n_days`` for all of them (window anchored at the end of
    train -- RecBole's data leakage) and black list = the user's own apps
    in ``blacklist_splits``.

    ``exclude_target_from_blacklist`` (default ``True``, like RecBole):
    removes the query's own target item from the black list, so an app
    consumed before can be hit again.

    ``eval_df.consumed_apps`` is the black list actually used, so
    ``verify_blacklist_respected`` checks exactly that.
    """
    used_splits = sorted({*matrix_splits, *blacklist_splits, eval_split})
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

    if exclude_target_from_blacklist:
        # RecBole (FullSortEvalDataLoader._set_user_property):
        # history_item = used_item - positive_item -> o item-alvo nunca e
        # mascarado, mesmo se o usuario ja o consumiu antes (reconsumo).
        n_target_in_bl = int(eval_df["consumed_apps"].list.contains(eval_df["app_package"]).fill_null(False).sum())
        eval_df = eval_df.with_columns(
            pl.col("consumed_apps").list.set_difference(pl.concat_list("app_package")).alias("consumed_apps")
        )
        print(f"Item-alvo removido da black list (como o RecBole) em {n_target_in_bl:,} consultas de reconsumo")

    # Leakage do RecBole: toda consulta enxerga o treino inteiro, inclusive
    # o que veio depois da sua propria data -> t fixo no fim do calendario
    # da matriz (a linha T de P e o total acumulado ate o ultimo dia).
    ts = np.full(eval_df.height, data.n_days, dtype=np.int64)
    n_future = int(((eval_df["date"] - data.start_date).dt.total_days() < data.n_days - 1).sum())
    print(
        f"t fixo = T = {data.n_days} (janela termina em {data.start_date} + {data.n_days - 1} dias); "
        f"{n_future:,} consultas de '{eval_split}' sao anteriores ao ultimo dia do treino (enxergam o futuro)"
    )

    black_lists = eval_df["consumed_apps"].to_list()
    bl_indptr, bl_indices = build_blacklist_csr(data, black_lists)

    return PopMatrixContext(data=data, prefix=prefix, eval_df=eval_df, ts=ts, bl_indptr=bl_indptr, bl_indices=bl_indices)


def prepare_leakage_train_val_context(interactions_path: str) -> PopMatrixContext:
    """Matrix = train; black list = the user's train; evaluation on
    validation, with t = end of train (like RecBole's validation)."""
    return prepare_leakage_context(
        interactions_path, matrix_splits=["train"], blacklist_splits=["train"], eval_split="val"
    )


def prepare_leakage_train_test_context(interactions_path: str) -> PopMatrixContext:
    """Matrix = train (RecBole's Pop is trained on train only); black list =
    the user's train + validation; evaluation on test, with t = end of
    train (like RecBole's test)."""
    return prepare_leakage_context(
        interactions_path, matrix_splits=["train"], blacklist_splits=["train", "val"], eval_split="test"
    )
