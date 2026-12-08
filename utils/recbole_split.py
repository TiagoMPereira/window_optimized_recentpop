"""Per-user leave-one-out split replicating RecBole
(``eval_args``: ``LS: valid_and_test``, ``order: TO``, ``group_by: user``).

RecBole sorts by timestamp with a STABLE sort (``Interaction.sort`` ->
``np.argsort(kind="stable")``), so timestamp ties keep the row order of
the input file (the original MobileRec CSV order). Here the file order is
represented by ``order_col`` (the row index in the CSV).

Difference from ``utils.add_interaction_rank``: that one sorts by day
(``date_col``) and breaks ties with ``tiebreak_col`` (default
``app_package``); this one sorts by the full ``unix_timestamp`` and breaks
ties by file order only.
"""

import polars as pl

from .data_split import add_data_split


def add_recbole_interaction_rank(
    df: pl.DataFrame,
    uid_col: str = "uid",
    time_col: str = "unix_timestamp",
    order_col: str = "row_idx",
) -> pl.DataFrame:
    """Adds ``interaction_rank`` (1-indexed) in RecBole's order:
    chronological by ``time_col`` within each user, ties broken by file
    order (``order_col``)."""
    for col in (uid_col, time_col, order_col):
        if col not in df.columns:
            raise ValueError(f"Coluna '{col}' nao encontrada.")

    df = df.sort([uid_col, time_col, order_col])
    return df.with_columns(pl.col(uid_col).cum_count().over(uid_col).alias("interaction_rank"))


def add_recbole_split(
    df: pl.DataFrame,
    uid_col: str = "uid",
    time_col: str = "unix_timestamp",
    order_col: str = "row_idx",
) -> pl.DataFrame:
    """``interaction_rank`` in RecBole's order + leave-one-out ``split``
    (test = last, validation = second to last, train = the rest), reusing
    ``utils.add_data_split``."""
    df = add_recbole_interaction_rank(df, uid_col=uid_col, time_col=time_col, order_col=order_col)
    return add_data_split(df, uid_col=uid_col, rank_col="interaction_rank")


def filter_by_inter_num(
    df: pl.DataFrame,
    min_user_interactions: int,
    min_item_interactions: int,
    uid_col: str = "uid",
    item_col: str = "app_package",
) -> pl.DataFrame:
    """Iterative user/item filter by number of interactions, like RecBole's
    ``_filter_by_inter_num`` (``user_inter_num_interval``/
    ``item_inter_num_interval``): repeats until no user or item is removed.
    Keeps the row order."""
    while True:
        n_before = df.height
        df = df.filter(
            (pl.len().over(uid_col) >= min_user_interactions)
            & (pl.len().over(item_col) >= min_item_interactions)
        )
        if df.height == n_before:
            return df
