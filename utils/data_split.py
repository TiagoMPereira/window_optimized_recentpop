import polars as pl


def add_data_split(
    df: pl.DataFrame,
    uid_col: str = "uid",
    rank_col: str = "interaction_rank",
) -> pl.DataFrame:
    """Adds ``split`` (train/val/test) in per-user leave-one-out style.

    For each user with N interactions, ordered by ``rank_col``:
      - train -> positions 1..N-2 (all interactions up to t-2)
      - val   -> position N-1 (t-1)
      - test  -> position N (t)

    Each user contributes exactly 1 val and 1 test interaction (the rest go
    to train). Requires ``rank_col`` to already exist in ``df`` (see
    ``add_interaction_rank`` / ``add_recbole_interaction_rank``).
    """
    if rank_col not in df.columns:
        raise ValueError(
            f"Coluna '{rank_col}' nao encontrada. "
            "Execute add_interaction_rank (ou add_recbole_interaction_rank) antes de add_data_split."
        )

    n_interactions = pl.col(uid_col).len().over(uid_col)
    train_end = n_interactions - 2
    val_end = n_interactions - 1

    return df.with_columns(
        pl.when(pl.col(rank_col) <= train_end)
        .then(pl.lit("train"))
        .when(pl.col(rank_col) <= val_end)
        .then(pl.lit("val"))
        .otherwise(pl.lit("test"))
        .alias("split")
    )
