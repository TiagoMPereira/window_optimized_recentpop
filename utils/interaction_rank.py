import polars as pl


def add_interaction_rank(
    df: pl.DataFrame,
    uid_col: str = "uid",
    date_col: str = "formated_date",
    tiebreak_col: str = "app_package",
) -> pl.DataFrame:
    """Adds ``interaction_rank`` (1-indexed position of the interaction in
    the user's history).

    Chronological order by (``date_col``, ``tiebreak_col``) within each
    user -- the ``tiebreak_col`` tiebreaker makes the order (and therefore
    the split) deterministic when the user has more than one interaction on
    the same day. The default ``tiebreak_col="app_package"`` reproduces
    ``add_running_mean`` (amazon_pop), but without depending on rating;
    ``preprocessing_mobilerec.py`` passes ``row_idx`` (CSV row position)
    instead, so same-day ties keep the file order like RecBole's stable
    sort.
    """
    df = df.sort([uid_col, date_col, tiebreak_col])

    return df.with_columns(
        pl.col(uid_col).cum_count().over(uid_col).alias("interaction_rank")
    )
