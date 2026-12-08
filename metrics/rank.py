import polars as pl

N_RECS = 250
MISS_RANK = N_RECS + 1  # 251: app_package nao aparece em nenhuma das N_RECS posicoes


def compute_rank_expr(app_col: str = "app_package", n_recs: int = N_RECS) -> pl.Expr:
    """Vectorized expression for the 1-indexed rank of ``app_col`` among the
    columns ``rec000``..``rec{n_recs-1}``, or ``n_recs + 1`` if the app does
    not appear in any position.

    ``n_recs`` must be the actual number of ``rec*`` columns: a larger value
    references missing columns, and a smaller one ignores the extra columns.

    Implemented via ``pl.min_horizontal`` over ``n_recs`` conditional
    expressions (one per recommendation column) -- no Python UDFs, feasible
    on datasets with millions of rows.
    """
    miss_rank = n_recs + 1
    position_exprs = [
        pl.when(pl.col(app_col) == pl.col(f"rec{i:03d}"))
        .then(pl.lit(i + 1, dtype=pl.UInt16))
        .otherwise(pl.lit(miss_rank, dtype=pl.UInt16))
        for i in range(n_recs)
    ]
    return pl.min_horizontal(position_exprs).alias("rank")
