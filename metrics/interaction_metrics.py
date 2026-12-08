import polars as pl

from .rank import MISS_RANK

HR_K_VALUES = (1, 5, 10, 15, 20)
NDCG_K_VALUES = (5, 10, 15, 20)

METRIC_COLUMNS = (
    [f"hr_at_{k}" for k in HR_K_VALUES]
    + [f"ndcg_at_{k}" for k in NDCG_K_VALUES]
    + ["mrr"]
)


def hr_at_k(k: int, rank_col: str = "rank") -> pl.Expr:
    """HR@K: 1 if the rank is within the top-K positions, 0 otherwise."""
    return (pl.col(rank_col) <= k).cast(pl.Int8).alias(f"hr_at_{k}")


def ndcg_at_k(k: int, rank_col: str = "rank") -> pl.Expr:
    """NDCG@K: 1/log2(rank+1) if the rank is within the top-K positions, 0
    otherwise. With a single ground truth per (uid, timestamp), IDCG = 1
    and therefore DCG = NDCG.
    """
    gain = pl.lit(1.0) / (pl.col(rank_col) + 1).log(base=2)
    return (
        pl.when(pl.col(rank_col) <= k).then(gain).otherwise(0.0).alias(f"ndcg_at_{k}")
    )


def mrr_expr(rank_col: str = "rank", miss_rank: int = MISS_RANK) -> pl.Expr:
    """MRR: 1/rank on a hit (rank < miss_rank), 0 on a miss
    (rank == miss_rank). Misses get 0, not 1/miss_rank -- a miss is fully
    penalized.

    ``miss_rank`` must be the ``n_recs + 1`` used in ``compute_rank_expr``:
    the default ``MISS_RANK`` (251) only matches ``n_recs = N_RECS`` (250);
    with fewer columns, a miss would be scored as ``1/(n_recs + 1)``.
    """
    return (
        pl.when(pl.col(rank_col) < miss_rank)
        .then(pl.lit(1.0) / pl.col(rank_col))
        .otherwise(0.0)
        .alias("mrr")
    )


def all_metric_exprs(rank_col: str = "rank") -> list[pl.Expr]:
    """All per-interaction metric expressions, in the expected output
    order: HR@K, NDCG@K, MRR (MRR with the default ``MISS_RANK``, i.e.
    assuming ``n_recs = N_RECS``)."""
    return (
        [hr_at_k(k, rank_col) for k in HR_K_VALUES]
        + [ndcg_at_k(k, rank_col) for k in NDCG_K_VALUES]
        + [mrr_expr(rank_col)]
    )
