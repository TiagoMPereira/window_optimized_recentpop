"""Batch recommendation with a per-``t`` cache and a Numba kernel.

Implements section 6.4 of ``pop_matrix/instructions.md``. Scenario: many
queries ``(t_q, black_list_q)``, one per user/instant. Since the ranking
(``ranking.rank_items``) depends only on ``t``, it is computed once per
unique ``t`` and then filtered per query -- the black list filtering (CSR
format) runs in ``_filter_rankings_numba``, the only place in the package
where Numba is used (section 3 of the instructions).
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from numba import njit, prange

from .data import InteractionData, blacklist_to_indices
from .ranking import rank_items


def build_blacklist_csr(
    data: InteractionData,
    black_lists: Sequence[Iterable[str] | None],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Converts a list of black lists (one per query) into CSR format.

    Returns
    -------
    bl_indptr : np.ndarray
        ``(Q + 1,)`` int64.
    bl_indices : np.ndarray
        int32, sorted within each query, without duplicates. Unknown apps
        are ignored.

    Notes
    -----
    The Python loop goes over the ``Q`` queries, not over apps or dataset
    rows: each black list arrives as a Python list of arbitrary size, so
    there is no vectorized way to resolve them without touching each query
    once (the same per-query conversion is already done by
    ``blacklist_to_indices``).
    """
    per_query = [blacklist_to_indices(data, bl) for bl in black_lists]

    sizes = np.array([idx.size for idx in per_query], dtype=np.int64)
    bl_indptr = np.zeros(len(per_query) + 1, dtype=np.int64)
    bl_indptr[1:] = np.cumsum(sizes)

    bl_indices = np.concatenate(per_query).astype(np.int32) if per_query else np.empty(0, dtype=np.int32)
    return bl_indptr, bl_indices


@njit(parallel=True, cache=True)
def _filter_rankings_numba(
    rankings: np.ndarray,
    query_rank_row: np.ndarray,
    bl_indptr: np.ndarray,
    bl_indices: np.ndarray,
    n: int,
) -> np.ndarray:
    """
    For each query, walks the ranking of its ``t`` and collects the first
    ``n`` apps that are not in the black list.

    Parameters
    ----------
    rankings : np.ndarray
        ``(U, K)`` int32. Row ``u`` is the ranking of the u-th unique
        ``t``, padded with ``-1`` after the end.
    query_rank_row : np.ndarray
        ``(Q,)`` int64. Row of ``rankings`` used by query ``q``.
    bl_indptr, bl_indices : np.ndarray
        Black lists in CSR (indices sorted per query).
    n : int
        Number of recommendations per query.

    Returns
    -------
    np.ndarray
        ``(Q, n)`` int32 with app indices; positions without a
        recommendation are ``-1``.

    Notes
    -----
    Parallelized with ``prange`` over the queries. Black list membership is
    checked with ``np.searchsorted`` on the query's sorted slice. Stops on
    hitting ``-1`` in the ranking or after collecting ``n`` items.
    """
    n_queries = query_rank_row.shape[0]
    k_max = rankings.shape[1]
    out = np.full((n_queries, n), -1, dtype=np.int32)

    for q in prange(n_queries):
        u = query_rank_row[q]
        bl = bl_indices[bl_indptr[q] : bl_indptr[q + 1]]
        count = 0
        for j in range(k_max):
            app = rankings[u, j]
            if app == -1:
                break
            pos = np.searchsorted(bl, app)
            if pos >= bl.shape[0] or bl[pos] != app:
                out[q, count] = app
                count += 1
                if count == n:
                    break

    return out


def recommend_batch(
    data: InteractionData,
    prefix: np.ndarray,
    n: int,
    ts: np.ndarray,
    w: int,
    bl_indptr: np.ndarray,
    bl_indices: np.ndarray,
    seed: int | None = None,
) -> np.ndarray:
    """
    Batch recommendation for ``Q`` queries.

    Steps
    -----
    1. ``t_unicos, query_rank_row = np.unique(ts, return_inverse=True)``.
    2. ``K = n + max_q(len(black_list_q))``: large enough to guarantee
       ``n`` items after removing any black list.
    3. For each unique ``t`` (a Python loop is acceptable here), calls
       ``rank_items(M, P, t, w, K, seed, exclude=None)`` and writes the
       result into ``rankings[u]`` (padded with ``-1``).
    4. Calls ``_filter_rankings_numba``.

    Parameters
    ----------
    ts : np.ndarray
        ``(Q,)`` day index of each query.
    (other parameters as in ``recommend`` and ``_filter_rankings_numba``)

    Returns
    -------
    np.ndarray
        ``(Q, n)`` int32 with app indices, ``-1`` where there is no item.
        Convert to strings with ``data.apps[idx]`` when needed.

    Notes
    -----
    Produces exactly the same result as calling ``recommend`` query by
    query with the same ``seed`` (guaranteed by the random key from a
    permutation of all apps, section 6.3).
    """
    if n < 1:
        raise ValueError(f"n deve ser >= 1, recebido {n}.")

    t_unicos, query_rank_row = np.unique(ts, return_inverse=True)
    query_rank_row = query_rank_row.astype(np.int64)

    bl_sizes = np.diff(bl_indptr)
    max_bl = int(bl_sizes.max()) if bl_sizes.size > 0 else 0
    k = n + max_bl

    rankings = np.full((t_unicos.shape[0], k), -1, dtype=np.int32)
    for u, t in enumerate(t_unicos):
        ranking = rank_items(data.matrix, prefix, int(t), w, k, seed=seed, exclude=None)
        rankings[u, : ranking.size] = ranking

    return _filter_rankings_numba(rankings, query_rank_row, bl_indptr, bl_indices, n)
