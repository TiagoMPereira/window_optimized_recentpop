"""Window counts, popularity ranking and tie-breaking.

Implements sections 6.2 and 6.3 of ``pop_matrix/instructions.md``: the
bounds of a window ``[t - w, t - 1]`` in row indices of ``M``, the
interaction total of each app in that window (via the prefix sums ``P``)
and the ranking rule with lexicographic tie-breaking (``np.lexsort``, no
recursion), optimized with ``np.argpartition`` to avoid sorting all ``A``
apps.
"""

from __future__ import annotations

import datetime as dt
from typing import Iterable

import numpy as np

from .data import InteractionData, blacklist_to_indices, date_to_index


def window_bounds(t: int, w: int, n_days: int) -> tuple[int, int]:
    """
    Computes the window bounds ``[inicio, fim)`` (start, end) in row
    indices of ``M``.

    ``inicio = clip(t - w, 0, n_days)`` and ``fim = clip(t, 0, n_days)``.

    Raises
    ------
    ValueError
        If ``t < 0`` or ``w < 1``.
    """
    if t < 0:
        raise ValueError(f"t deve ser >= 0, recebido {t}.")
    if w < 1:
        raise ValueError(f"w deve ser >= 1, recebido {w}.")

    inicio = min(max(t - w, 0), n_days)
    fim = min(max(t, 0), n_days)
    return inicio, fim


def window_counts(prefix: np.ndarray, t: int, w: int) -> np.ndarray:
    """
    Interaction total of each app in the window ``[t - w, t - 1]``.

    Returns
    -------
    np.ndarray
        ``(A,)`` int64 vector: ``P[fim] - P[inicio]`` (see
        ``window_bounds``).
    """
    n_days = prefix.shape[0] - 1
    inicio, fim = window_bounds(t, w, n_days)
    return prefix[fim] - prefix[inicio]


def rank_items(
    matrix: np.ndarray,
    prefix: np.ndarray,
    t: int,
    w: int,
    k: int,
    seed: int | None = None,
    exclude: np.ndarray | None = None,
) -> np.ndarray:
    """
    Returns the top ``k`` apps at instant ``t`` according to the
    popularity rule with lexicographic tie-breaking.

    Parameters
    ----------
    matrix : np.ndarray
        Interaction matrix ``M`` ``(T, A)``, used for the daily
        tie-breaking.
    prefix : np.ndarray
        Prefix sums ``P`` ``(T + 1, A)``, used for the window totals.
    t : int
        Day index of the recommendation. Day ``t`` itself is not counted.
    w : int
        Window size in days (``w >= 1``).
    k : int
        Maximum number of apps to return (``k >= 0``).
    seed : int or None, default None
        Seed of the final random tie-break. The same ``(seed, t)`` always
        produces the same result.
    exclude : np.ndarray or None, default None
        App indices to exclude (e.g. an already converted black list).

    Returns
    -------
    np.ndarray
        App indices (int32) in recommendation order, of size
        ``min(k, number of eligible apps)``. May be empty.

    Notes
    -----
    Complexity: O(A) for the totals and ``argpartition`` plus
    O(w · c · log c) for the ``lexsort``, where ``c`` is the number of
    candidates (usually small).
    """
    n_days, n_apps = matrix.shape
    inicio, fim = window_bounds(t, w, n_days)

    if k <= 0 or inicio >= fim:
        return np.empty(0, dtype=np.int32)

    totais = prefix[fim] - prefix[inicio]
    elig_mask = totais > 0
    if exclude is not None and exclude.size > 0:
        elig_mask[exclude] = False

    elig_idx = np.flatnonzero(elig_mask)
    n_elig = elig_idx.size
    if n_elig == 0:
        return np.empty(0, dtype=np.int32)

    elig_totais = totais[elig_idx]
    if n_elig <= k:
        cand = elig_idx
    else:
        # v = k-esimo maior total entre os elegiveis (argpartition, sem
        # ordenar todo mundo); candidatos = todos com total >= v, o que
        # pode incluir mais de k itens se houver empate exatamente em v.
        kth = n_elig - k
        partitioned = np.argpartition(elig_totais, kth)
        v = elig_totais[partitioned[kth]]
        cand = elig_idx[elig_totais >= v]

    seed_seq = [seed, t] if seed is not None else None
    rng = np.random.default_rng(seed_seq)
    prioridade = rng.permutation(n_apps)

    janela = matrix[inicio:fim, cand]  # linha 0 = dia mais antigo (t-w), ultima = t-1
    chaves = np.vstack([prioridade[cand], -janela, -totais[cand]])
    ordem = cand[np.lexsort(chaves)]

    return ordem[:k].astype(np.int32)


def recommend(
    data: InteractionData,
    prefix: np.ndarray,
    n: int,
    t: int | dt.date | str,
    w: int,
    black_list: Iterable[str] | None = None,
    seed: int | None = None,
) -> list[str]:
    """
    Recommends the ``n`` most popular apps in the window ``[t - w, t - 1]``.

    Parameters
    ----------
    data : InteractionData
        Original interaction matrix and mappings.
    prefix : np.ndarray
        Prefix sums of ``data.matrix`` (``build_prefix_sums``).
    n : int
        Number of apps to recommend (``n >= 1``).
    t : int, date or str
        Instant of the recommendation. An int is treated as a day index;
        date/str is converted with ``date_to_index``.
    w : int
        Window size in days.
    black_list : iterable of str, optional
        ``app_package`` values that cannot be recommended. Unknown apps are
        ignored.
    seed : int, optional
        Seed of the random tie-break.

    Returns
    -------
    list[str]
        Recommended ``app_package`` values, best to worst. May have fewer
        than ``n`` items if there are not enough eligible apps (total > 0
        and not in the black list), and is empty if the window is empty.

    Examples
    --------
    >>> recommend(data, P, n=10, t="2024-03-15", w=7, black_list=["com.foo"], seed=42)
    ['com.bar', 'com.baz', ...]
    """
    if n < 1:
        raise ValueError(f"n deve ser >= 1, recebido {n}.")

    t_idx = date_to_index(data, t) if isinstance(t, (str, dt.date)) else int(t)
    exclude = blacklist_to_indices(data, black_list)

    ordem = rank_items(data.matrix, prefix, t_idx, w, n, seed=seed, exclude=exclude)
    return data.apps[ordem].tolist()
