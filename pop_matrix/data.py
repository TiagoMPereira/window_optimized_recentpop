"""Loading, indices and interaction matrices.

Implements section 6.1 of ``pop_matrix/instructions.md``: lazy reading of
the interactions dataset, construction of the dense matrix ``M`` (days x
apps) and of the prefix-sum matrix ``P``, plus the auxiliary date and
black list conversions used by the ranking (``pop_matrix/ranking.py``).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import polars as pl

_TIMESTAMP_UNITS = ("s", "ms", "us", None)


@dataclass(frozen=True)
class InteractionData:
    """
    Container with the interaction matrix and the index mappings.

    Attributes
    ----------
    matrix : np.ndarray
        Interaction matrix ``M`` of shape ``(T, A)`` and dtype ``int32``.
        ``matrix[d, a]`` is the number of interactions of app ``a`` on day
        ``d``. Days without interactions exist as rows of zeros (continuous
        calendar).
    apps : np.ndarray
        String array of shape ``(A,)``, sorted alphabetically. ``apps[a]``
        is the ``app_package`` of index ``a``.
    start_date : datetime.date
        Date corresponding to row 0 of the matrix.
    app_to_idx : dict[str, int]
        Mapping ``app_package -> app_idx``. Built from ``apps``.

    Notes
    -----
    ``T = matrix.shape[0]`` is the number of days of the continuous
    calendar between the first and the last date of the dataset
    (inclusive). ``A = matrix.shape[1]`` is the number of distinct apps.
    """

    matrix: np.ndarray
    apps: np.ndarray
    start_date: dt.date
    app_to_idx: dict[str, int]

    @property
    def n_days(self) -> int:
        """int: number of days of the continuous calendar (``T``)."""
        return self.matrix.shape[0]

    @property
    def n_apps(self) -> int:
        """int: number of distinct apps (``A``)."""
        return self.matrix.shape[1]


def load_interactions(
    path: str,
    timestamp_unit: str | None = "s",
    timezone: str = "UTC",
) -> pl.LazyFrame:
    """
    Lazily loads the interactions dataset and normalizes time to days.

    Expects the columns ``uid``, ``app_package`` and ``timestamp`` and
    selects only those (``uid`` is kept for evaluation); any other column
    (e.g. ``review``) is dropped. Not used by this project's scripts, which
    read the preprocessed parquet (with ``formated_date``) directly -- see
    ``utils.prepare_pop_matrix_context``.

    Parameters
    ----------
    path : str
        Path to the file. A ``.parquet`` extension uses ``pl.scan_parquet``;
        ``.csv`` uses ``pl.scan_csv``. Other extensions -> ``ValueError``.
    timestamp_unit : {"s", "ms", "us", None}, default "s"
        Timestamp unit when it is a numeric epoch. Use ``None`` when the
        column is already a datetime.
    timezone : str, default "UTC"
        Time zone applied before truncating to the day.

    Returns
    -------
    pl.LazyFrame
        Columns: ``uid``, ``app_package`` (Utf8) and ``date`` (pl.Date).

    Notes
    -----
    No data is materialized here; the plan only runs on the ``collect``
    calls inside ``build_interaction_data``.
    """
    if timestamp_unit not in _TIMESTAMP_UNITS:
        raise ValueError(f"timestamp_unit deve ser um de {_TIMESTAMP_UNITS}, recebido {timestamp_unit!r}.")

    if path.endswith(".parquet"):
        lf = pl.scan_parquet(path)
    elif path.endswith(".csv"):
        lf = pl.scan_csv(path)
    else:
        raise ValueError(f"Extensão de arquivo não suportada: {path!r}. Use .parquet ou .csv.")

    timestamp_expr = pl.col("timestamp")
    if timestamp_unit is not None:
        timestamp_expr = pl.from_epoch(timestamp_expr, time_unit=timestamp_unit)

    date_expr = timestamp_expr.dt.convert_time_zone(timezone).dt.date().alias("date")

    return lf.select(
        pl.col("uid"),
        pl.col("app_package").cast(pl.Utf8),
        date_expr,
    )


def build_interaction_data(lf: pl.LazyFrame) -> InteractionData:
    """
    Builds the dense interaction matrix ``M`` (days x apps) from the
    interactions in long format.

    Steps
    -----
    1. Gets ``start_date = min(date)`` and ``end_date = max(date)``.
    2. Computes ``day_idx = (date - start_date).dt.total_days()`` (Int32).
    3. Computes ``app_idx`` as the alphabetical dense rank of
       ``app_package`` minus 1 (Int32), and ``apps`` as the sorted unique
       ``app_package`` values.
    4. ``group_by(["day_idx", "app_idx"]).agg(pl.len().alias("count"))``,
       collected with the streaming engine.
    5. Allocates ``M = np.zeros((T, A), dtype=np.int32)`` with
       ``T = (end_date - start_date).days + 1``.
    6. Assigns ``M[day_idx, app_idx] = count`` (pairs are unique, so no
       ``np.add.at`` is needed).

    Parameters
    ----------
    lf : pl.LazyFrame
        Interactions with ``app_package`` (Utf8) and ``date`` (pl.Date),
        e.g. the output of ``load_interactions``.

    Returns
    -------
    InteractionData
        Matrix ``M`` and index mappings.

    Raises
    ------
    ValueError
        If the dataset is empty.

    Notes
    -----
    Memory: ``T * A * 4`` bytes. E.g. 3,000 days x 50,000 apps ≈ 600 MB.
    ``T``, ``A`` and the estimated size are printed before allocating.
    """
    stats = lf.select(
        pl.len().alias("n_rows"),
        pl.col("date").min().alias("start_date"),
        pl.col("date").max().alias("end_date"),
    ).collect()

    if stats["n_rows"][0] == 0:
        raise ValueError("O dataset de interações está vazio.")

    start_date: dt.date = stats["start_date"][0]
    end_date: dt.date = stats["end_date"][0]
    n_days = (end_date - start_date).days + 1

    apps = lf.select(pl.col("app_package").unique().sort()).collect()["app_package"].to_numpy()
    n_apps = len(apps)

    estimated_bytes = n_days * n_apps * 4
    print(
        f"build_interaction_data: T={n_days} dias, A={n_apps} apps, "
        f"matriz M estimada em {estimated_bytes / 2**20:.1f} MiB."
    )

    grouped = (
        lf.select(
            (pl.col("date") - start_date).dt.total_days().cast(pl.Int32).alias("day_idx"),
            (pl.col("app_package").rank(method="dense").cast(pl.Int32) - 1).alias("app_idx"),
        )
        .group_by(["day_idx", "app_idx"])
        .agg(pl.len().alias("count"))
        .collect(engine="streaming")
    )

    matrix = np.zeros((n_days, n_apps), dtype=np.int32)
    matrix[grouped["day_idx"].to_numpy(), grouped["app_idx"].to_numpy()] = grouped["count"].to_numpy()

    app_to_idx = dict(zip(apps.tolist(), range(n_apps)))

    return InteractionData(matrix=matrix, apps=apps, start_date=start_date, app_to_idx=app_to_idx)


def build_prefix_sums(matrix: np.ndarray) -> np.ndarray:
    """
    Computes the prefix-sum matrix ``P`` over time.

    ``P[0] = 0`` and ``P[k] = M[0] + ... + M[k-1]``. With it, the
    interaction total of any window ``[i, j)`` is ``P[j] - P[i]``, in O(A),
    for any window size.

    Parameters
    ----------
    matrix : np.ndarray
        Matrix ``M`` of shape ``(T, A)``.

    Returns
    -------
    np.ndarray
        Matrix ``P`` of shape ``(T + 1, A)`` and dtype ``int64`` (int64
        avoids overflow in the cumulative sums).

    Notes
    -----
    Implemented with ``np.cumsum(matrix, axis=0, dtype=np.int64)`` written
    into ``P[1:]`` of a zero-preallocated array, without Python loops.
    """
    n_days, n_apps = matrix.shape
    prefix = np.zeros((n_days + 1, n_apps), dtype=np.int64)
    np.cumsum(matrix, axis=0, dtype=np.int64, out=prefix[1:])
    return prefix


def build_accumulated_matrix(prefix: np.ndarray, w: int) -> np.ndarray:
    """
    Materializes the accumulated interaction matrix for a fixed window
    ``w``.

    ``acc[t, a]`` = interactions of app ``a`` on days ``[t - w, t - 1]``
    (window truncated at day 0). Row ``t`` does NOT include day ``t``.

    Parameters
    ----------
    prefix : np.ndarray
        Matrix ``P`` of shape ``(T + 1, A)``.
    w : int
        Window size in days (``w >= 1``).

    Returns
    -------
    np.ndarray
        Matrix of shape ``(T + 1, A)``, dtype ``int64``. Row ``T``
        corresponds to the day after the last day of the dataset.

    Notes
    -----
    Vectorized: ``acc = P - P[np.maximum(np.arange(T + 1) - w, 0)]``.
    Recommendation does NOT depend on this function (inspection only); it
    uses ``P`` directly.
    """
    if w < 1:
        raise ValueError(f"w deve ser >= 1, recebido {w}.")

    n_rows = prefix.shape[0]
    window_start = np.maximum(np.arange(n_rows) - w, 0)
    return prefix - prefix[window_start]


def date_to_index(data: InteractionData, date: dt.date | dt.datetime | str) -> int:
    """
    Converts a date into the day index ``t`` used by the recommender.

    Parameters
    ----------
    data : InteractionData
    date : date, datetime or ISO str ("YYYY-MM-DD")
        Datetimes are truncated to the day.

    Returns
    -------
    int
        ``(date - data.start_date).days``. May be >= ``T`` (dates after
        the end of the dataset are valid). Negative -> ``ValueError``.
    """
    if isinstance(date, str):
        date = dt.date.fromisoformat(date)
    elif isinstance(date, dt.datetime):
        date = date.date()
    elif not isinstance(date, dt.date):
        raise TypeError(f"date deve ser date, datetime ou str ISO, recebido {type(date)!r}.")

    index = (date - data.start_date).days
    if index < 0:
        raise ValueError(f"date {date} é anterior a start_date ({data.start_date}).")
    return index


def blacklist_to_indices(data: InteractionData, black_list: Iterable[str] | None) -> np.ndarray:
    """
    Converts a list of ``app_package`` values into app indices.

    Unknown apps (not in ``data.apps``) are silently ignored.

    Returns
    -------
    np.ndarray
        Unique, sorted indices, dtype ``int32``. Empty array if
        ``black_list`` is ``None`` or empty.
    """
    if black_list is None:
        return np.empty(0, dtype=np.int32)

    indices = {data.app_to_idx[app] for app in black_list if app in data.app_to_idx}
    if not indices:
        return np.empty(0, dtype=np.int32)

    return np.array(sorted(indices), dtype=np.int32)
