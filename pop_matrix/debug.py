"""Conversions for manual inspection (section 6.5 of
``pop_matrix/instructions.md``).

Not part of the recommendation path -- it only materializes slices of
``M``/``P``/the accumulated matrix as a wide ``pl.DataFrame``, readable by
humans while debugging.
"""

from __future__ import annotations

import datetime as dt
from typing import Sequence

import numpy as np
import polars as pl

from .data import InteractionData

_MAX_APPS_SEM_RECORTE = 1000


def matrix_to_polars(
    data: InteractionData,
    matrix: np.ndarray | None = None,
    day_range: tuple[int, int] | None = None,
    apps: Sequence[str] | None = None,
) -> pl.DataFrame:
    """
    Converts a slice of the matrix (``M`` or accumulated) into a
    ``pl.DataFrame`` indexed by date, with one column per app, for visual
    inspection only.

    Do not use in production: with many apps the wide table is expensive.
    ``day_range`` or ``apps`` is required when ``A > 1000``.

    Parameters
    ----------
    data : InteractionData
        Index mappings (``apps``, ``app_to_idx``, ``start_date``).
    matrix : np.ndarray, optional
        Matrix to convert, shape ``(L, A)``. Default ``data.matrix``. Also
        accepts an accumulated matrix of shape ``(T + 1, A)``
        (``build_accumulated_matrix``) -- row ``i`` always corresponds to
        the date ``start_date + i`` days, whatever the source.
    day_range : tuple[int, int], optional
        ``(inicio, fim)`` (start, end) rows to include, same convention as
        ``ranking.window_bounds`` (``fim`` exclusive). Default: all rows of
        ``matrix``.
    apps : sequence of str, optional
        Subset of ``app_package`` values to include, in the given order.
        Unknown apps are ignored. Default: all apps in ``data``.

    Returns
    -------
    pl.DataFrame
        A ``date`` column (``pl.Date``) plus one column per selected app.

    Raises
    ------
    ValueError
        If ``day_range`` and ``apps`` are both ``None`` and ``data.n_apps``
        is greater than 1000 (slice too wide for inspection).
    """
    if matrix is None:
        matrix = data.matrix

    if day_range is None and apps is None and data.n_apps > _MAX_APPS_SEM_RECORTE:
        raise ValueError(
            f"data.n_apps={data.n_apps} > {_MAX_APPS_SEM_RECORTE}; "
            "especifique 'day_range' ou 'apps' para limitar o recorte "
            "(matrix_to_polars não deve ser usada em produção)."
        )

    row_start, row_end = day_range if day_range is not None else (0, matrix.shape[0])

    if apps is not None:
        col_names = [app for app in apps if app in data.app_to_idx]
        col_idx = [data.app_to_idx[app] for app in col_names]
    else:
        col_names = data.apps.tolist()
        col_idx = list(range(data.n_apps))

    values = matrix[row_start:row_end][:, col_idx]
    dates = [data.start_date + dt.timedelta(days=i) for i in range(row_start, row_end)]

    df = pl.DataFrame(values, schema=col_names)
    return df.insert_column(0, pl.Series("date", dates))
