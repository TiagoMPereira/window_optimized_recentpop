"""MobileRec preprocessing with a split IDENTICAL to RecBole's internal one
(the one used by ``recbole_pop/run_pop_recbole_split.py``).

Differences from ``preprocessing_mobilerec.py``:

- nulls: drops rows with null ``uid``/``app_package``/``unix_timestamp``
  (the three columns RecBole reads), keeping the original CSV order;
- filters: users >= 5 and items >= 15 interactions, applied iteratively
  like RecBole's ``_filter_by_inter_num``;
- ordering: by the full ``unix_timestamp`` within each user, ties broken
  by CSV row order (RecBole's stable sort) -- instead of by day
  (``formated_date``) as in ``preprocessing_mobilerec.py``, which also
  breaks same-day ties by CSV row order;
- leave-one-out split: test = last interaction, validation = second to
  last, train = the rest.

``formated_date`` is still the day used by the interaction matrix (same
source as ``preprocessing_mobilerec.py``); if missing, the UTC date of
``unix_timestamp`` is used.

Saves ``data/processed/mobilerec_recbole_split.parquet`` (``uid``,
``app_package``, ``formated_date``, ``unix_timestamp``,
``interaction_rank``, ``split``).

Example:
    python preprocessing_mobilerec_recbole_split.py
"""

import argparse
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.csv as arrow_csv

from utils.recbole_split import add_recbole_split, filter_by_inter_num

DEFAULT_INPUT_PATH = Path("data/input/mobilerec_final.csv")
DEFAULT_OUTPUT_PATH = Path("data/processed/mobilerec_recbole_split.parquet")
MIN_USER_INTERACTIONS = 5
MIN_ITEM_INTERACTIONS = 15
READ_BLOCK_SIZE = 64 * 1024 * 1024
COLUMN_TYPES = {
    "uid": pa.string(),
    "app_package": pa.string(),
    "formated_date": pa.string(),
    "unix_timestamp": pa.float64(),
}


def read_raw_interactions(csv_path: Path) -> pl.DataFrame:
    """Reads ``uid``/``app_package``/``formated_date``/``unix_timestamp``
    from the raw CSV in the original order and adds ``row_idx`` (the row's
    position in the file, used as a tiebreaker). ``newlines_in_values=True``
    because of the line breaks inside ``review``."""
    reader = arrow_csv.open_csv(
        csv_path,
        read_options=arrow_csv.ReadOptions(block_size=READ_BLOCK_SIZE),
        parse_options=arrow_csv.ParseOptions(newlines_in_values=True),
        convert_options=arrow_csv.ConvertOptions(
            include_columns=list(COLUMN_TYPES),
            column_types=COLUMN_TYPES,
        ),
    )
    table = pa.Table.from_batches(list(reader), schema=reader.schema)
    return pl.from_arrow(table).with_row_index("row_idx")


def prepare_recbole_split_dataset(input_path: Path, min_user: int, min_item: int) -> pl.DataFrame:
    print(f"Lendo {input_path} (apenas {', '.join(COLUMN_TYPES)})...")
    df = read_raw_interactions(input_path)
    print(f"Linhas lidas: {df.height:,}")

    n_before = df.height
    df = df.drop_nulls(["uid", "app_package", "unix_timestamp"])
    print(f"Removidas {n_before - df.height:,} linhas com uid/app_package/unix_timestamp nulos (como o RecBole)")

    utc_date = pl.from_epoch(pl.col("unix_timestamp").cast(pl.Int64), time_unit="s").dt.date()
    df = df.with_columns(pl.col("formated_date").str.to_date("%Y-%m-%d", strict=False).alias("date"))
    n_null_date = df["date"].null_count()
    n_divergent = df.filter(pl.col("date").is_not_null() & (pl.col("date") != utc_date)).height
    print(
        f"Conferencia: {n_null_date:,} linhas sem formated_date (preenchidas com a data UTC de unix_timestamp) | "
        f"{n_divergent:,} com formated_date != data UTC de unix_timestamp"
    )
    df = df.with_columns(pl.col("date").fill_null(utc_date))

    print(f"Filtrando usuarios >= {min_user} e itens >= {min_item} interacoes (iterativo, como o RecBole)...")
    n_before = df.height
    df = filter_by_inter_num(df, min_user, min_item)
    print(
        f"Removidas {n_before - df.height:,} interacoes | usuarios: {df['uid'].n_unique():,} | "
        f"apps: {df['app_package'].n_unique():,} | interacoes: {df.height:,}"
    )
    if df.is_empty():
        raise ValueError("Nenhuma interacao restante apos os filtros.")

    print("Calculando interaction_rank (ordem: uid, unix_timestamp, linha do CSV) e split...")
    df = add_recbole_split(df, uid_col="uid", time_col="unix_timestamp", order_col="row_idx")

    check_recbole_split(df, min_user)

    return df.select(
        "uid",
        "app_package",
        pl.col("date").dt.strftime("%Y-%m-%d").alias("formated_date"),
        "unix_timestamp",
        "interaction_rank",
        "split",
    )


def check_recbole_split(df: pl.DataFrame, min_user: int) -> None:
    """Sanity checks + numbers comparable with
    ``docs/recbole_pop_implementation.md`` (sections 4 and 7.2)."""
    per_user = df.group_by("uid").agg(
        pl.len().alias("n"),
        (pl.col("split") == "val").sum().alias("n_val"),
        (pl.col("split") == "test").sum().alias("n_test"),
    )
    if per_user["n"].min() < min_user:
        raise AssertionError(f"Ha usuarios com menos de {min_user} interacoes.")
    if not ((per_user["n_val"] == 1) & (per_user["n_test"] == 1)).all():
        raise AssertionError("Todo usuario deve ter exatamente 1 interacao de val e 1 de test.")

    print("Distribuicao dos splits:")
    for split, count in df.group_by("split").len().sort("split").iter_rows():
        print(f"  {split}: {count:,}")
    print(f"Periodo: {df['date'].min()} a {df['date'].max()}")

    last = df.filter(pl.col("split").is_in(["val", "test"])).pivot(
        on="split", index="uid", values="unix_timestamp", aggregate_function="first"
    )
    n_tie_test_val = last.filter(pl.col("test") == pl.col("val")).height
    print(f"Usuarios com teste e validacao no mesmo timestamp: {n_tie_test_val:,}")

    top = (
        df.filter(pl.col("split") == "train")
        .group_by("app_package")
        .len()
        .sort(["len", "app_package"], descending=[True, False])
        .head(3)
    )
    print("Top-3 apps por interacoes de treino:")
    for app, count in top.iter_rows():
        print(f"  {app}: {count:,}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-path", type=Path, default=DEFAULT_INPUT_PATH, help="CSV bruto do MobileRec")
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH, help="Parquet de saida")
    parser.add_argument("--min-user-interactions", type=int, default=MIN_USER_INTERACTIONS)
    parser.add_argument("--min-item-interactions", type=int, default=MIN_ITEM_INTERACTIONS)
    args = parser.parse_args()

    if not args.input_path.is_file():
        parser.error(f"Arquivo de entrada nao encontrado: {args.input_path}")

    df = prepare_recbole_split_dataset(args.input_path, args.min_user_interactions, args.min_item_interactions)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = args.output_path.with_name(args.output_path.name + ".part")
    print(f"Salvando {args.output_path}...")
    try:
        df.write_parquet(temporary_output)
        temporary_output.replace(args.output_path)
    except Exception:
        temporary_output.unlink(missing_ok=True)
        raise
    print(f"Concluido: {df.height:,} interacoes salvas em {args.output_path}")


if __name__ == "__main__":
    main()
