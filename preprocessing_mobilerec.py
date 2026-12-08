"""MobileRec preprocessing (same logic as
``amazon_pop/feature_engineering_amazon_2023.py``).

Steps:
  1. Reads the raw CSV (``data/input/mobilerec_final.csv``) selecting ONLY
     ``uid``, ``app_package``, ``formated_date`` and ``unix_timestamp`` --
     the text columns (``review``, ``date``, ``app_category``) and the
     unused ones (``rating``, ``votes``) are never loaded.
  2. Normalizes time to days (``formated_date`` is the source of truth;
     ``unix_timestamp`` is only used for cross-checking and then dropped).
  3. Filters by start date (``--min-date``; default: no filtering).
  4. Keeps users with at least 5 interactions.
  5. Sorts chronologically by (uid, date, CSV row) and creates
     ``interaction_rank``. Same-day ties keep the original file order,
     matching RecBole's stable sort (``order: TO``).
  6. Per-user leave-one-out split: test = last interaction, val =
     second to last, train = the rest.
  7. Saves ``data/processed/mobilerec_fe.parquet`` (``uid``,
     ``app_package``, ``formated_date`` "YYYY-MM-DD", ``interaction_rank``,
     ``split``).

Examples:
    python preprocessing_mobilerec.py
    python preprocessing_mobilerec.py --min-date 2015-01-01
"""

import argparse
import datetime as dt
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.csv as arrow_csv

from utils import add_data_split, add_interaction_rank


DEFAULT_INPUT_PATH = Path("data/input/mobilerec_final.csv")
DEFAULT_OUTPUT_PATH = Path("data/processed/mobilerec_fe.parquet")
MIN_USER_INTERACTIONS = 5
MIN_DATE = None  # todo o periodo; aceita "YYYY-MM-DD" via --min-date
READ_BLOCK_SIZE = 64 * 1024 * 1024
COLUMN_TYPES = {
    "uid": pa.string(),
    "app_package": pa.string(),
    "formated_date": pa.string(),
    "unix_timestamp": pa.float64(),
}
REQUIRED_COLUMNS = {"uid", "app_package", "formated_date"}


def read_interactions(csv_path: Path) -> pl.DataFrame:
    """Reads the raw MobileRec CSV loading ONLY the columns in
    ``COLUMN_TYPES``.

    ``newlines_in_values=True`` is required even without loading
    ``review``: the review text has line breaks inside quotes and, without
    this option, the parser would split the row there and misalign all the
    following columns.
    """
    header = arrow_csv.open_csv(
        csv_path,
        read_options=arrow_csv.ReadOptions(block_size=1024 * 1024),
        parse_options=arrow_csv.ParseOptions(newlines_in_values=True),
    ).schema.names
    missing_columns = REQUIRED_COLUMNS.difference(header)
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing_columns))}")
    columns = [c for c in COLUMN_TYPES if c in header]

    reader = arrow_csv.open_csv(
        csv_path,
        read_options=arrow_csv.ReadOptions(block_size=READ_BLOCK_SIZE),
        parse_options=arrow_csv.ParseOptions(newlines_in_values=True),
        convert_options=arrow_csv.ConvertOptions(
            include_columns=columns,
            column_types={c: COLUMN_TYPES[c] for c in columns},
        ),
    )
    table = pa.Table.from_batches(list(reader), schema=reader.schema)
    # row_idx = posicao da linha no CSV, usada como desempate de interacoes
    # do mesmo dia (ordenacao estavel do RecBole: empates mantem a ordem do
    # arquivo).
    return pl.from_arrow(table).with_row_index("row_idx")


def prepare_dataset(input_path: Path, min_date: dt.date | None, min_user_interactions: int) -> pl.DataFrame:
    print(f"Lendo {input_path} (apenas {', '.join(COLUMN_TYPES)})...")
    df = read_interactions(input_path)
    print(
        f"Linhas lidas: {df.height:,} | usuarios: {df['uid'].n_unique():,} | "
        f"apps: {df['app_package'].n_unique():,}"
    )

    print("Normalizando o tempo em dias (formated_date)...")
    df = df.with_columns(pl.col("formated_date").str.to_date("%Y-%m-%d", strict=False).alias("date"))
    if "unix_timestamp" in df.columns:
        n_divergent = df.filter(
            pl.col("date").is_not_null()
            & pl.col("unix_timestamp").is_not_null()
            & (pl.from_epoch(pl.col("unix_timestamp").cast(pl.Int64), time_unit="s").dt.date() != pl.col("date"))
        ).height
        print(f"Conferencia: {n_divergent:,} linhas com formated_date != data UTC de unix_timestamp")

    n_before = df.height
    df = df.select("uid", "app_package", "date", "row_idx").drop_nulls()
    print(f"Removidas {n_before - df.height:,} linhas com uid/app_package/data nulos")

    if min_date is None:
        print("Sem recorte temporal (todo o periodo e considerado)...")
    else:
        print(f"Mantendo interacoes a partir de {min_date}...")
        df = df.filter(pl.col("date") >= min_date)

    print(f"Mantendo usuarios com pelo menos {min_user_interactions} interacoes...")
    n_users_before = df["uid"].n_unique()
    df = df.filter(pl.len().over("uid") >= min_user_interactions)
    print(
        f"Usuarios: {n_users_before:,} -> {df['uid'].n_unique():,} | "
        f"interacoes: {df.height:,} | apps: {df['app_package'].n_unique():,}"
    )
    if df.is_empty():
        raise ValueError("Nenhuma interacao restante apos os filtros.")

    print("Calculando interaction_rank (ordem: uid, data, linha do CSV -- como o RecBole)...")
    df = add_interaction_rank(df, uid_col="uid", date_col="date", tiebreak_col="row_idx")

    print("Calculando split treino/val/teste...")
    df = add_data_split(df, uid_col="uid")

    check_dataset(df, min_user_interactions)

    return df.select(
        "uid",
        "app_package",
        pl.col("date").dt.strftime("%Y-%m-%d").alias("formated_date"),
        "interaction_rank",
        "split",
    )


def check_dataset(df: pl.DataFrame, min_user_interactions: int) -> None:
    """Sanity checks on the final dataset (before saving)."""
    per_user = df.group_by("uid").agg(
        pl.len().alias("n"),
        (pl.col("split") == "val").sum().alias("n_val"),
        (pl.col("split") == "test").sum().alias("n_test"),
    )
    if per_user["n"].min() < min_user_interactions:
        raise AssertionError(f"Ha usuarios com menos de {min_user_interactions} interacoes.")
    if not ((per_user["n_val"] == 1) & (per_user["n_test"] == 1)).all():
        raise AssertionError("Todo usuario deve ter exatamente 1 interacao de val e 1 de test.")

    split_counts = df.group_by("split").len().sort("split")
    print("Distribuicao dos splits:")
    for split, count in split_counts.iter_rows():
        print(f"  {split}: {count:,}")
    print(f"Periodo: {df['date'].min()} a {df['date'].max()}")

    n_duplicated = df.height - df.select("uid", "app_package").n_unique()
    print(f"Pares (uid, app_package) repetidos (mantidos): {n_duplicated:,}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-path", type=Path, default=DEFAULT_INPUT_PATH, help="CSV bruto do MobileRec")
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH, help="Parquet de saida")
    parser.add_argument(
        "--min-date", type=dt.date.fromisoformat, default=MIN_DATE,
        help="Data inicial (YYYY-MM-DD). Default: sem recorte (todo o periodo)",
    )
    parser.add_argument("--min-user-interactions", type=int, default=MIN_USER_INTERACTIONS)
    args = parser.parse_args()

    if not args.input_path.is_file():
        parser.error(f"Arquivo de entrada nao encontrado: {args.input_path}")

    df = prepare_dataset(args.input_path, args.min_date, args.min_user_interactions)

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
