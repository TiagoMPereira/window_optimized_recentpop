"""RecBole's Pop on MobileRec with RecBole's INTERNAL split.

Reads the raw CSV (``../data/input/mobilerec_final.csv``) loading only
``uid``, ``app_package`` and ``unix_timestamp`` -- without the ``split``
column from our preprocessing -- drops rows with nulls in those columns
and lets RecBole do the filtering and the split:

- ``user_inter_num_interval: [5, inf)`` and
  ``item_inter_num_interval: [15, inf)``: users with at least 5 and items
  with at least 15 interactions, filtered iteratively by RecBole
  (replicated by ``preprocessing_mobilerec_recbole_split.py``);
- ``eval_args``: temporal order (``TO``), grouped by user, leave-one-out
  (``LS: valid_and_test``) -> test = last interaction, validation =
  second to last, train = the rest; ``full`` evaluation (ranking over all
  items, masking the items the user already saw -- except the target item
  itself, which RecBole never masks).

RecBole's sort is stable (``np.argsort(kind="stable")``): timestamp ties
keep the file order, which is the original MobileRec CSV order.

The ``.inter`` file is rewritten on every run (once, even when running
several Pop implementations).

Pop implementations (``--pop-impl``; by default all those in
``POP_IMPLS`` run):

- ``exact``: ``ExactPop``, a subclass of RecBole's ``Pop`` that counts the
  train interactions with ``index_add_``, without negative sampling ->
  ``item_cnt`` = the actual number of interactions of each item in train
  (independent of the batch size).
- ``recbole``: the original ``Pop`` with RecBole's default configuration
  (``train_batch_size=2048``, uniform 1:1 negative sampling). In
  ``Pop.calculate_loss``, ``item_cnt[item] = item_cnt[item] + 1`` with
  advanced indexing increments each item ONCE per batch, even if it
  appears several times in the batch -- ``item_cnt`` becomes "in how many
  batches the item appears" (popular items saturate at the number of
  batches and tie) -- and the sampled negative items are counted too.
  This is the framework's out-of-the-box behavior.
- ``recbole_batch1``: the original ``Pop`` with ``train_batch_size=1`` and
  no negative sampling. With 1 interaction per batch the "once per batch"
  increment becomes the exact count (same ``item_cnt`` as ``exact``), but
  the trainer loop runs once per interaction: ~0.12 ms/interaction, ~35
  min on the full MobileRec.

A commented-out ``recbole_b4096`` entry (batch 4096, no negatives) holds
the likely configuration of the MobileRec paper's Pop.

Does not use ``recbole.quick_start``: that module imports ``ray`` at the
top, and the ``ray<=2.6.3`` required by RecBole 1.2.1 has no wheel for
Python 3.12 (``ray`` is only used for hyperparameter tuning, not needed
here). The ``run_pop`` flow is the same as ``quick_start.run_recbole``.

Examples:
    python run_pop_recbole_split.py                       # exact, recbole e recbole_batch1
    python run_pop_recbole_split.py --pop-impl exact recbole
    python run_pop_recbole_split.py --sample-users 5000   # debug rapido
"""

import argparse
import json
import time
from logging import getLogger
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.csv as arrow_csv
import torch

# O RecBole 1.1.1 usa np.float/np.bool, removidos no NumPy 1.24 (e o NumPy
# minimo para Python 3.12 e o 1.26). Eram so aliases dos builtins; o
# RecBole 1.2.1 nao usa esses nomes, entao isto nao o afeta.
for _alias, _builtin in (("float", float), ("bool", bool)):
    if _alias not in np.__dict__:
        setattr(np, _alias, _builtin)

from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.model.general_recommender import Pop
from recbole.utils import get_trainer, init_logger, init_seed

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
OUTPUT_DIR = BASE_DIR / "output"
DEFAULT_INPUT_PATH = BASE_DIR.parent / "data" / "input" / "mobilerec_final.csv"
DATASET_NAME = "mobilerec_recbole_split"
MIN_USER_INTERACTIONS = 5
MIN_ITEM_INTERACTIONS = 15
READ_BLOCK_SIZE = 64 * 1024 * 1024

MODEL = "Pop"
SEED = 42
TOPK = [1, 5, 10, 15, 20]
METRICS = ["Hit", "NDCG"]
VALID_METRIC = "NDCG@20"
# Avaliacao full-sort: cada batch tem eval_batch_size // n_items usuarios.
# Com ~10 mil apps, o default do RecBole (4096) daria 1 usuario por batch.
EVAL_BATCH_SIZE = 4_000_000
TRAIN_BATCH_SIZE = 100_000

USER_FIELD = "uid"
ITEM_FIELD = "app_package"
TIME_FIELD = "timestamp"


class ExactPop(Pop):
    """RecBole's ``Pop`` with exact counting: each train interaction adds 1
    to its item (``index_add_`` accumulates repeated indices within the
    batch, which the advanced-indexing assignment of the original ``Pop``
    does not)."""

    def calculate_loss(self, interaction):
        item = interaction[self.ITEM_ID]
        ones = torch.ones(item.shape[0], 1, dtype=self.item_cnt.dtype, device=self.device)
        self.item_cnt.index_add_(0, item, ones)
        self.max_cnt = torch.max(self.item_cnt, dim=0)[0]
        return torch.nn.Parameter(torch.zeros(1)).to(self.device)


# implementacao -> (classe do modelo, configuracao de treino)
POP_IMPLS = {
    "exact": (ExactPop, {"train_neg_sample_args": None, "train_batch_size": TRAIN_BATCH_SIZE}),
    "recbole": (Pop, {}),  # defaults do RecBole: batch 2048, negativo uniforme 1:1
    "recbole_batch1": (Pop, {"train_neg_sample_args": None, "train_batch_size": 1}),
    # config provavel do paper do MobileRec (secao 5.1: batch 4096, CE loss -> sem negativos)
    # "recbole_b4096": (Pop, {"train_neg_sample_args": None, "train_batch_size": 4096}),
}


def read_raw_interactions(csv_path: Path) -> pl.DataFrame:
    """Reads only ``uid``/``app_package``/``unix_timestamp`` from the raw
    CSV, in the original order, renamed to ``USER_FIELD``/``ITEM_FIELD``/
    ``TIME_FIELD``. ``newlines_in_values=True`` is required because of the
    line breaks inside ``review`` (even without loading that column)."""
    reader = arrow_csv.open_csv(
        csv_path,
        read_options=arrow_csv.ReadOptions(block_size=READ_BLOCK_SIZE),
        parse_options=arrow_csv.ParseOptions(newlines_in_values=True),
        convert_options=arrow_csv.ConvertOptions(
            include_columns=["uid", "app_package", "unix_timestamp"],
            column_types={"uid": pa.string(), "app_package": pa.string(), "unix_timestamp": pa.float64()},
        ),
    )
    table = pa.Table.from_batches(list(reader), schema=reader.schema)
    return pl.from_arrow(table).rename({"uid": USER_FIELD, "app_package": ITEM_FIELD, "unix_timestamp": TIME_FIELD})


def sample_users(df: pl.DataFrame, n_users: int, seed: int) -> pl.DataFrame:
    users = df.select(USER_FIELD).unique().sort(USER_FIELD).sample(n=n_users, seed=seed)
    return df.join(users, on=USER_FIELD, how="semi", maintain_order="left")


def write_atomic_inter(df: pl.DataFrame, path: Path) -> None:
    """Writes ``uid``/``app_package``/``timestamp`` in RecBole's atomic
    format (TSV with a ``field:type`` header), keeping the row order. Writes
    to a ``.part`` file first and renames it, so an interrupted run never
    leaves a truncated ``.inter``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = path.with_name(path.name + ".part")
    header = {USER_FIELD: f"{USER_FIELD}:token", ITEM_FIELD: f"{ITEM_FIELD}:token", TIME_FIELD: f"{TIME_FIELD}:float"}
    try:
        df.select(USER_FIELD, ITEM_FIELD, TIME_FIELD).rename(header).write_csv(
            temporary_output, separator="\t", quote_style="never"
        )
        temporary_output.replace(path)
    except Exception:
        temporary_output.unlink(missing_ok=True)
        raise
    print(f"Salvo {path} ({df.height:,} linhas)")


def output_dir_for(dataset_name: str, pop_impl: str, seed: int) -> Path:
    return OUTPUT_DIR / dataset_name / pop_impl / str(seed)


def build_config_dict(dataset_name: str, seed: int, pop_impl: str) -> dict:
    config = {
        "data_path": str(DATASET_DIR),
        "dataset": dataset_name,
        "checkpoint_dir": str(output_dir_for(dataset_name, pop_impl, seed) / "saved"),
        "USER_ID_FIELD": USER_FIELD,
        "ITEM_ID_FIELD": ITEM_FIELD,
        "TIME_FIELD": TIME_FIELD,
        "RATING_FIELD": None,
        "load_col": {"inter": [USER_FIELD, ITEM_FIELD, TIME_FIELD]},
        "user_inter_num_interval": f"[{MIN_USER_INTERACTIONS},inf)",
        "item_inter_num_interval": f"[{MIN_ITEM_INTERACTIONS},inf)",
        "eval_args": {
            "split": {"LS": "valid_and_test"},
            "order": "TO",
            "group_by": "user",
            "mode": "full",
        },
        "seed": seed,
        "reproducibility": True,
        "use_gpu": False,
        "show_progress": False,
        "eval_batch_size": EVAL_BATCH_SIZE,
        "metrics": METRICS,
        "topk": TOPK,
        "valid_metric": VALID_METRIC,
        "metric_decimal_place": 6,
    }
    config.update(POP_IMPLS[pop_impl][1])
    return config


def run_pop(config_dict: dict, description: str, pop_impl: str) -> dict:
    """Trains Pop (1 epoch: ``TraditionalTrainer``), evaluates validation
    and test and saves ``results.json`` to
    ``output/<dataset>/<pop_impl>/<seed>/``."""
    model_class = POP_IMPLS[pop_impl][0]
    config = Config(model=MODEL, config_dict=config_dict)
    init_seed(config["seed"], config["reproducibility"])
    # init_logger usa logging.basicConfig, que nao faz nada se o root logger
    # ja tiver handlers: sem isso, rodar varias implementacoes no mesmo
    # processo mandaria todos os logs para o arquivo da primeira.
    logger = getLogger()
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    init_logger(config)
    logger.info(config)

    start = time.perf_counter()
    dataset = create_dataset(config)
    logger.info(dataset)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    init_seed(config["seed"] + config["local_rank"], config["reproducibility"])
    model = model_class(config, train_data._dataset).to(config["device"])
    trainer = get_trainer(config["MODEL_TYPE"], config["model"])(config, model)

    best_valid_score, best_valid_result = trainer.fit(
        train_data, valid_data, saved=True, show_progress=config["show_progress"]
    )
    # Com 1 epoca o modelo em memoria ja e o melhor. load_best_model=True
    # recarregaria o checkpoint com torch.load, que no torch >= 2.6
    # (weights_only=True por padrao) falha com o checkpoint do RecBole.
    test_result = trainer.evaluate(test_data, load_best_model=False, show_progress=config["show_progress"])
    elapsed = time.perf_counter() - start

    logger.info(f"best valid: {dict(best_valid_result)}")
    logger.info(f"test result: {dict(test_result)}")

    results = {
        "description": description,
        "model": MODEL,
        "pop_impl": pop_impl,
        "dataset": config["dataset"],
        "seed": config["seed"],
        "train_batch_size": config["train_batch_size"],
        "train_neg_sample_args": config["train_neg_sample_args"],
        "eval_args": config["eval_args"],
        "benchmark_filename": config["benchmark_filename"],
        "n_users": dataset.user_num - 1,  # o RecBole reserva o id 0 ([PAD])
        "n_items": dataset.item_num - 1,
        "n_interactions": dataset.inter_num,
        "n_train": len(train_data._dataset),
        "n_valid": len(valid_data._dataset),
        "n_test": len(test_data._dataset),
        "valid_metric": VALID_METRIC,
        "valid": {k: float(v) for k, v in best_valid_result.items()},
        "test": {k: float(v) for k, v in test_result.items()},
        "elapsed_s": elapsed,
    }

    output_dir = output_dir_for(config["dataset"], pop_impl, config["seed"])
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Resultados salvos em {results_path}")
    print(json.dumps({"valid": results["valid"], "test": results["test"]}, indent=2))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-path", type=Path, default=DEFAULT_INPUT_PATH, help="CSV bruto do MobileRec")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--pop-impl", nargs="+", choices=list(POP_IMPLS), default=list(POP_IMPLS),
        help="Implementacoes do Pop a rodar, em sequencia (default: todas). "
        "exact: contagem real; recbole: Pop original com config default; "
        "recbole_batch1: Pop original com batch 1 e sem negativos (lento)",
    )
    parser.add_argument("--sample-users", type=int, default=None, help="Usa so N usuarios sorteados (debug)")
    args = parser.parse_args()

    dataset_name = DATASET_NAME if args.sample_users is None else f"{DATASET_NAME}_sample{args.sample_users}"
    inter_path = DATASET_DIR / dataset_name / f"{dataset_name}.inter"

    if not args.input_path.is_file():
        parser.error(f"Arquivo de entrada nao encontrado: {args.input_path}")
    print(f"Lendo {args.input_path} (apenas uid, app_package, unix_timestamp)...")
    df = read_raw_interactions(args.input_path).drop_nulls()
    if args.sample_users is not None:
        df = sample_users(df, args.sample_users, args.seed)
    write_atomic_inter(df, inter_path)

    for pop_impl in args.pop_impl:
        run_pop(
            build_config_dict(dataset_name, args.seed, pop_impl),
            description="RecBole Pop - split interno do RecBole (LS valid_and_test, TO, por usuario)",
            pop_impl=pop_impl,
        )


if __name__ == "__main__":
    main()
