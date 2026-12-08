"""Runs ``run_pop_recbole_split.py`` for several seeds (``SEEDS``), with the
Pop implementations in ``POP_IMPLS`` for each one. Each seed is a separate
process; if one fails, the others keep going and the failures are listed at
the end.

Example:
    python run_pop_recbole_split_seeds.py
"""

import subprocess
import sys
import time
from pathlib import Path

SEEDS = [21, 42, 63, 84]
# SEEDS = [0, 21, 42, 63, 84]
# SEEDS = [1]
POP_IMPLS = ["recbole_batch1"]
# POP_IMPLS = ["recbole", "recbole_batch1"]
# POP_IMPLS = ["exact", "recbole", "recbole_batch1"]
SCRIPT = Path(__file__).resolve().parent / "run_pop_recbole_split.py"


def main() -> None:
    failed = []
    start = time.perf_counter()
    for seed in SEEDS:
        print(f"\n===== seed {seed} =====", flush=True)
        cmd = [sys.executable, str(SCRIPT), "--seed", str(seed), "--pop-impl", *POP_IMPLS]
        if subprocess.run(cmd).returncode != 0:
            failed.append(seed)
    print(f"\nConcluido em {(time.perf_counter() - start) / 60:.1f} min")
    if failed:
        print(f"Seeds com falha: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
