"""Runs ``optimize_pop_matrix.py`` (grid, windows from 0 to 365 days) for
several seeds. Each seed is a separate process; if one fails, the others
keep going and the failures are listed at the end.

Extra arguments are forwarded to ``optimize_pop_matrix.py``.

Examples:
    python optimize_pop_matrix_seeds.py
    python optimize_pop_matrix_seeds.py --exclude-target-from-blacklist
"""

import subprocess
import sys
import time
from pathlib import Path

SEEDS = [0, 21, 42, 63, 84]
ARGS = ["--sampler", "grid", "--window-max-days", "365"]
SCRIPT = Path(__file__).resolve().parent / "optimize_pop_matrix.py"


def main() -> None:
    failed = []
    start = time.perf_counter()
    for seed in SEEDS:
        print(f"\n===== seed {seed} =====", flush=True)
        cmd = [sys.executable, str(SCRIPT), *ARGS, *sys.argv[1:], "--seed", str(seed)]
        if subprocess.run(cmd, cwd=SCRIPT.parent).returncode != 0:
            failed.append(seed)
    print(f"\nConcluido em {(time.perf_counter() - start) / 60:.1f} min")
    if failed:
        print(f"Seeds com falha: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
