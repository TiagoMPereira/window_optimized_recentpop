"""Downloads the raw MobileRec files (HuggingFace ``recmeapp/mobilerec``).

Saves the CSVs to ``data/input/`` exactly as published -- no
transformation is done here; column selection happens on the first read
in the preprocessing step (``preprocessing_mobilerec.py``).

Examples:
    python download_mobilerec.py
    python download_mobilerec.py --files interactions
    python download_mobilerec.py --no-skip-existing
"""

import argparse
import sys
import urllib.request
from pathlib import Path


DEFAULT_BASE_URL = "https://huggingface.co/datasets/recmeapp/mobilerec/resolve/main"
DEFAULT_OUTPUT_DIR = Path("data/input")
CHUNK_SIZE = 1024 * 1024
FILES = {
    "interactions": "interactions/mobilerec_final.csv",
    "app_meta": "app_meta/app_meta.csv",
}


def remote_size(url: str) -> int | None:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request) as response:
        size = response.headers.get("Content-Length")
    return int(size) if size else None


def download_file(url: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = output.with_name(output.name + ".part")

    try:
        with urllib.request.urlopen(url) as response, temporary_output.open("wb") as destination:
            total_size = int(response.headers.get("Content-Length", 0))
            downloaded = 0

            while chunk := response.read(CHUNK_SIZE):
                destination.write(chunk)
                downloaded += len(chunk)
                if total_size:
                    percent = downloaded * 100 / total_size
                    print(
                        f"\rDownloaded {downloaded:,} of {total_size:,} bytes ({percent:.1f}%)",
                        end="",
                        file=sys.stderr,
                    )
                else:
                    print(f"\rDownloaded {downloaded:,} bytes", end="", file=sys.stderr)

        if total_size and downloaded != total_size:
            raise OSError(f"Download incompleto: {downloaded:,} de {total_size:,} bytes")

        temporary_output.replace(output)
        print(file=sys.stderr)
        print(f"Saved to {output}")
    except Exception:
        temporary_output.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--files", nargs="+", choices=sorted(FILES), default=list(FILES),
        help="Arquivos a baixar (default: todos)",
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="Base URL do dataset")
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
        help="Diretorio de destino dos arquivos baixados",
    )
    parser.add_argument(
        "--skip-existing", action=argparse.BooleanOptionalAction, default=True,
        help="Nao baixa de novo se o arquivo existe com o mesmo tamanho do remoto (default: ligado)",
    )
    args = parser.parse_args()

    failed = []
    for index, name in enumerate(args.files, start=1):
        remote_path = FILES[name]
        url = f"{args.base_url.rstrip('/')}/{remote_path}"
        output = args.output_dir / Path(remote_path).name
        print(f"[{index}/{len(args.files)}] {name} -> {output}")
        try:
            if args.skip_existing and output.is_file() and output.stat().st_size == remote_size(url):
                print(f"Ja existe com o mesmo tamanho, pulando: {output}")
                continue
            download_file(url, output)
        except (OSError, ValueError) as error:
            failed.append((name, error))
            print(f"Failed to download {name}: {error}", file=sys.stderr)

    if failed:
        parser.exit(1, f"\n{len(failed)} of {len(args.files)} downloads failed.\n")
    print(f"Completed {len(args.files)} downloads.")


if __name__ == "__main__":
    main()
