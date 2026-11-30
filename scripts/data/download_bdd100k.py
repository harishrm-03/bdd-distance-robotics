"""Download the official BDD100K labels and 10k image archives."""

import os
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DOWNLOADS = (
    (
        "https://dl.cv.ethz.ch/bdd100k/data/bdd100k_labels_release.zip",
        "bdd100k_labels_release.zip",
    ),
    (
        "https://dl.cv.ethz.ch/bdd100k/data/bdd100k_images_10k.zip",
        "bdd100k_images_10k.zip",
    ),
)

# TODO: hash to be filled after first verified download.


def download_file(url: str, destination: Path) -> None:
    if destination.is_file():
        print(f"Already present; skipped download: {destination}")
        print(f"Size: {destination.stat().st_size:,} bytes")
        return

    request = Request(url, headers={"User-Agent": "bdd-distance-robotics"})
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".download",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            with urlopen(request, timeout=120) as response:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    temporary_file.write(chunk)

        if temporary_path.stat().st_size == 0:
            raise OSError(f"Downloaded archive is empty: {url}")
        os.replace(temporary_path, destination)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    print(f"Downloaded: {destination}")
    print(f"Size: {destination.stat().st_size:,} bytes")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for url, filename in DOWNLOADS:
        download_file(url, RAW_DIR / filename)


if __name__ == "__main__":
    main()
