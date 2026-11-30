"""Download the YOLO11n checkpoint and report its size and SHA256."""

import hashlib
import os
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_PATH = PROJECT_ROOT / "weights" / "yolo11n.pt"
WEIGHTS_URL = (
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    if WEIGHTS_PATH.is_file():
        print(f"Already present; skipped download: {WEIGHTS_PATH}")
    else:
        request = Request(WEIGHTS_URL, headers={"User-Agent": "bdd-distance-robotics"})
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=WEIGHTS_PATH.parent,
                prefix=".yolo11n-",
                suffix=".download",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)
                with urlopen(request, timeout=60) as response:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        temporary_file.write(chunk)
            if temporary_path.stat().st_size == 0:
                raise OSError("The downloaded weights file is empty.")
            os.replace(temporary_path, WEIGHTS_PATH)
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
        print(f"Downloaded: {WEIGHTS_PATH}")

    print(f"Size: {WEIGHTS_PATH.stat().st_size} bytes")
    print(f"SHA256: {sha256_file(WEIGHTS_PATH)}")


if __name__ == "__main__":
    main()
