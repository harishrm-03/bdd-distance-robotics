"""Measure model inference throughput on a directory of images."""

import argparse
import time
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.detector import YOLODetector

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--device", default="cpu", help="For example: cpu, 0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()
    if not args.images.is_dir():
        parser.error(f"Image directory not found: {args.images}")
    images = sorted(
        path for path in args.images.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        parser.error(f"No supported images found in {args.images}.")

    detector = YOLODetector(args.weights, device=args.device)
    for path in images[: max(0, args.warmup)]:
        detector.predict(str(path), image_size=args.imgsz)

    try:
        import torch
    except ImportError:
        torch = None

    started = time.perf_counter()
    for path in images:
        detector.predict(str(path), image_size=args.imgsz)
        if torch is not None and str(args.device).isdigit() and torch.cuda.is_available():
            torch.cuda.synchronize(int(args.device))
    elapsed = time.perf_counter() - started
    print(f"Images: {len(images)}")
    print(f"Elapsed: {elapsed:.3f} s")
    print(f"Throughput: {len(images) / elapsed:.2f} FPS")
    print(f"Device: {args.device}")


if __name__ == "__main__":
    main()
