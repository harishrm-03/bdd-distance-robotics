"""Evaluate detection mAP and optional measured-distance error."""

import argparse
import csv
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.distance import DistanceEstimator


def distance_metrics(csv_path: Path, estimator: DistanceEstimator) -> dict[str, float]:
    """Compute range error from CSV rows containing boxes and measured ranges."""
    errors = []
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"class_name", "x1", "y1", "x2", "y2", "distance_m"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Distance CSV is missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            bbox = [float(row[key]) for key in ("x1", "y1", "x2", "y2")]
            measured = float(row["distance_m"])
            errors.append(estimator.estimate(row["class_name"], bbox) - measured)
    if not errors:
        raise ValueError(f"No distance samples found in {csv_path}.")
    return {
        "samples": float(len(errors)),
        "mae_m": sum(abs(error) for error in errors) / len(errors),
        "rmse_m": math.sqrt(sum(error * error for error in errors) / len(errors)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", help="Ultralytics dataset YAML for mAP")
    parser.add_argument("--distance-csv", type=Path, help="Measured-distance samples")
    parser.add_argument("--intrinsics", type=Path, default=PROJECT_ROOT / "configs" / "camera_intrinsics.yaml")
    parser.add_argument("--heights", type=Path, default=PROJECT_ROOT / "configs" / "object_heights.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    if not args.data and not args.distance_csv:
        parser.error("Provide --data, --distance-csv, or both.")

    if args.data:
        data_path = Path(args.data)
        if not data_path.is_file():
            parser.error(f"Dataset YAML not found: {data_path}")
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise SystemExit("Install project dependencies before evaluation.") from exc
        result = YOLO(args.weights).val(
            data=str(data_path), imgsz=args.imgsz, device=args.device
        )
        print(f"mAP50-95: {result.box.map:.4f}")
        print(f"mAP50:    {result.box.map50:.4f}")

    if args.distance_csv:
        metrics = distance_metrics(
            args.distance_csv, DistanceEstimator(args.intrinsics, args.heights)
        )
        print(f"Distance samples: {int(metrics['samples'])}")
        print(f"Distance MAE:     {metrics['mae_m']:.3f} m")
        print(f"Distance RMSE:    {metrics['rmse_m']:.3f} m")


if __name__ == "__main__":
    main()
