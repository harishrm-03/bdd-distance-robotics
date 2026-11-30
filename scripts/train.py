"""Fine-tune an Ultralytics YOLO model on a BDD100K dataset YAML."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="Ultralytics dataset YAML")
    parser.add_argument("--weights", default="yolo11n.pt", help="Initial weights")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=None, help="For example: 0, cpu")
    parser.add_argument("--project", default="runs/bdd-distance")
    parser.add_argument("--name", default="train")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.is_file():
        parser.error(f"Dataset YAML not found: {data_path}")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Install project dependencies before training.") from exc

    model = YOLO(args.weights)
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
