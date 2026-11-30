"""Report class balance for a converted YOLO dataset."""

import sys
from collections import Counter
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_YAML = PROJECT_ROOT / "data" / "processed" / "dataset.yaml"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def load_class_names(dataset: dict[str, Any]) -> list[str]:
    names = dataset.get("names")
    if isinstance(names, list) and all(isinstance(name, str) for name in names):
        return names
    if isinstance(names, dict):
        try:
            ordered_names = [names[index] for index in range(len(names))]
        except KeyError as error:
            raise ValueError("Dataset class names must use contiguous integer IDs.") from error
        if all(isinstance(name, str) for name in ordered_names):
            return ordered_names
    raise ValueError("dataset.yaml must define class names as a list or integer-keyed map.")


def resolve_path(value: Any, root: Path) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError("dataset.yaml split paths must be non-empty strings.")
    path = Path(value)
    return path if path.is_absolute() else root / path


def label_directory(image_directory: Path, split: str) -> Path:
    if len(image_directory.parents) < 2:
        raise ValueError(f"Unexpected image directory layout: {image_directory}")
    return image_directory.parents[1] / "labels" / split


def count_split(
    split: str,
    image_directory: Path,
    class_names: list[str],
) -> tuple[int, Counter[int], Counter[int]]:
    if not image_directory.is_dir():
        raise FileNotFoundError(f"{split} image directory not found: {image_directory}")

    image_paths = sorted(
        (
            path
            for path in image_directory.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ),
        key=lambda path: path.as_posix().casefold(),
    )
    labels_directory = label_directory(image_directory, split)
    if not labels_directory.is_dir():
        raise FileNotFoundError(f"{split} label directory not found: {labels_directory}")

    instance_counts: Counter[int] = Counter()
    image_counts: Counter[int] = Counter()
    for image_path in image_paths:
        label_path = labels_directory / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing label file for {image_path}: {label_path}")
        present_classes: set[int] = set()
        with label_path.open(encoding="utf-8") as label_file:
            for line_number, line in enumerate(label_file, start=1):
                fields = line.split()
                if len(fields) != 5:
                    raise ValueError(
                        f"Expected five YOLO fields at {label_path}:{line_number}."
                    )
                try:
                    class_id = int(fields[0])
                except ValueError as error:
                    raise ValueError(
                        f"Invalid class ID at {label_path}:{line_number}."
                    ) from error
                if class_id < 0 or class_id >= len(class_names):
                    raise ValueError(
                        f"Class ID {class_id} is out of range at "
                        f"{label_path}:{line_number}."
                    )
                instance_counts[class_id] += 1
                present_classes.add(class_id)
        image_counts.update(present_classes)

    print(f"{split}: {len(image_paths)} images")
    print("| Class | Instances | Images | % of split images |")
    print("|---|---:|---:|---:|")
    for class_id, class_name in enumerate(class_names):
        image_percentage = (
            image_counts[class_id] * 100.0 / len(image_paths) if image_paths else 0.0
        )
        print(
            f"| {class_name} | {instance_counts[class_id]} "
            f"| {image_counts[class_id]} | {image_percentage:.2f}% |"
        )
    return len(image_paths), instance_counts, image_counts


def main() -> int:
    if not DATASET_YAML.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {DATASET_YAML}")
    with DATASET_YAML.open(encoding="utf-8") as dataset_file:
        dataset = yaml.safe_load(dataset_file)
    if not isinstance(dataset, dict):
        raise ValueError("dataset.yaml must contain a mapping.")

    root_value = dataset.get("path", str(DATASET_YAML.parent))
    if not isinstance(root_value, str) or not root_value:
        raise ValueError("dataset.yaml 'path' must be a non-empty string.")
    root = Path(root_value)
    if not root.is_absolute():
        root = DATASET_YAML.parent / root
    class_names = load_class_names(dataset)

    results = {}
    for split in ("train", "val"):
        image_directory = resolve_path(dataset.get(split), root)
        results[split] = count_split(split, image_directory, class_names)

    failed = False
    val_instances = results["val"][1]
    for class_id, class_name in enumerate(class_names):
        count = val_instances[class_id]
        if count == 0:
            print(f"FAIL: {class_name} has 0 validation instances.")
            failed = True
        if count < 5:
            print(f"WARN: {class_name} has fewer than 5 validation instances ({count}).")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
