"""Convert the official BDD100K 10k subset to YOLO detection format."""

import hashlib
import json
import math
import shutil
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
IMAGE_ARCHIVE = RAW_DIR / "bdd100k_images_10k.zip"
LABEL_ARCHIVE = RAW_DIR / "bdd100k_labels_release.zip"
SOURCE_IMAGE_DIR = RAW_DIR / "bdd100k" / "images" / "10k"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_IMAGE_DIR = PROCESSED_DIR / "images"
OUTPUT_LABEL_DIR = PROCESSED_DIR / "labels"
DISTRIBUTION_PATH = PROJECT_ROOT / "docs" / "class_distribution.md"

CLASS_NAMES = (
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
    "traffic light",
    "traffic_sign",
)
BDD_CATEGORY_TO_ID = {
    "pedestrian": 0,
    "person": 0,
    "rider": 1,
    "car": 2,
    "truck": 3,
    "bus": 4,
    "train": 5,
    "motor": 6,
    "motorcycle": 6,
    "bike": 7,
    "bicycle": 7,
    "traffic light": 8,
    "traffic sign": 9,
}
IMAGE_SUFFIXES = {".jpg", ".jpeg"}
LABEL_JSON_NAMES = (
    "bdd100k_labels_images_train.json",
    "bdd100k_labels_images_test.json",
)


def extract_10k_images() -> None:
    """Extract only images/10k members into the expected raw-data directory."""
    if not IMAGE_ARCHIVE.is_file():
        raise FileNotFoundError(
            f"Image archive not found: {IMAGE_ARCHIVE}. "
            "Run scripts/data/download_bdd100k.py first."
        )

    SOURCE_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    extracted = 0
    found = 0
    with zipfile.ZipFile(IMAGE_ARCHIVE) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            member_name = member.filename.replace("\\", "/")
            parts = PurePosixPath(member_name).parts
            lowered_parts = tuple(part.casefold() for part in parts)
            try:
                images_index = lowered_parts.index("images")
            except ValueError:
                continue
            if images_index + 1 >= len(parts) or lowered_parts[images_index + 1] != "10k":
                continue
            relative_parts = parts[images_index + 2 :]
            if (
                not relative_parts
                or any(part in {"", ".", ".."} for part in relative_parts)
                or Path(relative_parts[-1]).suffix.lower() not in IMAGE_SUFFIXES
            ):
                continue

            found += 1
            destination = SOURCE_IMAGE_DIR.joinpath(*relative_parts)
            if destination.is_file():
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = destination.with_name(destination.name + ".download")
            try:
                with archive.open(member) as source, temporary_path.open("wb") as target:
                    shutil.copyfileobj(source, target)
                temporary_path.replace(destination)
            finally:
                if temporary_path.exists():
                    temporary_path.unlink()
            extracted += 1

    if found == 0:
        raise ValueError(
            "The image archive contains no .jpg/.jpeg files under an "
            "images/10k/ path."
        )
    print(
        f"Image archive extraction: {extracted} new files; "
        f"{found - extracted} already present."
    )


def label_member_names(archive: zipfile.ZipFile) -> dict[str, str]:
    found: dict[str, str] = {}
    expected = {name.casefold() for name in LABEL_JSON_NAMES}
    for member_name in archive.namelist():
        basename = PurePosixPath(member_name.replace("\\", "/")).name
        key = basename.casefold()
        if key in expected:
            if key in found:
                raise ValueError(f"Duplicate label JSON in archive: {basename}")
            found[key] = member_name

    missing = expected.difference(found)
    if missing:
        raise FileNotFoundError(
            "Labels archive is missing required JSON files: "
            + ", ".join(sorted(missing))
        )
    return found


def filename_key(filename: str) -> str:
    return PurePosixPath(filename.replace("\\", "/")).name.casefold()


def load_labels_by_filename() -> dict[str, list[dict[str, Any]]]:
    if not LABEL_ARCHIVE.is_file():
        raise FileNotFoundError(
            f"Labels archive not found: {LABEL_ARCHIVE}. "
            "Run scripts/data/download_bdd100k.py first."
        )

    labels_by_filename: dict[str, list[dict[str, Any]]] = {}
    with zipfile.ZipFile(LABEL_ARCHIVE) as archive:
        members = label_member_names(archive)
        for json_name in LABEL_JSON_NAMES:
            member_name = members[json_name.casefold()]
            with archive.open(member_name) as file:
                records = json.load(file)
            if not isinstance(records, list):
                raise ValueError(f"Expected a JSON list in {member_name}.")
            for record in records:
                if not isinstance(record, dict) or not isinstance(record.get("name"), str):
                    raise ValueError(f"Invalid image record in {member_name}.")
                key = filename_key(record["name"])
                if key in labels_by_filename:
                    raise ValueError(
                        f"Duplicate filename across label JSON files: {record['name']}"
                    )
                labels = record.get("labels") or []
                if not isinstance(labels, list):
                    raise ValueError(f"Expected labels to be a list for {record['name']}.")
                labels_by_filename[key] = labels
    return labels_by_filename


def image_label_lines(
    labels: list[dict[str, Any]], image_width: int, image_height: int
) -> tuple[list[str], Counter[int], int]:
    lines = []
    class_instances: Counter[int] = Counter()
    ignored = 0
    for label in labels:
        if not isinstance(label, dict):
            ignored += 1
            continue
        category = label.get("category")
        if not isinstance(category, str):
            ignored += 1
            continue
        class_id = BDD_CATEGORY_TO_ID.get(category.strip().casefold())
        box = label.get("box2d")
        if class_id is None or not isinstance(box, dict):
            ignored += 1
            continue
        try:
            x1, y1, x2, y2 = (
                float(box[key]) for key in ("x1", "y1", "x2", "y2")
            )
        except (KeyError, TypeError, ValueError):
            ignored += 1
            continue
        if not all(math.isfinite(value) for value in (x1, y1, x2, y2)):
            ignored += 1
            continue

        x1 = min(max(x1, 0.0), float(image_width))
        x2 = min(max(x2, 0.0), float(image_width))
        y1 = min(max(y1, 0.0), float(image_height))
        y2 = min(max(y2, 0.0), float(image_height))
        box_width = x2 - x1
        box_height = y2 - y1
        if box_width <= 0 or box_height <= 0:
            ignored += 1
            continue

        center_x = (x1 + x2) / (2.0 * image_width)
        center_y = (y1 + y2) / (2.0 * image_height)
        normalized_width = box_width / image_width
        normalized_height = box_height / image_height
        lines.append(
            f"{class_id} {center_x:.6f} {center_y:.6f} "
            f"{normalized_width:.6f} {normalized_height:.6f}"
        )
        class_instances[class_id] += 1
    return lines, class_instances, ignored


def split_by_class_hash(
    records: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    total_instances: Counter[int] = Counter()
    total_images: Counter[int] = Counter()
    for record in records:
        for class_id, instance_count in record["class_instances"].items():
            total_instances[class_id] += instance_count
            total_images[class_id] += 1

    unsplittable = [
        CLASS_NAMES[class_id]
        for class_id in sorted(total_instances)
        if total_images[class_id] < 2
    ]
    if unsplittable:
        raise ValueError(
            "Cannot place every present class in both splits; these classes "
            "occur in fewer than two images: " + ", ".join(unsplittable)
        )

    val_instance_targets = {
        class_id: max(1, math.ceil(instance_count * 0.2))
        for class_id, instance_count in total_instances.items()
    }
    val_instances: Counter[int] = Counter()
    val_images: Counter[int] = Counter()
    selected: set[str] = set()

    def stable_hash(record: dict[str, Any]) -> bytes:
        return hashlib.sha256(
            record["filename"].casefold().encode("utf-8")
        ).digest()

    ordered = sorted(
        records,
        key=lambda record: (
            min(
                (
                    total_instances[class_id],
                    total_images[class_id],
                    class_id,
                )
                for class_id in record["class_instances"]
            ),
            stable_hash(record),
            record["filename"].casefold(),
        ),
    )
    hash_ordered = sorted(
        records,
        key=lambda record: (stable_hash(record), record["filename"].casefold()),
    )

    def can_add_to_val(record: dict[str, Any]) -> bool:
        for class_id, instance_count in record["class_instances"].items():
            if total_instances[class_id] - val_instances[class_id] - instance_count < 1:
                return False
            if total_images[class_id] - val_images[class_id] - 1 < 1:
                return False
        return True

    while any(
        val_instances[class_id] < target
        for class_id, target in val_instance_targets.items()
    ):
        unmet_classes = [
            class_id
            for class_id, target in val_instance_targets.items()
            if val_instances[class_id] < target
        ]
        rarest_unmet = min(
            unmet_classes,
            key=lambda class_id: (
                total_instances[class_id],
                total_images[class_id],
                class_id,
            ),
        )
        candidate = next(
            (
                record
                for record in ordered
                if record["filename"].casefold() not in selected
                and record["class_instances"].get(rarest_unmet, 0) > 0
                and can_add_to_val(record)
            ),
            None,
        )
        if candidate is None:
            class_name = CLASS_NAMES[rarest_unmet]
            raise ValueError(
                f"Cannot meet the validation quota for {class_name} "
                "while keeping every class represented in training."
            )
        selected.add(candidate["filename"].casefold())
        for class_id, instance_count in candidate["class_instances"].items():
            val_instances[class_id] += instance_count
            val_images[class_id] += 1

    target_val_images = max(1, math.ceil(len(records) * 0.2))
    target_val_images = min(target_val_images, len(records) - 1)
    for candidate in hash_ordered:
        if len(selected) >= target_val_images:
            break
        if (
            candidate["filename"].casefold() not in selected
            and can_add_to_val(candidate)
        ):
            selected.add(candidate["filename"].casefold())
            for class_id, instance_count in candidate["class_instances"].items():
                val_instances[class_id] += instance_count
                val_images[class_id] += 1

    val_records = [
        record for record in records if record["filename"].casefold() in selected
    ]
    train_records = [
        record for record in records if record["filename"].casefold() not in selected
    ]
    if not val_records or not train_records:
        raise ValueError("Class-stratified split must contain train and val images.")
    return {"train": train_records, "val": val_records}


def print_split_class_counts(
    splits: dict[str, list[dict[str, Any]]],
) -> None:
    totals = {
        split: Counter(
            {
                class_id: sum(
                    record["class_instances"].get(class_id, 0)
                    for record in records
                )
                for class_id in range(len(CLASS_NAMES))
            }
        )
        for split, records in splits.items()
    }
    print("Per-class split verification (instances):")
    for class_id, class_name in enumerate(CLASS_NAMES):
        print(
            f"  {class_name}: train={totals['train'][class_id]}, "
            f"val={totals['val'][class_id]}"
        )


def write_dataset_yaml() -> None:
    processed_root = PROCESSED_DIR.resolve()
    dataset = {
        "path": processed_root.as_posix(),
        "train": (OUTPUT_IMAGE_DIR / "train").resolve().as_posix(),
        "val": (OUTPUT_IMAGE_DIR / "val").resolve().as_posix(),
        "names": list(CLASS_NAMES),
    }
    (PROCESSED_DIR / "dataset.yaml").write_text(
        yaml.safe_dump(dataset, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def write_distribution(
    splits: dict[str, list[dict[str, Any]]],
    matched_count: int,
    unmatched_names: list[str],
    empty_count: int,
    ignored_count: int,
) -> None:
    counts = {
        split: {
            class_id: {"instances": 0, "images": 0}
            for class_id in range(len(CLASS_NAMES))
        }
        for split in ("train", "val")
    }
    for split, records in splits.items():
        for record in records:
            for class_id, instance_count in record["class_instances"].items():
                counts[split][class_id]["instances"] += instance_count
                counts[split][class_id]["images"] += 1

    lines = [
        "# BDD100K 10k class distribution",
        "",
        "Generated from the matched images with at least one retained detection.",
        "The split prioritizes rare classes for validation, then uses a "
        "filename SHA256 hash for remaining image assignments.",
        "",
        f"- Matched images: {matched_count}",
        f"- Unmatched images: {len(unmatched_names)}",
        f"- Matched images dropped with no retained detections: {empty_count}",
        f"- Ignored annotations (unsupported class or invalid box): {ignored_count}",
        f"- Train images: {len(splits['train'])}",
        f"- Validation images: {len(splits['val'])}",
        "",
        "| Class | Train instances | Train images | Val instances | Val images |",
        "|---|---:|---:|---:|---:|",
    ]
    for class_id, class_name in enumerate(CLASS_NAMES):
        lines.append(
            f"| {class_name} "
            f"| {counts['train'][class_id]['instances']} "
            f"| {counts['train'][class_id]['images']} "
            f"| {counts['val'][class_id]['instances']} "
            f"| {counts['val'][class_id]['images']} |"
        )
    lines.append("")
    DISTRIBUTION_PATH.parent.mkdir(parents=True, exist_ok=True)
    DISTRIBUTION_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    extract_10k_images()
    labels_by_filename = load_labels_by_filename()
    image_paths = sorted(
        (
            path
            for path in SOURCE_IMAGE_DIR.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        ),
        key=lambda path: path.name.casefold(),
    )
    if not image_paths:
        raise FileNotFoundError(f"No .jpg/.jpeg images found under {SOURCE_IMAGE_DIR}.")

    matched: list[tuple[Path, list[dict[str, Any]]]] = []
    unmatched_names = []
    for image_path in image_paths:
        labels = labels_by_filename.get(filename_key(image_path.name))
        if labels is None:
            unmatched_names.append(image_path.name)
        else:
            matched.append((image_path, labels))

    print(
        f"Image-label match report: {len(matched)} matched, "
        f"{len(unmatched_names)} unmatched, {len(image_paths)} images scanned."
    )
    examples = unmatched_names[:5]
    print(
        "Unmatched examples: "
        + (", ".join(examples) if examples else "(none)")
    )

    records = []
    ignored_count = 0
    empty_count = 0
    output_names: set[str] = set()
    for image_path, labels in matched:
        output_name = f"{image_path.stem}.jpg"
        with Image.open(image_path) as image:
            image_width, image_height = image.size
        if image_width <= 0 or image_height <= 0:
            raise ValueError(f"Invalid image dimensions: {image_path}")
        yolo_lines, class_instances, ignored = image_label_lines(
            labels, image_width, image_height
        )
        ignored_count += ignored
        if not yolo_lines:
            empty_count += 1
            continue
        output_key = output_name.casefold()
        if output_key in output_names:
            raise ValueError(f"Duplicate output image filename: {output_name}")
        output_names.add(output_key)
        records.append(
            {
                "filename": image_path.name,
                "source": image_path,
                "output_name": output_name,
                "lines": yolo_lines,
                "class_instances": class_instances,
            }
        )

    if not records:
        raise ValueError("No matched images contain a valid detection to export.")

    splits = split_by_class_hash(records)
    print_split_class_counts(splits)
    for split, split_records in splits.items():
        image_dir = OUTPUT_IMAGE_DIR / split
        label_dir = OUTPUT_LABEL_DIR / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for record in split_records:
            shutil.copyfile(record["source"], image_dir / record["output_name"])
            label_path = label_dir / f"{Path(record['output_name']).stem}.txt"
            label_path.write_text(
                "\n".join(record["lines"]) + "\n",
                encoding="utf-8",
            )

    write_dataset_yaml()
    write_distribution(
        splits,
        matched_count=len(matched),
        unmatched_names=unmatched_names,
        empty_count=empty_count,
        ignored_count=ignored_count,
    )
    print(f"Dataset YAML: {PROCESSED_DIR / 'dataset.yaml'}")
    print(f"Class distribution: {DISTRIBUTION_PATH}")
    print(
        f"Retained images: {len(records)} "
        f"(train={len(splits['train'])}, val={len(splits['val'])}); "
        f"dropped empty={empty_count}; ignored annotations={ignored_count}."
    )


if __name__ == "__main__":
    main()
