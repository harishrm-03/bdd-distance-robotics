"""Run dependency, import, distance-estimation, and CPU-inference smoke tests."""

import importlib
import importlib.metadata
import math
import pkgutil
import platform
import sys
import tempfile
import time
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_PATH = PROJECT_ROOT / "weights" / "yolo11n.pt"
sys.path.insert(0, str(PROJECT_ROOT))


def reason_for(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


def check_versions() -> bool:
    print(f"Python: {platform.python_version()}")
    packages = ("torch", "torchvision", "ultralytics")
    errors = []
    for package in packages:
        try:
            version = importlib.metadata.version(package)
            print(f"{package}: {version}")
        except importlib.metadata.PackageNotFoundError as error:
            print(f"{package}: unavailable")
            errors.append(f"{package}: {reason_for(error)}")
    if errors:
        print(f"FAIL versions: {'; '.join(errors)}")
        return False
    print("PASS versions")
    return True


def check_imports() -> bool:
    try:
        package = importlib.import_module("src")
        module_names = sorted(
            module.name
            for module in pkgutil.walk_packages(
                package.__path__, prefix=f"{package.__name__}."
            )
        )
        for module_name in module_names:
            importlib.import_module(module_name)
    except Exception as error:
        print(f"FAIL imports: {reason_for(error)}")
        return False
    print(f"Imported {len(module_names)} modules under src/")
    print("PASS imports")
    return True


def check_distance() -> bool:
    try:
        import yaml

        from src.distance import DistanceEstimator

        with tempfile.TemporaryDirectory() as temporary_directory:
            temporary_path = Path(temporary_directory)
            intrinsics_path = temporary_path / "camera_intrinsics.yaml"
            heights_path = temporary_path / "object_heights.yaml"
            intrinsics_path.write_text(
                yaml.safe_dump(
                    {
                        "image_width": 1280,
                        "image_height": 720,
                        "fx": 900.0,
                        "fy": 900.0,
                        "cx": 640.0,
                        "cy": 360.0,
                    }
                ),
                encoding="utf-8",
            )
            heights_path.write_text(
                yaml.safe_dump({"car": 1.5}),
                encoding="utf-8",
            )
            estimator = DistanceEstimator(intrinsics_path, heights_path)
            cases = (
                ([0, 0, 100, 100], 13.50),
                ([0, 0, 100, 200], 6.75),
            )
            for bbox, expected in cases:
                actual = estimator.estimate("car", bbox)
                if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=0.01):
                    raise AssertionError(
                        f"bbox height {bbox[3] - bbox[1]}: "
                        f"expected {expected:.2f} m, got {actual:.4f} m"
                    )
    except Exception as error:
        print(f"FAIL distance: {reason_for(error)}")
        return False
    print("PASS distance")
    return True


def check_inference() -> bool:
    started = None
    try:
        import numpy as np

        from src.detector import YOLODetector

        detector = YOLODetector(WEIGHTS_PATH, device="cpu")
        image = np.zeros((640, 640, 3), dtype=np.uint8)
        started = time.perf_counter()
        detections = detector.predict(image, image_size=640)
        elapsed = time.perf_counter() - started
        print(f"Boxes: {len(detections)}")
        print(f"Inference time: {elapsed:.3f} s")
    except Exception as error:
        if started is not None:
            elapsed = time.perf_counter() - started
            print(f"Inference time before failure: {elapsed:.3f} s")
        print(f"FAIL inference: {reason_for(error)}")
        return False
    print("PASS inference")
    return True


def main() -> int:
    checks = (
        check_versions(),
        check_imports(),
        check_distance(),
        check_inference(),
    )
    return 0 if all(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
