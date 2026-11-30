"""Export an Ultralytics model as an INT8 ONNX model."""

from pathlib import Path


def quantize_yolo(
    weights: str | Path, data_yaml: str | Path, image_size: int = 640
) -> Path:
    """Run Ultralytics INT8 ONNX export; calibration data is required."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError(
            "Ultralytics is required for quantization. Install requirements.txt."
        ) from exc

    weights_path = Path(weights)
    if not weights_path.is_file():
        raise FileNotFoundError(f"YOLO weights not found: {weights_path}")
    data_path = Path(data_yaml)
    if not data_path.is_file():
        raise FileNotFoundError(f"Calibration dataset YAML not found: {data_path}")
    exported = YOLO(str(weights_path)).export(
        format="onnx",
        int8=True,
        data=str(data_path),
        imgsz=image_size,
    )
    return Path(exported)
