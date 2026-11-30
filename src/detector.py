"""Thin Ultralytics YOLO adapter returning framework-independent detections."""

from pathlib import Path
from typing import Any


class YOLODetector:
    """Load a YOLO model and return boxes, class names, and confidence scores."""

    def __init__(self, weights: str | Path, device: str | None = None) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Ultralytics is required for detection. Install requirements.txt."
            ) from exc

        weights_path = Path(weights)
        if not weights_path.is_file():
            raise FileNotFoundError(f"YOLO weights not found: {weights_path}")
        self.model = YOLO(str(weights_path))
        self.device = device

    def predict(
        self,
        source: Any,
        confidence: float = 0.25,
        image_size: int = 640,
    ) -> list[dict[str, Any]]:
        """Return detections with xyxy pixel coordinates and named classes."""
        results = self.model.predict(
            source=source,
            conf=confidence,
            imgsz=image_size,
            device=self.device,
            verbose=False,
        )
        detections: list[dict[str, Any]] = []
        for result in results:
            if result.boxes is None:
                continue
            names = result.names
            for box in result.boxes:
                class_id = int(box.cls.item())
                detections.append(
                    {
                        "xyxy": [float(value) for value in box.xyxy[0].tolist()],
                        "class_id": class_id,
                        "class_name": str(names[class_id]),
                        "confidence": float(box.conf.item()),
                    }
                )
        return detections
