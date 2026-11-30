"""Draw object class, estimated distance, and confidence on an image."""

from typing import Any, Sequence

import cv2

from src.distance import DistanceEstimator


def annotate(
    image: Any,
    detections: Sequence[dict[str, Any]],
    estimator: DistanceEstimator,
) -> Any:
    """Return a copy of the image with boxes and labels drawn."""
    output = image.copy()
    for detection in detections:
        x1, y1, x2, y2 = (int(round(value)) for value in detection["xyxy"])
        class_name = detection["class_name"]
        distance = estimator.estimate(class_name, detection["xyxy"])
        label = f"{class_name.title()}, {distance:.1f}m"
        if "confidence" in detection:
            label += f" ({detection['confidence']:.2f})"
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 220, 0), 2)
        label_y = max(y1 - 8, 18)
        cv2.putText(
            output,
            label,
            (x1, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )
    return output
