"""Pinhole-camera distance estimates from known object heights."""

from pathlib import Path
from typing import Mapping, Sequence

import yaml


class DistanceEstimator:
    """Estimate range using distance = real_height * fy / bbox_pixel_height."""

    def __init__(
        self,
        intrinsics_path: str | Path,
        object_heights_path: str | Path,
    ) -> None:
        with Path(intrinsics_path).open(encoding="utf-8") as file:
            intrinsics = yaml.safe_load(file)
        with Path(object_heights_path).open(encoding="utf-8") as file:
            heights = yaml.safe_load(file)

        required = ("image_width", "image_height", "fx", "fy", "cx", "cy")
        missing = [key for key in required if key not in intrinsics]
        if missing:
            raise ValueError(f"Camera config is missing keys: {', '.join(missing)}")
        if float(intrinsics["fy"]) <= 0:
            raise ValueError("Camera focal length fy must be positive.")
        if not isinstance(heights, Mapping) or not heights:
            raise ValueError("Object-height config must be a non-empty mapping.")

        self.intrinsics = {key: float(intrinsics[key]) for key in required}
        self.object_heights = {str(key): float(value) for key, value in heights.items()}
        if any(value <= 0 for value in self.object_heights.values()):
            raise ValueError("All configured object heights must be positive.")

    def estimate(
        self, class_name: str, bbox_xyxy: Sequence[float]
    ) -> float:
        """Estimate distance in metres from a class name and [x1, y1, x2, y2]."""
        if len(bbox_xyxy) != 4:
            raise ValueError("A bounding box must contain [x1, y1, x2, y2].")
        pixel_height = float(bbox_xyxy[3]) - float(bbox_xyxy[1])
        if pixel_height <= 0:
            raise ValueError("Bounding-box height must be positive.")
        try:
            real_height = self.object_heights[class_name]
        except KeyError as exc:
            raise KeyError(
                f"No real-world height configured for class {class_name!r}."
            ) from exc
        return real_height * self.intrinsics["fy"] / pixel_height
