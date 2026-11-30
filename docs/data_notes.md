# BDD100K data notes

BDD100K's detection labels do not contain `cone` or `barrier` classes. For
this submission, cones and barriers are handled through the distance module's
real-height configuration, not detector training. Add their real-height
entries before requesting distance estimates; the current example
configuration does not include them.

A `stop sign` is a subset of the broader `traffic sign` class. The demo will
label stop signs as **Stop Sign** in annotations, while the detector is trained
on the broader `traffic_sign` class and does not learn a separate stop-sign
class. The current annotation helper displays the predicted class name; a
specific **Stop Sign** display therefore requires subtype logic or other
metadata and must not be interpreted as a separate detector prediction.

BDD100K's `pedestrian` category is normalized to this repository's `person`
class name. The `traffic sign` category is written as `traffic_sign` to keep
the dataset YAML key simple and consistent with the distance-height config.

The camera intrinsics in `configs/camera_intrinsics.yaml` are assumed values
(`fx = fy = 900` for a 1280x720 image), not calibrated measurements. Distance
accuracy is conditional on this assumption and on the configured object
heights and bounding-box quality.

## How to reproduce

Run these cells in Google Colab from a fresh runtime:

```python
!git clone <repo> && cd bdd-distance-robotics
%cd bdd-distance-robotics
!pip install -r requirements-lock.txt
!python scripts/data/download_bdd100k.py
!python scripts/data/bdd_to_yolo.py
!cat docs/class_distribution.md
```

The conversion step prints the image/label match totals and up to five
unmatched filenames before writing the split dataset. Review
`docs/class_distribution.md` before selecting any training configuration.
