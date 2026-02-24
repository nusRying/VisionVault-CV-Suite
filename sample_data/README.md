# Sample Data

Deterministic assets used by smoke checks, demos, and CI regression gates.

## Contents

- `camera_estimation/images/img1.png`, `img2.png`: synthetic image pair for feature matching
- `camera_estimation/calibration_images/*.png`: synthetic checkerboard sequence (9x6 internal corners)
- `optic_disc/sample_fundus.png`: synthetic retinal-like image
- `optic_disc/sample_mask.png`: matching segmentation mask
- `gestures/no_hand_motion.mp4`: deterministic non-hand clip
- `gestures/manifest_ci.json`: CI regression manifest
- `gestures/manifest.json`: local editable manifest
- `metadata.json`: generation metadata

## Generate

```bash
python scripts/create_sample_data.py
```

## Verify

```bash
python scripts/create_sample_data.py --check
python scripts/smoke_checks.py
python scripts/gesture_regression.py --manifest sample_data/gestures/manifest_ci.json --report exports/gesture_regression_ci_report.json
```
