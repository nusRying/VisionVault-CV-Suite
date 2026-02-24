# Gesture Regression Samples

This folder stores recorded clips and manifest files for Next-Gen gesture regression.

## Gesture Groups

- `peace_color`
- `two_finger_undo`
- `open_palm_clear`
- `three_finger_tool`
- `pinch_toggle`

## Local Workflow

1. Record clips:

```bash
python scripts/record_gesture_clips.py --camera_index 0 --clips_per_gesture 5 --seconds 3.5
```

2. Build manifest from clips:

```bash
python scripts/build_gesture_manifest.py --include_negative_nohand
```

3. Run baseline regression:

```bash
python scripts/gesture_regression.py --manifest sample_data/gestures/manifest.json --report exports/gesture_regression_report.json
```

4. Run ONNX-assisted regression:

```bash
python scripts/gesture_regression.py --manifest sample_data/gestures/manifest.json --onnx_gesture_model exports/gesture_head.onnx --report exports/gesture_regression_onnx_report.json
```

## CI Workflow

```bash
python scripts/gesture_regression.py --manifest sample_data/gestures/manifest_ci.json --report exports/gesture_regression_ci_report.json
```

## Files

- `manifest.example.json`: editable template with all gesture event types
- `manifest_ci.json`: deterministic no-false-positive manifest
- `manifest.json`: local working manifest (generated from clips)
- `no_hand_motion.mp4`: deterministic non-hand clip for CI checks
