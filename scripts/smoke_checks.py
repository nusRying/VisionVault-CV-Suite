import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def check_exists(path: Path, failures: list[str]) -> None:
    if not path.exists():
        failures.append(f"Missing: {path}")


def main() -> int:
    failures: list[str] = []

    required_paths = [
        ROOT / "dashboard.py",
        ROOT / "Makefile",
        ROOT / "requirements-pinned.txt",
        ROOT / "Hand_Gesture_Recognition" / "main.py",
        ROOT / "Hand_Tracking_Optical_Flow" / "advanced_air_writing.py",
        ROOT / "Hand_Tracking_Optical_Flow" / "nextgen_air_writing.py",
        ROOT / "Hand_Tracking_Optical_Flow" / "airdraw_3d.py",
        ROOT / "Hand_Tracking_Optical_Flow" / "recalibrate_nextgen.py",
        ROOT / "Hand_Tracking_Optical_Flow" / "NEXTGEN_AIR_WRITING_GUIDE.md",
        ROOT / "Camera_Estimation" / "main.py",
        ROOT / "Camera_Estimation" / "calibrate_camera.py",
        ROOT / "scripts" / "export_onnx.py",
        ROOT / "scripts" / "gesture_regression.py",
        ROOT / "scripts" / "record_gesture_clips.py",
        ROOT / "scripts" / "build_gesture_manifest.py",
        ROOT / "scripts" / "recalibrate_profiles.py",
        ROOT / "sample_data" / "README.md",
        ROOT / "sample_data" / "gestures" / "manifest.example.json",
        ROOT / "sample_data" / "gestures" / "manifest.json",
        ROOT / "sample_data" / "gestures" / "manifest_ci.json",
        ROOT / "sample_data" / "gestures" / "no_hand_motion.mp4",
    ]
    for p in required_paths:
        check_exists(p, failures)

    camera_calib_samples = sorted((ROOT / "sample_data" / "camera_estimation" / "calibration_images").glob("*.png"))
    if len(camera_calib_samples) < 3:
        failures.append("Expected at least 3 calibration sample images in sample_data/camera_estimation/calibration_images")

    pair_img_1 = ROOT / "sample_data" / "camera_estimation" / "images" / "img1.png"
    pair_img_2 = ROOT / "sample_data" / "camera_estimation" / "images" / "img2.png"
    check_exists(pair_img_1, failures)
    check_exists(pair_img_2, failures)

    optic_sample = ROOT / "sample_data" / "optic_disc" / "sample_fundus.png"
    optic_mask = ROOT / "sample_data" / "optic_disc" / "sample_mask.png"
    check_exists(optic_sample, failures)
    check_exists(optic_mask, failures)

    meta_path = ROOT / "sample_data" / "metadata.json"
    check_exists(meta_path, failures)
    if meta_path.exists():
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            if "generated_by" not in metadata:
                failures.append("sample_data/metadata.json is missing 'generated_by'")
        except Exception as exc:
            failures.append(f"Could not parse metadata.json: {exc}")

    if failures:
        print("Smoke checks failed:")
        for item in failures:
            print(f"- {item}")
        return 1

    print("Smoke checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
