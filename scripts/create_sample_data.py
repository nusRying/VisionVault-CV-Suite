import argparse
import json
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def make_camera_pair(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    h, w = 480, 640
    base = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.rectangle(base, (40, 40), (220, 180), (255, 0, 0), 2)
    cv2.circle(base, (320, 220), 55, (0, 255, 0), 3)
    cv2.line(base, (120, 320), (520, 360), (0, 0, 255), 4)
    for i in range(14):
        x = 60 + i * 36
        y = 420 - (i % 3) * 22
        cv2.circle(base, (x, y), 4, (255, 255, 255), -1)

    M = cv2.getRotationMatrix2D((w // 2, h // 2), 4.5, 1.02)
    M[:, 2] += np.array([18.0, -10.0], dtype=np.float32)
    transformed = cv2.warpAffine(base, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    cv2.imwrite(str(output_dir / "img1.png"), base)
    cv2.imwrite(str(output_dir / "img2.png"), transformed)


def generate_checkerboard(rows: int, cols: int, square: int = 60) -> np.ndarray:
    board_rows = rows + 1
    board_cols = cols + 1
    img = np.full((board_rows * square, board_cols * square), 255, dtype=np.uint8)
    for r in range(board_rows):
        for c in range(board_cols):
            if (r + c) % 2 == 0:
                y0, x0 = r * square, c * square
                img[y0 : y0 + square, x0 : x0 + square] = 0
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def make_calibration_samples(output_dir: Path, rows: int = 6, cols: int = 9) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    board = generate_checkerboard(rows=rows, cols=cols, square=60)
    h, w = board.shape[:2]
    dst_size = (w + 180, h + 140)
    center_shift = np.array([90, 70], dtype=np.float32)

    rng = np.random.default_rng(42)
    src = np.array(
        [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
        dtype=np.float32,
    )
    for i in range(8):
        jitter = rng.normal(0.0, 16.0, size=(4, 2)).astype(np.float32)
        tilt = np.array([[0, 0], [6, 1], [2, -4], [-4, 3]], dtype=np.float32) * (i + 1) / 8.0
        dst = src + center_shift + jitter + tilt
        H = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(board, H, dst_size, borderValue=(160, 160, 160))
        cv2.imwrite(str(output_dir / f"calib_{i:02d}.png"), warped)


def make_optic_disc_samples(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    h, w = 512, 512
    img = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.circle(img, (w // 2, h // 2), 210, (25, 45, 70), -1)
    cv2.circle(img, (w // 2 + 70, h // 2 - 40), 52, (210, 210, 170), -1)
    cv2.circle(img, (w // 2 + 70, h // 2 - 40), 20, (245, 245, 220), -1)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.circle(mask, (w // 2 + 70, h // 2 - 40), 52, 255, -1)
    cv2.imwrite(str(output_dir / "sample_fundus.png"), img)
    cv2.imwrite(str(output_dir / "sample_mask.png"), mask)


def make_no_hand_gesture_video(output_dir: Path, filename: str = "no_hand_motion.mp4", fps: int = 30, seconds: int = 4) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / filename
    width, height = 640, 480
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create sample video: {path}")

    total_frames = max(int(fps * seconds), 1)
    for i in range(total_frames):
        t = i / max(total_frames - 1, 1)
        frame = np.zeros((height, width, 3), dtype=np.uint8)

        # Background gradient.
        for y in range(height):
            frame[y, :, 0] = np.uint8(20 + (y * 20) / height)
            frame[y, :, 1] = np.uint8(18 + (y * 26) / height)
            frame[y, :, 2] = np.uint8(14 + (y * 14) / height)

        # Deterministic moving shapes (no hand-like content).
        x = int(60 + t * (width - 120))
        y = int(height / 2 + 100 * np.sin(2.0 * np.pi * t))
        cv2.circle(frame, (x, y), 40, (0, 210, 255), -1)
        cv2.rectangle(frame, (width - x - 70, 70), (width - x, 140), (220, 120, 40), -1)
        cv2.line(frame, (20, int(420 - 120 * t)), (620, int(420 - 60 * t)), (80, 190, 255), 3)
        cv2.putText(
            frame,
            "CI NO-HAND REGRESSION CLIP",
            (70, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (240, 240, 240),
            2,
            cv2.LINE_AA,
        )
        writer.write(frame)

    writer.release()
    return path


def write_gesture_manifests(gestures_dir: Path) -> None:
    gestures_dir.mkdir(parents=True, exist_ok=True)

    manifest_ci = {
        "tests": [
            {
                "name": "no-hand-no-false-positives",
                "video": "sample_data/gestures/no_hand_motion.mp4",
                "expect": {
                    "pen_toggle": {"max": 0},
                    "color_cycle": {"max": 0},
                    "undo": {"max": 0},
                    "tool_cycle": {"max": 0},
                    "clear_canvas": {"max": 0},
                },
            }
        ]
    }
    with open(gestures_dir / "manifest_ci.json", "w", encoding="utf-8") as f:
        json.dump(manifest_ci, f, indent=2)

    # Keep a working manifest around for local collection if the user has not created one yet.
    manifest_default_path = gestures_dir / "manifest.json"
    if not manifest_default_path.exists():
        manifest_default = dict(manifest_ci)
        with open(manifest_default_path, "w", encoding="utf-8") as f:
            json.dump(manifest_default, f, indent=2)


def write_metadata(output_dir: Path) -> None:
    metadata = {
        "generated_by": "scripts/create_sample_data.py",
        "camera_estimation": {
            "pair_images": ["camera_estimation/images/img1.png", "camera_estimation/images/img2.png"],
            "calibration_images": "camera_estimation/calibration_images/*.png",
            "checkerboard": "9x6 internal corners",
        },
        "optic_disc": {
            "fundus": "optic_disc/sample_fundus.png",
            "mask": "optic_disc/sample_mask.png",
        },
        "gestures": {
            "ci_clip": "gestures/no_hand_motion.mp4",
            "ci_manifest": "gestures/manifest_ci.json",
            "local_manifest": "gestures/manifest.json",
        },
    }
    with open(output_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create deterministic sample test data.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only check if sample data paths exist; do not generate.",
    )
    return parser.parse_args()


def main(args: argparse.Namespace) -> int:
    sample_dir = ROOT / "sample_data"
    camera_pair_dir = sample_dir / "camera_estimation" / "images"
    calib_dir = sample_dir / "camera_estimation" / "calibration_images"
    optic_dir = sample_dir / "optic_disc"
    gestures_dir = sample_dir / "gestures"

    if args.check:
        required = [
            camera_pair_dir / "img1.png",
            camera_pair_dir / "img2.png",
            optic_dir / "sample_fundus.png",
            optic_dir / "sample_mask.png",
            gestures_dir / "no_hand_motion.mp4",
            gestures_dir / "manifest.json",
            gestures_dir / "manifest_ci.json",
            sample_dir / "metadata.json",
        ]
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            print("Missing sample files:")
            for m in missing:
                print(f"- {m}")
            return 1
        print("Sample data exists.")
        return 0

    make_camera_pair(camera_pair_dir)
    make_calibration_samples(calib_dir, rows=6, cols=9)
    make_optic_disc_samples(optic_dir)
    make_no_hand_gesture_video(gestures_dir)
    write_gesture_manifests(gestures_dir)
    sample_dir.mkdir(parents=True, exist_ok=True)
    write_metadata(sample_dir)
    print(f"Sample data generated in: {sample_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(parse_args()))
