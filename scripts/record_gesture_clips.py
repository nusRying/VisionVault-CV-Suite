import argparse
import os
import time
from pathlib import Path
from typing import List

import cv2


DEFAULT_GESTURES = [
    "peace_color",
    "two_finger_undo",
    "open_palm_clear",
    "three_finger_tool",
    "pinch_toggle",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive webcam recorder for gesture regression clips.")
    parser.add_argument("--camera_index", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="sample_data/gestures/clips",
        help="Output directory root for per-gesture clips.",
    )
    parser.add_argument(
        "--gestures",
        nargs="+",
        default=DEFAULT_GESTURES,
        help="Ordered gesture labels to capture.",
    )
    parser.add_argument("--clips_per_gesture", type=int, default=5, help="Number of clips per gesture.")
    parser.add_argument("--seconds", type=float, default=3.5, help="Clip duration in seconds.")
    parser.add_argument("--fps", type=int, default=30, help="Target output FPS.")
    parser.add_argument("--width", type=int, default=1280, help="Capture width request.")
    parser.add_argument("--height", type=int, default=720, help="Capture height request.")
    return parser.parse_args()


def _open_camera(camera_index: int, width: int, height: int) -> cv2.VideoCapture:
    backend = cv2.CAP_DSHOW if os.name == "nt" else 0
    cap = cv2.VideoCapture(camera_index, backend)
    if width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
    if height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
    return cap


def _overlay_text(frame, lines: List[str], color=(230, 240, 255)):
    y = 28
    for line in lines:
        cv2.putText(frame, line, (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
        y += 28


def _record_single_clip(cap: cv2.VideoCapture, out_path: Path, gesture: str, clip_idx: int, total: int, seconds: float, fps: int) -> bool:
    writer = None
    start_time = None
    frames_written = 0
    countdown_secs = max(seconds, 0.8)

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                return False
            continue

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        preview = frame.copy()

        if writer is None:
            _overlay_text(
                preview,
                [
                    f"Gesture: {gesture} ({clip_idx}/{total})",
                    "Press SPACE to start recording this clip",
                    "Press S to skip this clip, Q or ESC to quit",
                ],
            )
            cv2.imshow("Gesture Clip Recorder", preview)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                out_path.parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
                if not writer.isOpened():
                    print(f"Failed to create writer: {out_path}")
                    return False
                start_time = time.time()
            elif key in (27, ord("q")):
                return False
            elif key in (ord("s"), ord("S")):
                print(f"Skipped: {out_path.name}")
                return True
            continue

        assert writer is not None
        assert start_time is not None
        writer.write(frame)
        frames_written += 1
        elapsed = time.time() - start_time
        remaining = max(0.0, countdown_secs - elapsed)
        _overlay_text(
            preview,
            [
                f"Recording: {gesture} ({clip_idx}/{total})",
                f"Time left: {remaining:0.1f}s",
                "Hold only the target gesture clearly in frame",
            ],
            color=(120, 255, 160),
        )
        cv2.circle(preview, (w - 28, 28), 10, (0, 0, 255), -1)
        cv2.imshow("Gesture Clip Recorder", preview)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            writer.release()
            return False
        if elapsed >= countdown_secs:
            writer.release()
            print(f"Saved: {out_path} ({frames_written} frames)")
            return True


def main(args: argparse.Namespace) -> int:
    cap = _open_camera(args.camera_index, args.width, args.height)
    if not cap.isOpened():
        print(f"Could not open webcam index {args.camera_index}.")
        return 1

    output_dir = Path(args.output_dir)
    gestures = [g.strip() for g in args.gestures if g and g.strip()]
    if not gestures:
        print("No gestures requested.")
        return 2

    print("=" * 72)
    print("Gesture Clip Recorder")
    print("=" * 72)
    print(f"Camera index: {args.camera_index}")
    print(f"Output root:  {output_dir}")
    print(f"Gestures:     {', '.join(gestures)}")
    print(f"Clips/gesture:{args.clips_per_gesture}")
    print(f"Seconds/clip: {args.seconds:.2f}")
    print()
    print("In preview window:")
    print("- SPACE starts recording the current clip")
    print("- S skips current clip")
    print("- Q or ESC quits")
    print("=" * 72)

    try:
        for gesture in gestures:
            for i in range(1, max(int(args.clips_per_gesture), 1) + 1):
                out_path = output_dir / gesture / f"{gesture}_{i:02d}.mp4"
                ok = _record_single_clip(
                    cap=cap,
                    out_path=out_path,
                    gesture=gesture,
                    clip_idx=i,
                    total=max(int(args.clips_per_gesture), 1),
                    seconds=float(args.seconds),
                    fps=max(int(args.fps), 1),
                )
                if not ok:
                    print("Recording stopped by user.")
                    return 0
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("All requested clips recorded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(parse_args()))
