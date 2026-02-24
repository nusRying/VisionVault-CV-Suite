import argparse
import json
from pathlib import Path
from typing import Dict, List


ROOT = Path(__file__).resolve().parents[1]

EVENT_BY_GESTURE: Dict[str, str] = {
    "peace_color": "color_cycle",
    "two_finger_undo": "undo",
    "open_palm_clear": "clear_canvas",
    "three_finger_tool": "tool_cycle",
    "pinch_toggle": "pen_toggle",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build gesture regression manifest from recorded clips.")
    parser.add_argument("--clips_dir", type=str, default=str(ROOT / "sample_data" / "gestures" / "clips"))
    parser.add_argument("--output", type=str, default=str(ROOT / "sample_data" / "gestures" / "manifest.json"))
    parser.add_argument(
        "--max_events",
        type=int,
        default=3,
        help="Optional upper bound per target event per clip (<=0 disables max bound).",
    )
    parser.add_argument(
        "--include_negative_nohand",
        action="store_true",
        help="Include sample_data/gestures/no_hand_motion.mp4 no-false-positive check if file exists.",
    )
    return parser.parse_args()


def _to_repo_relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except Exception:
        return str(path.resolve()).replace("\\", "/")


def main(args: argparse.Namespace) -> int:
    clips_dir = Path(args.clips_dir)
    output = Path(args.output)
    tests: List[Dict[str, object]] = []
    missing_groups: List[str] = []

    for gesture, event_name in EVENT_BY_GESTURE.items():
        gdir = clips_dir / gesture
        videos = sorted(gdir.glob("*.mp4"))
        if not videos:
            missing_groups.append(gesture)
            continue
        for idx, video in enumerate(videos, start=1):
            expect: Dict[str, object] = {event_name: {"min": 1}}
            if int(args.max_events) > 0:
                expect[event_name] = {"min": 1, "max": int(args.max_events)}
            tests.append(
                {
                    "name": f"{gesture}-{idx:02d}",
                    "video": _to_repo_relative(video),
                    "expect": expect,
                }
            )

    if args.include_negative_nohand:
        nohand = ROOT / "sample_data" / "gestures" / "no_hand_motion.mp4"
        if nohand.exists():
            tests.append(
                {
                    "name": "no-hand-no-false-positives",
                    "video": _to_repo_relative(nohand),
                    "expect": {
                        "pen_toggle": {"max": 0},
                        "color_cycle": {"max": 0},
                        "undo": {"max": 0},
                        "tool_cycle": {"max": 0},
                        "clear_canvas": {"max": 0},
                    },
                }
            )

    if not tests:
        print(f"No clips found under: {clips_dir}")
        print("Expected per-gesture folders:")
        for gesture in EVENT_BY_GESTURE.keys():
            print(f"- {clips_dir / gesture}")
        return 1

    payload = {"tests": tests}
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Manifest written: {output}")
    print(f"Test count: {len(tests)}")
    if missing_groups:
        print("Missing gesture groups (no clips found):")
        for g in missing_groups:
            print(f"- {g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(parse_args()))
