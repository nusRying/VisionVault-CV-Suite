import argparse
import subprocess
import sys
from pathlib import Path
from typing import List, Tuple


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run next-gen recalibration for multiple camera/profile pairs.")
    parser.add_argument(
        "--pairs",
        nargs="+",
        required=True,
        help="Space-separated camera/profile pairs in form CAM_INDEX:PROFILE (e.g., 0:desk_cam 1:overhead).",
    )
    return parser.parse_args()


def _parse_pair(raw: str) -> Tuple[int, str]:
    text = str(raw).strip()
    if ":" not in text:
        raise ValueError(f"Invalid pair '{raw}'. Expected CAM_INDEX:PROFILE")
    cam_txt, profile = text.split(":", 1)
    cam = int(cam_txt.strip())
    profile = profile.strip()
    if not profile:
        raise ValueError(f"Invalid pair '{raw}'. Profile name is empty.")
    return cam, profile


def _run_one(camera_index: int, profile: str) -> int:
    cmd = [
        sys.executable,
        str(ROOT / "Hand_Tracking_Optical_Flow" / "recalibrate_nextgen.py"),
        "--camera_index",
        str(camera_index),
        "--profile",
        profile,
    ]
    print(f"\n=== Recalibrating camera={camera_index}, profile={profile} ===")
    completed = subprocess.run(cmd, cwd=str(ROOT), check=False)
    return int(completed.returncode)


def main(args: argparse.Namespace) -> int:
    pairs: List[Tuple[int, str]] = []
    for raw in args.pairs:
        try:
            pairs.append(_parse_pair(raw))
        except Exception as exc:
            print(str(exc))
            return 2

    failed: List[str] = []
    for cam, profile in pairs:
        rc = _run_one(cam, profile)
        if rc != 0:
            failed.append(f"{cam}:{profile} (rc={rc})")

    if failed:
        print("\nSome recalibrations failed:")
        for item in failed:
            print(f"- {item}")
        return 1

    print("\nAll requested camera profiles were recalibrated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(parse_args()))
