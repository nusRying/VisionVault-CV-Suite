import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hand.nextgen_air_writing import NextGenAirWriter
from hand.optical_flow import _pinch_ratio


def _expect_to_bounds(spec: Any) -> Tuple[int | None, int | None]:
    if isinstance(spec, int):
        return int(spec), int(spec)
    if isinstance(spec, dict):
        lo = spec.get("min")
        hi = spec.get("max")
        lo_i = int(lo) if isinstance(lo, (int, float)) else None
        hi_i = int(hi) if isinstance(hi, (int, float)) else None
        return lo_i, hi_i
    return None, None


def analyze_video(
    video_path: Path,
    profile: str = "default",
    dominant_hand: str = "Right",
    max_frames: int = 0,
    onnx_gesture_model: str = "",
    onnx_min_confidence: float = 0.62,
) -> Dict[str, Any]:
    writer_error: str | None = None
    writer: NextGenAirWriter | None = None
    try:
        writer = NextGenAirWriter(
            camera_index=0,
            dominant_hand=dominant_hand,
            profile_name=profile,
            target_fps=0,
            lightweight_render=True,
            onnx_gesture_model=onnx_gesture_model if onnx_gesture_model else None,
            onnx_min_confidence=onnx_min_confidence,
        )
    except RuntimeError as exc:
        writer_error = str(exc)

    if writer is None:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return {"ok": False, "error": f"Cannot open video: {video_path}", "counts": {}}
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frame_idx += 1
            if max_frames > 0 and frame_idx > max_frames:
                break
        cap.release()
        return {"ok": True, "frames": frame_idx, "counts": {}, "warning": writer_error or "NextGen runtime unavailable"}

    writer.event_log = []
    writer.event_counts = {}
    writer.clear_hold_start = None
    writer.last_clear_time = 0.0
    writer.clear_pose_count = 0

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"ok": False, "error": f"Cannot open video: {video_path}", "counts": {}}

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 1e-3:
        fps = 30.0
    dt = 1.0 / fps
    now = 0.0
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        frame_idx += 1
        now += dt
        if max_frames > 0 and frame_idx > max_frames:
            break

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = writer.hands.process(rgb)

        hand_infos: List[Dict[str, Any]] = []
        open_palm_any = False
        two_finger_any = False

        if results.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                raw_label = f"Hand{idx}"
                if results.multi_handedness and idx < len(results.multi_handedness):
                    try:
                        raw_label = str(results.multi_handedness[idx].classification[0].label)
                    except Exception:
                        pass
                label = raw_label
                if any(str(item.get("label")) == label for item in hand_infos):
                    label = f"{raw_label}_{idx}"

                state = writer._get_hand_state(label)
                state["last_seen"] = now
                state["missing_since"] = None

                lm = hand_landmarks.landmark
                fingers = writer._finger_status(lm)
                open_palm = writer._is_open_palm(fingers)
                peace = writer._is_peace(fingers, lm)
                three = writer._is_three_fingers(fingers)
                two_finger = writer._is_two_finger_undo(fingers, lm)
                tip_to_pip, tip_norm = writer._two_finger_spread_metrics(lm)
                pinch_ratio = _pinch_ratio(lm)
                peace_conf, undo_conf = writer._gesture_confidences(
                    tip_to_pip=tip_to_pip,
                    tip_norm=tip_norm,
                    pinch_ratio=pinch_ratio,
                    is_two_pose=writer._is_two_finger_pose(fingers),
                )
                onnx_peace, onnx_undo, onnx_tool, onnx_clear, _ = writer._onnx_override(
                    fingers=fingers,
                    pinch_ratio=pinch_ratio,
                    tip_to_pip=tip_to_pip,
                    tip_norm=tip_norm,
                    peace_conf=peace_conf,
                    undo_conf=undo_conf,
                    open_palm=open_palm,
                    three=three,
                )
                peace = peace or onnx_peace
                two_finger = two_finger or onnx_undo
                three = three or onnx_tool
                open_palm = open_palm or onnx_clear

                pinch_prev = bool(state.get("pinch_prev", False))
                pinch_now = writer._pinch(pinch_ratio, pinch_prev=pinch_prev)

                open_palm_any = open_palm_any or open_palm
                two_finger_any = two_finger_any or two_finger
                hand_infos.append(
                    {
                        "label": label,
                        "raw_label": raw_label,
                        "state": state,
                        "peace": peace,
                        "three": three,
                        "two_finger": two_finger,
                        "open_palm": open_palm,
                        "pinch_now": pinch_now,
                        "pinch_prev": pinch_prev,
                        "pinch_ratio": pinch_ratio,
                    }
                )

        draw_label = writer._select_draw_label(hand_infos)
        current_labels = [str(info["label"]) for info in hand_infos]
        any_pen_down = any(bool(info["state"].get("pen_down", False)) for info in hand_infos)

        for info in hand_infos:
            label = str(info["label"])
            state = info["state"]
            role = "DRAW" if label == draw_label else "CTRL"
            pinch_now = bool(info["pinch_now"])
            pinch_prev = bool(info["pinch_prev"])
            pinch_ratio = float(info["pinch_ratio"])

            if role == "DRAW":
                toggle_allowed = (now - float(state.get("last_toggle", 0.0))) > 0.25
                if pinch_now and not pinch_prev and toggle_allowed:
                    state["pinch_pending"] = True
                    state["pinch_frames"] = 1
                elif pinch_now:
                    state["pinch_frames"] = int(state.get("pinch_frames", 0)) + 1
                else:
                    state["pinch_pending"] = False
                    state["pinch_frames"] = 0

                if (
                    pinch_now
                    and bool(state.get("pinch_pending", False))
                    and int(state.get("pinch_frames", 0)) >= writer.pinch_confirm_frames
                    and pinch_ratio <= writer.pinch_toggle_min_ratio
                    and toggle_allowed
                ):
                    state["pen_down"] = not bool(state.get("pen_down", False))
                    state["last_toggle"] = now
                    state["pinch_pending"] = False
                    writer._emit_event("pen_toggle", now=now, hand=label, pen_down=bool(state["pen_down"]))
                state["pinch_prev"] = pinch_now

                if writer._gesture_gate(state, "draw_color_pose", bool(info["peace"]), writer.color_pose_frames) and (now - writer.last_color_change) > 0.45:
                    writer._cycle_color(now)
            else:
                two_finger = bool(info["two_finger"])
                peace = bool(info["peace"])
                three = bool(info["three"])

                undo_pose_started = writer._gesture_gate(state, "undo_pose", two_finger, writer.undo_pose_frames)
                if undo_pose_started:
                    state["two_finger_start"] = now
                    state["undo_fired"] = False
                if not two_finger:
                    state["two_finger_start"] = None
                    state["undo_fired"] = False
                if (
                    two_finger
                    and state.get("two_finger_start") is not None
                    and not bool(state.get("undo_fired", False))
                    and (now - float(state.get("two_finger_start", now))) >= writer.undo_hold_sec
                    and now > writer.undo_cooldown_until
                ):
                    writer._emit_event("undo", now=now, hand=label)
                    writer.undo_cooldown_until = now + 0.9
                    state["undo_fired"] = True

                if writer._gesture_gate(state, "color_pose", peace, writer.color_pose_frames) and (now - writer.last_color_change) > 0.45:
                    writer._cycle_color(now)

                if (
                    writer._gesture_gate(state, "tool_pose", three, writer.tool_pose_frames)
                    and (now - writer.last_tool_change) > 0.55
                    and not any_pen_down
                ):
                    writer.tool_index = (writer.tool_index + 1) % len(writer.tools)
                    writer.last_tool_change = now
                    writer._emit_event("tool_cycle", now=now, tool=writer.current_tool)

        if len(hand_infos) == 1 and draw_label is not None:
            info = hand_infos[0]
            state = info["state"]
            if not bool(state.get("pen_down", False)):
                if writer._gesture_gate(state, "single_color_pose", bool(info["peace"]), writer.color_pose_frames) and (now - writer.last_color_change) > 0.45:
                    writer._cycle_color(now)
                if writer._gesture_gate(state, "single_tool_pose", bool(info["three"]), writer.tool_pose_frames) and (now - writer.last_tool_change) > 0.55:
                    writer.tool_index = (writer.tool_index + 1) % len(writer.tools)
                    writer.last_tool_change = now
                    writer._emit_event("tool_cycle", now=now, tool=writer.current_tool)

        any_pen_down = any(bool(writer._get_hand_state(lbl).get("pen_down", False)) for lbl in current_labels)
        writer._reset_missing_hand_states(current_labels=current_labels, now=now)

        clear_pose = open_palm_any and (not any_pen_down) and (not two_finger_any)
        if clear_pose:
            writer.clear_pose_count += 1
            if writer.clear_pose_count >= writer.clear_pose_frames:
                if writer.clear_hold_start is None:
                    writer.clear_hold_start = now
                elif now - writer.clear_hold_start >= writer.clear_hold_sec and (now - writer.last_clear_time) > 1.5:
                    writer._emit_event("clear_canvas", now=now)
                    writer.last_clear_time = now
                    writer.clear_hold_start = None
        else:
            writer.clear_pose_count = 0
            writer.clear_hold_start = None

    cap.release()
    try:
        writer.hands.close()
    except Exception:
        pass
    return {
        "ok": True,
        "frames": frame_idx,
        "counts": dict(writer.event_counts),
    }


def evaluate_test(result: Dict[str, Any], expect: Dict[str, Any]) -> Tuple[bool, List[str]]:
    counts = result.get("counts", {})
    if not isinstance(counts, dict):
        counts = {}
    failures: List[str] = []
    for event_name, spec in expect.items():
        lo, hi = _expect_to_bounds(spec)
        observed = int(counts.get(event_name, 0))
        if lo is not None and observed < lo:
            failures.append(f"{event_name}: expected >= {lo}, got {observed}")
        if hi is not None and observed > hi:
            failures.append(f"{event_name}: expected <= {hi}, got {observed}")
    return len(failures) == 0, failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Regression harness for Next-Gen gesture behavior.")
    parser.add_argument("--manifest", type=str, default=str(ROOT / "sample_data" / "gestures" / "manifest.json"))
    parser.add_argument("--report", type=str, default=str(ROOT / "exports" / "gesture_regression_report.json"))
    parser.add_argument("--profile", type=str, default="default")
    parser.add_argument("--dominant_hand", type=str, default="Right")
    parser.add_argument("--max_frames", type=int, default=0, help="Optional cap per video (0=full).")
    parser.add_argument("--onnx_gesture_model", type=str, default="", help="Optional ONNX gesture model path.")
    parser.add_argument(
        "--onnx_min_confidence",
        type=float,
        default=0.62,
        help="Minimum confidence for ONNX labels (only when model is provided).",
    )
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    if not manifest_path.exists():
        print(f"Manifest not found: {manifest_path}")
        print("Create one from sample_data/gestures/manifest.example.json")
        return 1

    with open(manifest_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    tests = payload.get("tests", []) if isinstance(payload, dict) else []
    if not isinstance(tests, list) or len(tests) == 0:
        print("No tests in manifest.")
        return 1

    report_items: List[Dict[str, Any]] = []
    fail_count = 0
    for test in tests:
        if not isinstance(test, dict):
            continue
        name = str(test.get("name", "unnamed"))
        video_rel = str(test.get("video", "")).strip()
        expect = test.get("expect", {})
        if not video_rel:
            fail_count += 1
            report_items.append({"name": name, "ok": False, "errors": ["Missing video path"], "counts": {}})
            continue
        video_path = (ROOT / video_rel).resolve() if not Path(video_rel).is_absolute() else Path(video_rel)
        result = analyze_video(
            video_path=video_path,
            profile=args.profile,
            dominant_hand=args.dominant_hand,
            max_frames=args.max_frames,
            onnx_gesture_model=args.onnx_gesture_model,
            onnx_min_confidence=float(args.onnx_min_confidence),
        )
        if not bool(result.get("ok", False)):
            fail_count += 1
            report_items.append({"name": name, "ok": False, "errors": [str(result.get("error", "analysis failed"))], "counts": {}})
            continue

        passed, failures = evaluate_test(result, expect if isinstance(expect, dict) else {})
        if not passed:
            fail_count += 1
        report_items.append(
            {
                "name": name,
                "ok": passed,
                "video": str(video_path),
                "frames": int(result.get("frames", 0)),
                "counts": result.get("counts", {}),
                "errors": failures,
                "warning": result.get("warning"),
            }
        )

    report = {
        "manifest": str(manifest_path),
        "profile": args.profile,
        "dominant_hand": args.dominant_hand,
        "onnx_gesture_model": args.onnx_gesture_model if args.onnx_gesture_model else None,
        "onnx_min_confidence": float(args.onnx_min_confidence),
        "tests": report_items,
        "failed": fail_count,
        "passed": len(report_items) - fail_count,
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Gesture regression report: {report_path}")
    print(f"Passed: {report['passed']}  Failed: {report['failed']}")
    return 0 if fail_count == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
