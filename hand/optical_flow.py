import copy
import json
import os
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_THRESHOLD_CONFIG = ROOT_DIR / "Hand_Tracking_Optical_Flow" / "config" / "air_writing_thresholds.json"
DEFAULT_THRESHOLDS: Dict[str, float] = {
    "pinch_press_ratio": 0.34,
    "pinch_release_ratio": 0.46,
    "undo_hold_sec": 0.55,
    "clear_hold_sec": 1.20,
}


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(value)))


def _pt(landmarks, idx: int) -> np.ndarray:
    return np.array([landmarks[idx].x, landmarks[idx].y], dtype=np.float32)


def _finger_status_from_landmarks(landmarks) -> List[int]:
    fingers = [1 if landmarks[4].x > landmarks[3].x else 0]
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    for t, p in zip(tips, pips):
        fingers.append(1 if landmarks[t].y < landmarks[p].y else 0)
    return fingers


def _pinch_ratio(landmarks) -> float:
    # Normalize thumb-index distance by palm scale to keep behavior camera-distance invariant.
    dist = float(np.linalg.norm(_pt(landmarks, 4) - _pt(landmarks, 8)))
    scale = float(np.linalg.norm(_pt(landmarks, 0) - _pt(landmarks, 9)))
    scale = max(scale, 1e-6)
    return dist / scale


def load_air_writing_thresholds(config_path: Path = DEFAULT_THRESHOLD_CONFIG) -> Dict[str, float]:
    thresholds = dict(DEFAULT_THRESHOLDS)
    if not config_path.exists():
        return thresholds
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict):
            return thresholds
        for key in DEFAULT_THRESHOLDS.keys():
            val = payload.get(key)
            if isinstance(val, (int, float)):
                thresholds[key] = float(val)
    except Exception:
        return thresholds

    thresholds["pinch_press_ratio"] = _clamp(thresholds["pinch_press_ratio"], 0.12, 0.85)
    thresholds["pinch_release_ratio"] = _clamp(thresholds["pinch_release_ratio"], thresholds["pinch_press_ratio"] + 0.03, 1.0)
    thresholds["undo_hold_sec"] = _clamp(thresholds["undo_hold_sec"], 0.25, 1.5)
    thresholds["clear_hold_sec"] = _clamp(thresholds["clear_hold_sec"], 0.45, 3.5)
    return thresholds


def save_air_writing_thresholds(thresholds: Dict[str, float], config_path: Path = DEFAULT_THRESHOLD_CONFIG) -> Path:
    data = load_air_writing_thresholds(config_path)
    for key in DEFAULT_THRESHOLDS.keys():
        val = thresholds.get(key)
        if isinstance(val, (int, float)):
            data[key] = float(val)
    data["pinch_press_ratio"] = _clamp(data["pinch_press_ratio"], 0.12, 0.85)
    data["pinch_release_ratio"] = _clamp(data["pinch_release_ratio"], data["pinch_press_ratio"] + 0.03, 1.0)
    data["undo_hold_sec"] = _clamp(data["undo_hold_sec"], 0.25, 1.5)
    data["clear_hold_sec"] = _clamp(data["clear_hold_sec"], 0.45, 3.5)

    payload = {
        "version": 1,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        **data,
    }
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return config_path


def tune_air_writing_thresholds(camera_index: int = 0, config_path: Path = DEFAULT_THRESHOLD_CONFIG) -> Optional[Dict[str, float]]:
    try:
        import mediapipe as mp
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("mediapipe is required. Install with: pip install mediapipe") from exc

    camera = CameraRuntime(camera_index=camera_index)
    if not camera.start():
        print("Error: could not open webcam for threshold tuning.")
        return None

    hands = mp.solutions.hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.65,
    )

    open_samples: List[float] = []
    pinch_samples: List[float] = []
    undo_hold_measured: Optional[float] = None
    clear_hold_measured: Optional[float] = None
    undo_hold_start: Optional[float] = None
    clear_hold_start: Optional[float] = None

    open_target = 50
    pinch_target = 50
    pinch_collect_gate = 0.60
    stage = 0
    stage_titles = [
        "Step 1/4: Show OPEN PALM steadily",
        "Step 2/4: Show PINCH (thumb-index touching)",
        "Step 3/4: Hold TWO-FINGER UNDO then relax",
        "Step 4/4: Hold OPEN PALM CLEAR then relax",
        "Done",
    ]

    print("=" * 72)
    print("One-Pass Gesture Threshold Tuning")
    print("=" * 72)
    print("Controls: q = cancel/quit")
    print("Keep one hand visible. Follow the on-screen steps.")

    while True:
        ok, frame = camera.read()
        if not ok or frame is None:
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)
        now = time.time()

        hand_present = False
        fingers: List[int] = []
        ratio = 0.0
        is_open = False
        is_two_finger = False

        if results.multi_hand_landmarks:
            lm = results.multi_hand_landmarks[0].landmark
            hand_present = True
            fingers = _finger_status_from_landmarks(lm)
            ratio = _pinch_ratio(lm)
            is_open = sum(fingers[1:]) == 4
            is_two_finger = fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 0 and fingers[4] == 0
            mp.solutions.drawing_utils.draw_landmarks(
                frame, results.multi_hand_landmarks[0], mp.solutions.hands.HAND_CONNECTIONS
            )

        progress = 0.0
        hint = "Show one hand to begin."
        if stage == 0:
            hint = f"Collecting OPEN samples: {len(open_samples)}/{open_target}"
            if hand_present and is_open:
                open_samples.append(ratio)
            progress = len(open_samples) / float(open_target)
            if len(open_samples) >= open_target:
                open_q25 = float(np.percentile(open_samples, 25))
                pinch_collect_gate = _clamp(open_q25 * 0.82, 0.22, 0.72)
                stage = 1
        elif stage == 1:
            hint = f"Collecting PINCH samples: {len(pinch_samples)}/{pinch_target} (ratio < {pinch_collect_gate:.2f})"
            if hand_present and ratio < pinch_collect_gate:
                pinch_samples.append(ratio)
            progress = len(pinch_samples) / float(pinch_target)
            if len(pinch_samples) >= pinch_target:
                stage = 2
        elif stage == 2:
            hint = "Hold two-finger undo, then relax to record."
            if hand_present and is_two_finger:
                if undo_hold_start is None:
                    undo_hold_start = now
                progress = min((now - undo_hold_start) / 1.2, 0.99)
            else:
                if undo_hold_start is not None:
                    dur = now - undo_hold_start
                    undo_hold_start = None
                    if dur >= 0.25:
                        undo_hold_measured = dur
                        stage = 3
                progress = 0.0
        elif stage == 3:
            hint = "Hold open palm clear, then relax to record."
            if hand_present and is_open:
                if clear_hold_start is None:
                    clear_hold_start = now
                progress = min((now - clear_hold_start) / 1.8, 0.99)
            else:
                if clear_hold_start is not None:
                    dur = now - clear_hold_start
                    clear_hold_start = None
                    if dur >= 0.45:
                        clear_hold_measured = dur
                        stage = 4
                progress = 0.0
        else:
            progress = 1.0

        cv2.rectangle(frame, (12, h - 34), (212, h - 18), (60, 60, 60), -1)
        cv2.rectangle(frame, (12, h - 34), (12 + int(200 * max(0.0, min(progress, 1.0))), h - 18), (0, 180, 255), -1)
        cv2.putText(frame, stage_titles[stage], (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
        cv2.putText(frame, hint, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 255), 2)
        if hand_present:
            cv2.putText(frame, f"pinch ratio={ratio:.3f}", (12, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 255, 200), 1)

        cv2.imshow("Air Writing One-Pass Tuner", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if stage >= 4:
            break

    camera.release()
    cv2.destroyAllWindows()
    hands.close()

    if stage < 4 or not open_samples or not pinch_samples or undo_hold_measured is None or clear_hold_measured is None:
        print("Tuning canceled or incomplete. Thresholds were not changed.")
        return None

    open_q10 = float(np.percentile(open_samples, 10))
    pinch_q90 = float(np.percentile(pinch_samples, 90))
    pinch_press_ratio = (open_q10 + pinch_q90) * 0.5
    if pinch_press_ratio <= pinch_q90:
        pinch_press_ratio = pinch_q90 + 0.03
    pinch_press_ratio = _clamp(pinch_press_ratio, 0.14, 0.80)
    pinch_release_ratio = _clamp(max(pinch_press_ratio + 0.08, pinch_press_ratio * 1.3), pinch_press_ratio + 0.04, 1.0)

    undo_hold_sec = _clamp(undo_hold_measured * 0.78, 0.35, 1.25)
    clear_hold_sec = _clamp(clear_hold_measured * 0.80, 0.70, 2.80)

    tuned = {
        "pinch_press_ratio": round(pinch_press_ratio, 4),
        "pinch_release_ratio": round(pinch_release_ratio, 4),
        "undo_hold_sec": round(undo_hold_sec, 3),
        "clear_hold_sec": round(clear_hold_sec, 3),
    }
    out_path = save_air_writing_thresholds(tuned, config_path=config_path)

    print("Tuning complete. Saved thresholds:")
    print(f"  pinch_press_ratio:   {tuned['pinch_press_ratio']:.4f}")
    print(f"  pinch_release_ratio: {tuned['pinch_release_ratio']:.4f}")
    print(f"  undo_hold_sec:       {tuned['undo_hold_sec']:.3f}")
    print(f"  clear_hold_sec:      {tuned['clear_hold_sec']:.3f}")
    print(f"Config file: {out_path}")
    return tuned


class CameraRuntime:
    """Camera helper with dropped-frame counters and automatic reinitialization."""

    def __init__(self, camera_index: int = 0, max_consecutive_drops: int = 6, max_reinits: int = 3):
        self.camera_index = camera_index
        self.backend = cv2.CAP_DSHOW if os.name == "nt" else 0
        self.max_consecutive_drops = max_consecutive_drops
        self.max_reinits = max_reinits

        self.cap: Optional[cv2.VideoCapture] = None
        self.total_frames = 0
        self.dropped_frames = 0
        self.reinit_count = 0
        self.consecutive_drops = 0
        self.peak_consecutive_drops = 0

    def _open(self) -> bool:
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(self.camera_index, self.backend)
        return bool(self.cap.isOpened())

    def start(self, width: int = 960, height: int = 540, fps: int = 30) -> bool:
        if not self._open():
            return False
        assert self.cap is not None
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return True

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self.cap is None or not self.cap.isOpened():
            if not self._open():
                self.dropped_frames += 1
                return False, None

        assert self.cap is not None
        ok, frame = self.cap.read()
        if ok and frame is not None and frame.size > 0:
            self.total_frames += 1
            self.consecutive_drops = 0
            return True, frame

        self.dropped_frames += 1
        self.consecutive_drops += 1
        self.peak_consecutive_drops = max(self.peak_consecutive_drops, self.consecutive_drops)

        if self.consecutive_drops >= self.max_consecutive_drops and self.reinit_count < self.max_reinits:
            self.reinit_count += 1
            self.consecutive_drops = 0
            self._open()

        return False, None

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def sparse_tracking(camera_index: int = 0):
    camera = CameraRuntime(camera_index=camera_index)
    if not camera.start():
        print("Error: could not open webcam for sparse tracking.")
        return

    feature_params = dict(maxCorners=120, qualityLevel=0.3, minDistance=7, blockSize=7)
    lk_params = dict(
        winSize=(15, 15),
        maxLevel=2,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
    )

    ok, old_frame = camera.read()
    if not ok or old_frame is None:
        print("Error: unable to read first frame.")
        camera.release()
        return

    old_frame = cv2.flip(old_frame, 1)
    old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
    h, w = old_frame.shape[:2]

    roi_mask = np.zeros_like(old_gray)
    cv2.rectangle(roi_mask, (w // 2 - 120, h // 2 - 120), (w // 2 + 120, h // 2 + 120), 255, -1)
    p0 = cv2.goodFeaturesToTrack(old_gray, mask=roi_mask, **feature_params)

    mask = np.zeros_like(old_frame)
    colors = np.random.randint(0, 255, (120, 3))

    while True:
        ok, frame = camera.read()
        if not ok or frame is None:
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if p0 is not None and len(p0) > 0:
            p1, st, _ = cv2.calcOpticalFlowPyrLK(old_gray, gray, p0, None, **lk_params)
            if p1 is not None:
                good_new = p1[st == 1]
                good_old = p0[st == 1]
                for i, (new, old) in enumerate(zip(good_new, good_old)):
                    a, b = new.ravel()
                    c, d = old.ravel()
                    mask = cv2.line(mask, (int(a), int(b)), (int(c), int(d)), colors[i].tolist(), 2)
                    frame = cv2.circle(frame, (int(a), int(b)), 3, colors[i].tolist(), -1)
                p0 = good_new.reshape(-1, 1, 2)
            else:
                p0 = cv2.goodFeaturesToTrack(gray, mask=roi_mask, **feature_params)
                mask = np.zeros_like(frame)
        else:
            p0 = cv2.goodFeaturesToTrack(gray, mask=roi_mask, **feature_params)

        old_gray = gray.copy()
        out = cv2.add(frame, mask)
        cv2.putText(
            out,
            f"Dropped={camera.dropped_frames} Reinits={camera.reinit_count}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )
        cv2.imshow("Sparse Optical Flow (Lucas-Kanade)", out)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


def dense_tracking(camera_index: int = 0):
    camera = CameraRuntime(camera_index=camera_index)
    if not camera.start():
        print("Error: could not open webcam for dense tracking.")
        return

    ok, frame1 = camera.read()
    if not ok or frame1 is None:
        print("Error: unable to read first frame.")
        camera.release()
        return

    frame1 = cv2.flip(frame1, 1)
    prev = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
    hsv = np.zeros_like(frame1)
    hsv[..., 1] = 255

    while True:
        ok, frame2 = camera.read()
        if not ok or frame2 is None:
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            continue

        frame2 = cv2.flip(frame2, 1)
        nxt = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
        flow = cv2.calcOpticalFlowFarneback(prev, nxt, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        hsv[..., 0] = ang * 180 / np.pi / 2
        hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        cv2.putText(rgb, f"Dropped={camera.dropped_frames} Reinits={camera.reinit_count}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
        cv2.imshow("Dense Optical Flow (Farneback)", rgb)
        cv2.imshow("Original", frame2)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            cv2.imwrite("optical_flow_sample.png", rgb)
            cv2.imwrite("original_sample.png", frame2)
        prev = nxt

    camera.release()
    cv2.destroyAllWindows()


class AdvancedAirWriter:
    """Dual-hand gesture-controlled air writing with replay and session management."""

    def __init__(self, camera_index: int = 0, threshold_config_path: Path = DEFAULT_THRESHOLD_CONFIG):
        try:
            import mediapipe as mp
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("mediapipe is required. Install with: pip install mediapipe") from exc

        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            max_num_hands=2,
            min_detection_confidence=0.65,
            min_tracking_confidence=0.60,
        )

        self.camera = CameraRuntime(camera_index=camera_index)
        self.canvas: Optional[np.ndarray] = None
        self.threshold_config_path = threshold_config_path
        self.thresholds = load_air_writing_thresholds(self.threshold_config_path)

        self.tools = ["brush", "highlighter", "line", "eraser"]
        self.tool_index = 0
        self.colors: List[Tuple[int, int, int]] = [
            (0, 255, 0),
            (0, 0, 255),
            (255, 0, 0),
            (0, 255, 255),
            (255, 0, 255),
            (255, 255, 0),
        ]
        self.color_index = 0

        self.export_dir = ROOT_DIR / "Hand_Tracking_Optical_Flow" / "exports"
        self.export_dir.mkdir(parents=True, exist_ok=True)

        self.hand_states: Dict[str, Dict[str, object]] = {}
        self.last_tool_change = 0.0
        self.last_color_change = 0.0
        self.undo_cooldown_until = 0.0
        self.clear_hold_start: Optional[float] = None
        self.pinch_press_ratio = float(self.thresholds["pinch_press_ratio"])
        self.pinch_release_ratio = float(self.thresholds["pinch_release_ratio"])
        self.undo_hold_sec = float(self.thresholds["undo_hold_sec"])
        self.clear_hold_sec = float(self.thresholds["clear_hold_sec"])
        self.last_clear_time = 0.0
        self.pinch_toggle_min_ratio = max(0.08, self.pinch_press_ratio * 0.86)
        self.undo_finger_gap_ratio = 0.22
        self.peace_finger_gap_ratio = 0.30
        self.loss_grace_sec = 0.45
        self.state_ttl_sec = 2.50
        self.debug_overlay = True

        self.strokes: List[Dict[str, object]] = []
        self.history: List[Tuple[np.ndarray, List[Dict[str, object]]]] = []
        self.redo_stack: List[Tuple[np.ndarray, List[Dict[str, object]]]] = []

        self.replay_active = False
        self.replay_canvas: Optional[np.ndarray] = None
        self.replay_segments: List[Tuple[Dict[str, object], Dict[str, float], Dict[str, float]]] = []
        self.replay_cursor = 0

        self.min_segment_px = 1.8
        self.max_segment_px = 90.0

    @property
    def current_tool(self) -> str:
        return self.tools[self.tool_index]

    @property
    def current_color(self) -> Tuple[int, int, int]:
        return self.colors[self.color_index]

    @staticmethod
    def _bgr_to_hex(color: Tuple[int, int, int]) -> str:
        b, g, r = color
        return f"#{r:02x}{g:02x}{b:02x}"

    def _get_hand_state(self, label: str) -> Dict[str, object]:
        if label not in self.hand_states:
            self.hand_states[label] = {
                "buffer": deque(maxlen=8),
                "last_point": None,
                "last_time": 0.0,
                "pen_down": False,
                "pinch_prev": False,
                "pinch_pending": False,
                "last_toggle": 0.0,
                "two_finger_start": None,
                "last_seen": 0.0,
                "missing_since": None,
                "pinch_ratio": 1.0,
                "gesture": "idle",
                "current_stroke": None,
                "line_anchor": None,
                "line_preview": None,
            }
        return self.hand_states[label]

    def _snapshot(self) -> None:
        if self.canvas is None:
            return
        self.history.append((self.canvas.copy(), copy.deepcopy(self.strokes)))
        if len(self.history) > 30:
            self.history.pop(0)
        self.redo_stack.clear()

    def _restore_snapshot(self, snap: Tuple[np.ndarray, List[Dict[str, object]]]) -> None:
        self.canvas = snap[0].copy()
        self.strokes = copy.deepcopy(snap[1])

    def undo(self) -> None:
        if len(self.history) <= 1:
            return
        current = self.history.pop()
        self.redo_stack.append(current)
        self._restore_snapshot(self.history[-1])

    def redo(self) -> None:
        if not self.redo_stack:
            return
        snap = self.redo_stack.pop()
        self.history.append((snap[0].copy(), copy.deepcopy(snap[1])))
        self._restore_snapshot(snap)

    def _finger_status(self, landmarks) -> List[int]:
        return _finger_status_from_landmarks(landmarks)

    def _is_open_palm(self, fingers: List[int]) -> bool:
        return sum(fingers[1:]) == 4

    def _is_two_finger_pose(self, fingers: List[int]) -> bool:
        return fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 0 and fingers[4] == 0

    def _finger_gap_ratio(self, landmarks, idx_a: int = 8, idx_b: int = 12) -> float:
        dist = float(np.linalg.norm(_pt(landmarks, idx_a) - _pt(landmarks, idx_b)))
        scale = float(np.linalg.norm(_pt(landmarks, 0) - _pt(landmarks, 9)))
        return dist / max(scale, 1e-6)

    def _is_peace(self, fingers: List[int], landmarks) -> bool:
        if not self._is_two_finger_pose(fingers):
            return False
        return self._finger_gap_ratio(landmarks) >= self.peace_finger_gap_ratio

    def _is_three_fingers(self, fingers: List[int]) -> bool:
        return fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 1 and fingers[4] == 0

    def _is_two_finger_undo(self, fingers: List[int], landmarks) -> bool:
        if not self._is_two_finger_pose(fingers):
            return False
        return self._finger_gap_ratio(landmarks) <= self.undo_finger_gap_ratio

    def _pinch(self, pinch_ratio: float, pinch_prev: bool) -> bool:
        if pinch_prev:
            return pinch_ratio <= self.pinch_release_ratio
        return pinch_ratio <= self.pinch_press_ratio

    def _smooth_point(self, state: Dict[str, object], point: Tuple[int, int]) -> Tuple[int, int]:
        buf = state["buffer"]
        if isinstance(buf, deque):
            buf.append(point)
            points = np.asarray(buf, dtype=np.float32)
            weights = np.arange(1, len(points) + 1, dtype=np.float32)
            weights /= np.sum(weights)
            smoothed = np.sum(points * weights[:, None], axis=0)
            return int(smoothed[0]), int(smoothed[1])
        return point

    def _segment_style(self, tool: str, speed: float) -> Tuple[Tuple[int, int, int], int, float]:
        if tool == "eraser":
            thickness = int(np.clip(38 + min(speed, 3000.0) / 160.0, 24, 72))
            return (0, 0, 0), thickness, 1.0
        if tool == "highlighter":
            thickness = int(np.clip(26 - min(speed, 2800.0) / 420.0, 12, 30))
            return self.current_color, thickness, 0.25
        if tool == "line":
            return self.current_color, 5, 1.0
        thickness = int(np.clip(12 - min(speed, 2500.0) / 380.0, 3, 15))
        return self.current_color, thickness, 1.0

    def _draw_segment(self, p1: Tuple[int, int], p2: Tuple[int, int], color: Tuple[int, int, int], thickness: int, alpha: float) -> None:
        if self.canvas is None:
            return
        if alpha >= 0.99:
            cv2.line(self.canvas, p1, p2, color, thickness)
            return
        overlay = self.canvas.copy()
        cv2.line(overlay, p1, p2, color, thickness)
        cv2.addWeighted(overlay, alpha, self.canvas, 1.0 - alpha, 0, self.canvas)

    def _begin_stroke(self, label: str, tool: str, p: Tuple[int, int], color: Tuple[int, int, int], thickness: int, alpha: float) -> Dict[str, object]:
        return {
            "hand": label,
            "tool": tool,
            "color_bgr": [int(color[0]), int(color[1]), int(color[2])],
            "alpha": float(alpha),
            "points": [{"x": int(p[0]), "y": int(p[1]), "thickness": int(thickness), "t": float(time.time())}],
        }

    def _append_stroke_point(self, stroke: Dict[str, object], p: Tuple[int, int], thickness: int) -> None:
        pts = stroke.get("points")
        if isinstance(pts, list):
            pts.append({"x": int(p[0]), "y": int(p[1]), "thickness": int(thickness), "t": float(time.time())})

    def _finalize_stroke(self, state: Dict[str, object]) -> None:
        stroke = state.get("current_stroke")
        if stroke is None:
            state["line_anchor"] = None
            state["line_preview"] = None
            return
        tool = str(stroke.get("tool", self.current_tool))

        if tool == "line":
            anchor = state.get("line_anchor")
            preview = state.get("line_preview")
            if isinstance(anchor, tuple) and isinstance(preview, tuple):
                color, thickness, alpha = self._segment_style("line", 0.0)
                self._draw_segment(anchor, preview, color, thickness, alpha)
                self._append_stroke_point(stroke, preview, thickness)

        points = stroke.get("points")
        if isinstance(points, list) and len(points) >= 2:
            self.strokes.append(copy.deepcopy(stroke))
            self._snapshot()

        state["current_stroke"] = None
        state["line_anchor"] = None
        state["line_preview"] = None

    def _clear_canvas(self) -> None:
        if self.canvas is not None:
            self.canvas[:] = 0
        self.strokes = []
        self._snapshot()

    def _reload_thresholds(self) -> None:
        self.thresholds = load_air_writing_thresholds(self.threshold_config_path)
        self.pinch_press_ratio = float(self.thresholds["pinch_press_ratio"])
        self.pinch_release_ratio = float(self.thresholds["pinch_release_ratio"])
        self.undo_hold_sec = float(self.thresholds["undo_hold_sec"])
        self.clear_hold_sec = float(self.thresholds["clear_hold_sec"])
        self.pinch_toggle_min_ratio = max(0.08, self.pinch_press_ratio * 0.86)
        print(
            "Reloaded thresholds:"
            f" pinch_press={self.pinch_press_ratio:.3f},"
            f" pinch_release={self.pinch_release_ratio:.3f},"
            f" undo_hold={self.undo_hold_sec:.2f}s,"
            f" clear_hold={self.clear_hold_sec:.2f}s"
        )

    def _redraw_from_strokes(self) -> None:
        if self.canvas is None:
            return
        self.canvas[:] = 0
        for stroke in self.strokes:
            pts = stroke.get("points", [])
            if not isinstance(pts, list) or len(pts) < 2:
                continue
            color_list = stroke.get("color_bgr", [0, 255, 0])
            color = (int(color_list[0]), int(color_list[1]), int(color_list[2]))
            alpha = float(stroke.get("alpha", 1.0))
            for i in range(1, len(pts)):
                p1 = (int(pts[i - 1]["x"]), int(pts[i - 1]["y"]))
                p2 = (int(pts[i]["x"]), int(pts[i]["y"]))
                thickness = int(pts[i].get("thickness", 4))
                self._draw_segment(p1, p2, color, thickness, alpha)

    def _save_exports(self, timestamp: str) -> None:
        if self.canvas is None:
            return

        png_path = self.export_dir / f"drawing_{timestamp}.png"
        json_path = self.export_dir / f"drawing_{timestamp}.json"
        svg_path = self.export_dir / f"drawing_{timestamp}.svg"

        cv2.imwrite(str(png_path), self.canvas)

        point_count = sum(len(s.get("points", [])) for s in self.strokes)
        payload = {
            "version": 2,
            "created_at": timestamp,
            "canvas_size": {"width": int(self.canvas.shape[1]), "height": int(self.canvas.shape[0])},
            "settings": {
                "tool": self.current_tool,
                "color_bgr": list(self.current_color),
                "thresholds": {
                    "pinch_press_ratio": self.pinch_press_ratio,
                    "pinch_release_ratio": self.pinch_release_ratio,
                    "undo_hold_sec": self.undo_hold_sec,
                    "clear_hold_sec": self.clear_hold_sec,
                },
            },
            "replay": {"stroke_count": len(self.strokes), "point_count": int(point_count), "segments_per_frame": 12},
            "strokes": self.strokes,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        w = int(self.canvas.shape[1])
        h = int(self.canvas.shape[0])
        lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
            '<g fill="none" stroke-linecap="round" stroke-linejoin="round">',
        ]
        for stroke in self.strokes:
            pts = stroke.get("points", [])
            if not isinstance(pts, list) or len(pts) < 2:
                continue
            c = stroke.get("color_bgr", [0, 255, 0])
            color = self._bgr_to_hex((int(c[0]), int(c[1]), int(c[2])))
            alpha = float(stroke.get("alpha", 1.0))
            width = int(np.mean([int(p.get("thickness", 3)) for p in pts]))
            point_str = " ".join(f"{int(p['x'])},{int(p['y'])}" for p in pts)
            lines.append(f'<polyline points="{point_str}" stroke="{color}" stroke-opacity="{alpha:.3f}" stroke-width="{width}" />')
        lines.append("</g></svg>")
        with open(svg_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        print(f"Saved PNG:  {png_path}")
        print(f"Saved JSON: {json_path}")
        print(f"Saved SVG:  {svg_path}")

    def _load_latest_session(self) -> bool:
        files = sorted(self.export_dir.glob("drawing_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not files:
            print("No saved JSON session found.")
            return False

        path = files[0]
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            loaded_strokes = payload.get("strokes", []) if isinstance(payload, dict) else []
            if not isinstance(loaded_strokes, list):
                print(f"Invalid session format: {path}")
                return False
            self.strokes = loaded_strokes
            self._redraw_from_strokes()
            self._snapshot()
            print(f"Loaded session: {path}")
            return True
        except Exception as exc:
            print(f"Could not load session {path}: {exc}")
            return False

    def _start_replay(self) -> None:
        if self.canvas is None or not self.strokes:
            return
        self.replay_canvas = np.zeros_like(self.canvas)
        self.replay_segments = []
        for stroke in self.strokes:
            pts = stroke.get("points", [])
            if not isinstance(pts, list) or len(pts) < 2:
                continue
            for i in range(1, len(pts)):
                self.replay_segments.append((stroke, pts[i - 1], pts[i]))
        self.replay_cursor = 0
        self.replay_active = True

    def _step_replay(self, segments_per_frame: int = 12) -> bool:
        if not self.replay_active or self.replay_canvas is None:
            return False
        for _ in range(max(int(segments_per_frame), 1)):
            if self.replay_cursor >= len(self.replay_segments):
                self.replay_active = False
                self.canvas = self.replay_canvas.copy()
                return False
            stroke, p1, p2 = self.replay_segments[self.replay_cursor]
            c = stroke.get("color_bgr", [0, 255, 0])
            color = (int(c[0]), int(c[1]), int(c[2]))
            alpha = float(stroke.get("alpha", 1.0))
            thickness = int(p2.get("thickness", 4))
            if alpha >= 0.99:
                cv2.line(self.replay_canvas, (int(p1["x"]), int(p1["y"])), (int(p2["x"]), int(p2["y"])), color, thickness)
            else:
                overlay = self.replay_canvas.copy()
                cv2.line(overlay, (int(p1["x"]), int(p1["y"])), (int(p2["x"]), int(p2["y"])), color, thickness)
                cv2.addWeighted(overlay, alpha, self.replay_canvas, 1.0 - alpha, 0, self.replay_canvas)
            self.replay_cursor += 1
        return True

    def run(self) -> None:
        if not self.camera.start():
            print("Error: could not open webcam.")
            return

        print("=" * 72)
        print("Advanced Dual-Hand Air Writing")
        print("=" * 72)
        print(f"Threshold config: {self.threshold_config_path}")
        print(
            "Thresholds:"
            f" pinch_press={self.pinch_press_ratio:.3f},"
            f" pinch_release={self.pinch_release_ratio:.3f},"
            f" undo_hold={self.undo_hold_sec:.2f}s,"
            f" clear_hold={self.clear_hold_sec:.2f}s"
        )
        print("Gestures:")
        print("  - Pinch (thumb-index): toggle pen up/down per hand")
        print("  - Two-finger close (index+middle): undo")
        print(f"  - Open palm hold {self.clear_hold_sec:.2f}s: clear canvas")
        print("  - Peace sign (index+middle spread): cycle color")
        print("  - Three fingers: cycle tool")
        print("Keys:")
        print("  - 1/2/3/4: brush/highlighter/line/eraser")
        print("  - u: undo, r: redo, c: clear")
        print("  - d: toggle debug overlay, t: reload thresholds")
        print("  - s: save PNG+SVG+JSON, l: load latest JSON")
        print("  - p: replay session, q: quit")

        while True:
            ok, frame = self.camera.read()
            if not ok or frame is None:
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            if self.canvas is None:
                self.canvas = np.zeros_like(frame)
                self._snapshot()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb)

            now = time.time()
            current_labels: List[str] = []
            open_palm_any = False
            peace_any = False
            three_any = False
            two_finger_any = False

            if results.multi_hand_landmarks:
                for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                    label = f"Hand{idx}"
                    if results.multi_handedness and idx < len(results.multi_handedness):
                        try:
                            label = str(results.multi_handedness[idx].classification[0].label)
                        except Exception:
                            pass
                    if label in current_labels:
                        label = f"{label}_{idx}"
                    current_labels.append(label)
                    state = self._get_hand_state(label)
                    state["last_seen"] = now
                    state["missing_since"] = None

                    lm = hand_landmarks.landmark
                    fingers = self._finger_status(lm)
                    open_palm = self._is_open_palm(fingers)
                    peace = self._is_peace(fingers, lm)
                    three = self._is_three_fingers(fingers)
                    two_finger = self._is_two_finger_undo(fingers, lm)
                    open_palm_any = open_palm_any or open_palm
                    peace_any = peace_any or peace
                    three_any = three_any or three
                    two_finger_any = two_finger_any or two_finger

                    pinch_ratio = _pinch_ratio(lm)
                    state["pinch_ratio"] = pinch_ratio
                    pinch_prev = bool(state.get("pinch_prev", False))
                    pinch_now = self._pinch(pinch_ratio, pinch_prev=pinch_prev)
                    toggle_allowed = (now - float(state.get("last_toggle", 0.0))) > 0.25
                    if pinch_now and not pinch_prev and toggle_allowed:
                        state["pinch_pending"] = True
                    if not pinch_now:
                        state["pinch_pending"] = False
                    if pinch_now and bool(state.get("pinch_pending", False)) and pinch_ratio <= self.pinch_toggle_min_ratio and toggle_allowed:
                        state["pen_down"] = not bool(state.get("pen_down", False))
                        state["last_toggle"] = now
                        state["pinch_pending"] = False
                        if not bool(state.get("pen_down", False)):
                            self._finalize_stroke(state)
                            state["last_point"] = None
                            state["last_time"] = 0.0
                    state["pinch_prev"] = pinch_now

                    if two_finger:
                        if state.get("two_finger_start") is None:
                            state["two_finger_start"] = now
                        elif now - float(state.get("two_finger_start", now)) > self.undo_hold_sec and now > self.undo_cooldown_until:
                            self.undo()
                            self.undo_cooldown_until = now + 0.9
                            state["two_finger_start"] = None
                    else:
                        state["two_finger_start"] = None

                    if pinch_now:
                        state["gesture"] = "pinch"
                    elif two_finger:
                        state["gesture"] = "undo-hold"
                    elif peace:
                        state["gesture"] = "peace"
                    elif three:
                        state["gesture"] = "tool-cycle"
                    elif open_palm:
                        state["gesture"] = "open-palm"
                    else:
                        state["gesture"] = "move"

                    ix, iy = int(lm[8].x * w), int(lm[8].y * h)
                    point = self._smooth_point(state, (ix, iy))

                    if bool(state.get("pen_down", False)) and not self.replay_active:
                        last_point = state.get("last_point")
                        last_time = float(state.get("last_time", 0.0))

                        if last_point is None:
                            color, thickness, alpha = self._segment_style(self.current_tool, 0.0)
                            state["current_stroke"] = self._begin_stroke(label, self.current_tool, point, color, thickness, alpha)
                            if self.current_tool == "line":
                                state["line_anchor"] = point
                                state["line_preview"] = point
                        else:
                            dt = max(now - last_time, 1e-6)
                            dist = float(np.linalg.norm(np.array(point) - np.array(last_point)))
                            if dist >= self.min_segment_px:
                                if dist > self.max_segment_px:
                                    state["last_point"] = point
                                    state["last_time"] = now
                                else:
                                    speed = dist / dt
                                    color, thickness, alpha = self._segment_style(self.current_tool, speed)
                                    if self.current_tool == "line":
                                        state["line_preview"] = point
                                    else:
                                        self._draw_segment(last_point, point, color, thickness, alpha)
                                        stroke = state.get("current_stroke")
                                        if isinstance(stroke, dict):
                                            self._append_stroke_point(stroke, point, thickness)
                        state["last_point"] = point
                        state["last_time"] = now
                    else:
                        if state.get("current_stroke") is not None:
                            self._finalize_stroke(state)
                        state["last_point"] = None
                        state["last_time"] = 0.0

                    self.mp_drawing.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                    cv2.putText(frame, f"{label}: {'DOWN' if state.get('pen_down') else 'UP'}", (10, 28 + idx * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 0), 1)

            stale_labels: List[str] = []
            for label, state in list(self.hand_states.items()):
                if label in current_labels:
                    continue
                if state.get("missing_since") is None:
                    state["missing_since"] = now
                missing_for = now - float(state.get("missing_since", now))
                if missing_for < self.loss_grace_sec:
                    continue

                if state.get("current_stroke") is not None:
                    self._finalize_stroke(state)
                state["pen_down"] = False
                state["last_point"] = None
                state["last_time"] = 0.0
                state["pinch_prev"] = False
                state["pinch_pending"] = False
                state["two_finger_start"] = None
                state["gesture"] = "lost"
                buf = state.get("buffer")
                if isinstance(buf, deque):
                    buf.clear()
                if missing_for > self.state_ttl_sec:
                    stale_labels.append(label)

            for label in stale_labels:
                self.hand_states.pop(label, None)

            any_pen_down = any(bool(self._get_hand_state(lbl).get("pen_down", False)) for lbl in current_labels)
            if open_palm_any and not any_pen_down and not two_finger_any:
                if self.clear_hold_start is None:
                    self.clear_hold_start = now
                elif now - self.clear_hold_start >= self.clear_hold_sec and (now - self.last_clear_time) > 1.5:
                    self._clear_canvas()
                    self.last_clear_time = now
                    self.clear_hold_start = None
            else:
                self.clear_hold_start = None

            if peace_any and (not two_finger_any) and (now - self.last_color_change) > 0.55:
                self.color_index = (self.color_index + 1) % len(self.colors)
                self.last_color_change = now

            if three_any and (now - self.last_tool_change) > 0.65:
                self.tool_index = (self.tool_index + 1) % len(self.tools)
                self.last_tool_change = now

            display_canvas = self.canvas if not self.replay_active else (self.replay_canvas if self.replay_canvas is not None else self.canvas)
            if display_canvas is None:
                display_canvas = np.zeros_like(frame)

            if self.replay_active:
                self._step_replay(segments_per_frame=12)

            canvas_gray = cv2.cvtColor(display_canvas, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(canvas_gray, 8, 255, cv2.THRESH_BINARY)
            frame_bg = cv2.bitwise_and(frame, frame, mask=cv2.bitwise_not(mask))
            canvas_fg = cv2.bitwise_and(display_canvas, display_canvas, mask=mask)
            out = cv2.add(frame_bg, canvas_fg)

            for label in current_labels:
                state = self._get_hand_state(label)
                if self.current_tool == "line" and bool(state.get("pen_down", False)):
                    a = state.get("line_anchor")
                    b = state.get("line_preview")
                    if isinstance(a, tuple) and isinstance(b, tuple):
                        cv2.line(out, a, b, self.current_color, 1)

            hold_progress = 0.0
            if self.clear_hold_start is not None:
                hold_progress = min((now - self.clear_hold_start) / self.clear_hold_sec, 1.0)
            cv2.rectangle(out, (10, h - 30), (210, h - 16), (80, 80, 80), -1)
            cv2.rectangle(out, (10, h - 30), (10 + int(200 * hold_progress), h - 16), (0, 180, 255), -1)
            cv2.putText(out, f"Tool={self.current_tool} Color={self.color_index}", (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1)
            cv2.putText(out, f"Drops={self.camera.dropped_frames} Reinits={self.camera.reinit_count}", (240, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (180, 220, 255), 1)
            cv2.putText(
                out,
                f"Undo>{self.undo_hold_sec:.2f}s Clear>{self.clear_hold_sec:.2f}s",
                (510, h - 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (170, 245, 190),
                1,
            )
            if self.debug_overlay:
                if not current_labels:
                    cv2.putText(out, "No hands detected", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)
                for ridx, label in enumerate(current_labels):
                    state = self._get_hand_state(label)
                    pinch_ratio = float(state.get("pinch_ratio", 1.0))
                    gesture = str(state.get("gesture", "idle"))
                    status = "DOWN" if bool(state.get("pen_down", False)) else "UP"
                    cv2.putText(
                        out,
                        f"{label} {status} pinch={pinch_ratio:.2f} {gesture}",
                        (10, 22 + ridx * 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.52,
                        (255, 250, 170),
                        1,
                    )
            if self.replay_active:
                cv2.putText(out, "REPLAY MODE", (w - 190, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

            cv2.imshow("Advanced Air Writing", out)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("1"):
                self.tool_index = 0
            if key == ord("2"):
                self.tool_index = 1
            if key == ord("3"):
                self.tool_index = 2
            if key == ord("4"):
                self.tool_index = 3
            if key == ord("u"):
                self.undo()
            if key == ord("r"):
                self.redo()
            if key == ord("c"):
                self._clear_canvas()
            if key == ord("d"):
                self.debug_overlay = not self.debug_overlay
            if key == ord("t"):
                self._reload_thresholds()
            if key == ord("s"):
                self._save_exports(datetime.now().strftime("%Y%m%d_%H%M%S"))
            if key == ord("l"):
                self._load_latest_session()
            if key == ord("p"):
                self._start_replay()

        self.camera.release()
        cv2.destroyAllWindows()


def advanced_air_writing(camera_index: int = 0, calibrate_first: bool = False) -> None:
    if calibrate_first:
        tune_air_writing_thresholds(camera_index=camera_index)
    app = AdvancedAirWriter(camera_index=camera_index)
    app.run()


if __name__ == "__main__":
    advanced_air_writing()
