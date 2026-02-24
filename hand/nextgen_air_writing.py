import copy
import json
import os
import time
from dataclasses import dataclass
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .optical_flow import (
    AdvancedAirWriter,
    DEFAULT_THRESHOLD_CONFIG,
    ROOT_DIR,
    _clamp,
    _pt,
    _pinch_ratio,
    tune_air_writing_thresholds,
)

DEFAULT_NEXTGEN_PROFILE_PATH = ROOT_DIR / "Hand_Tracking_Optical_Flow" / "config" / "nextgen_profiles.json"


@dataclass
class OnnxGestureResult:
    label: str
    confidence: float


class OnnxGestureHead:
    """Optional ONNX gesture classifier adapter for Next-Gen runtime."""

    def __init__(
        self,
        model_path: Optional[str],
        labels: Optional[List[str]] = None,
        min_confidence: float = 0.62,
    ):
        self.model_path = model_path or ""
        self.labels = labels or ["none", "peace", "undo", "tool", "clear"]
        self.min_confidence = float(min_confidence)
        self.enabled = False
        self.input_name: Optional[str] = None
        self.sess: Any = None
        self.last_error: Optional[str] = None

        if not self.model_path:
            return
        if not os.path.isfile(self.model_path):
            self.last_error = f"ONNX model not found: {self.model_path}"
            return
        try:
            import onnxruntime as ort  # type: ignore

            providers = ["CPUExecutionProvider"]
            self.sess = ort.InferenceSession(self.model_path, providers=providers)
            inputs = self.sess.get_inputs()
            if not inputs:
                self.last_error = "ONNX model has no inputs."
                return
            self.input_name = str(inputs[0].name)
            self.enabled = True
        except Exception as exc:
            self.last_error = str(exc)
            self.enabled = False

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        x = x - np.max(x)
        ex = np.exp(x)
        den = np.sum(ex)
        if den <= 0:
            return np.zeros_like(x)
        return ex / den

    def infer(self, features: np.ndarray) -> Optional[OnnxGestureResult]:
        if not self.enabled or self.sess is None or self.input_name is None:
            return None
        try:
            x = np.asarray(features, dtype=np.float32).reshape(1, -1)
            outputs = self.sess.run(None, {self.input_name: x})
            if not outputs:
                return None
            logits = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
            probs = self._softmax(logits)
            idx = int(np.argmax(probs))
            conf = float(probs[idx])
            if idx < 0 or idx >= len(self.labels):
                return None
            label = str(self.labels[idx])
            if conf < self.min_confidence:
                return OnnxGestureResult(label="none", confidence=conf)
            return OnnxGestureResult(label=label, confidence=conf)
        except Exception as exc:
            self.last_error = str(exc)
            return None


class NextGenAirWriter(AdvancedAirWriter):
    """Advanced air drawing: shape snapping, bimanual roles, and temporal gesture grammar."""

    def __init__(
        self,
        camera_index: int = 0,
        threshold_config_path: Path = DEFAULT_THRESHOLD_CONFIG,
        dominant_hand: Optional[str] = "Right",
        profile_name: str = "default",
        profile_path: Path = DEFAULT_NEXTGEN_PROFILE_PATH,
        target_fps: Optional[int] = None,
        lightweight_render: Optional[bool] = None,
        onnx_gesture_model: Optional[str] = None,
        onnx_min_confidence: float = 0.62,
    ):
        super().__init__(camera_index=camera_index, threshold_config_path=threshold_config_path)
        self.dominant_hand = "Right" if str(dominant_hand or "Right").lower().startswith("r") else "Left"
        self.profile_name = str(profile_name or "default")
        self.profile_path = Path(profile_path)
        self.enable_shape_snap = True

        # Temporal grammar gates (frames) to reduce accidental gesture triggers.
        self.pinch_confirm_frames = 2
        self.undo_pose_frames = 4
        self.tool_pose_frames = 5
        self.color_pose_frames = 3
        self.clear_pose_frames = 7

        # Relax peace/undo split for real-world hands and webcams.
        self.undo_finger_gap_ratio = 0.20
        self.peace_finger_gap_ratio = 0.22

        # Next-level drawing features.
        self.pressure_enabled = True
        self.layer_count = 3
        self.active_layer = 0
        self.layer_visible = [True] * self.layer_count
        self.isolate_active_layer = False
        self.layer_canvases: List[np.ndarray] = []

        self.clear_pose_count = 0
        self.mode_name = "NEXT-GEN"
        self.color_flash_until = 0.0
        self.show_help_overlay = False
        self.event_log: List[Dict[str, Any]] = []
        self.event_counts: Dict[str, int] = {}

        # Performance mode / runtime instrumentation.
        self.target_fps = int(target_fps) if target_fps is not None else 0
        self.lightweight_render = bool(lightweight_render) if lightweight_render is not None else False
        self.frame_times: deque[float] = deque(maxlen=40)
        self.avg_fps = 0.0
        self.last_frame_end = 0.0

        # Optional ONNX gesture head.
        self.onnx_gesture_model = onnx_gesture_model or ""
        self.onnx_min_confidence = float(onnx_min_confidence)
        self.gesture_head = OnnxGestureHead(
            model_path=self.onnx_gesture_model,
            min_confidence=self.onnx_min_confidence,
        )

        # Allow persisted per-camera profile to override defaults.
        self._load_profile(self.profile_name, silent=True)

    @staticmethod
    def _segment_style_for(tool: str, speed: float, color: Tuple[int, int, int]) -> Tuple[Tuple[int, int, int], int, float]:
        if tool == "eraser":
            thickness = int(np.clip(38 + min(speed, 3000.0) / 160.0, 24, 72))
            return (0, 0, 0), thickness, 1.0
        if tool == "highlighter":
            thickness = int(np.clip(26 - min(speed, 2800.0) / 420.0, 12, 30))
            return color, thickness, 0.25
        if tool == "line":
            return color, 5, 1.0
        thickness = int(np.clip(12 - min(speed, 2500.0) / 380.0, 3, 15))
        return color, thickness, 1.0

    def _two_finger_spread_metrics(self, landmarks) -> Tuple[float, float]:
        tip_gap = float(np.linalg.norm(_pt(landmarks, 8) - _pt(landmarks, 12)))
        pip_gap = float(np.linalg.norm(_pt(landmarks, 6) - _pt(landmarks, 10)))
        pip_gap = max(pip_gap, 1e-6)
        tip_to_pip = tip_gap / pip_gap
        tip_norm = tip_gap / max(float(np.linalg.norm(_pt(landmarks, 0) - _pt(landmarks, 9))), 1e-6)
        return tip_to_pip, tip_norm

    def _is_peace(self, fingers: List[int], landmarks) -> bool:
        if not self._is_two_finger_pose(fingers):
            return False
        tip_to_pip, tip_norm = self._two_finger_spread_metrics(landmarks)
        return bool(tip_to_pip >= 1.16 and tip_norm >= self.peace_finger_gap_ratio)

    def _is_two_finger_undo(self, fingers: List[int], landmarks) -> bool:
        if not self._is_two_finger_pose(fingers):
            return False
        tip_to_pip, tip_norm = self._two_finger_spread_metrics(landmarks)
        return bool(tip_to_pip <= 1.10 and tip_norm <= self.undo_finger_gap_ratio)

    @staticmethod
    def _conf_ramp(value: float, lo: float, hi: float) -> float:
        if hi <= lo:
            return 0.0
        return float(_clamp((value - lo) / (hi - lo), 0.0, 1.0))

    def _gesture_confidences(
        self,
        tip_to_pip: float,
        tip_norm: float,
        pinch_ratio: float,
        is_two_pose: bool,
    ) -> Tuple[float, float]:
        if not is_two_pose:
            return 0.0, 0.0
        anti_pinch = self._conf_ramp(pinch_ratio, self.pinch_press_ratio + 0.02, self.pinch_release_ratio + 0.08)

        undo_spread = 1.0 - self._conf_ramp(tip_to_pip, 1.02, 1.16)
        undo_gap = 1.0 - self._conf_ramp(tip_norm, self.undo_finger_gap_ratio, self.peace_finger_gap_ratio + 0.08)
        undo_conf = float(_clamp(undo_spread * undo_gap * anti_pinch, 0.0, 1.0))

        peace_spread = self._conf_ramp(tip_to_pip, 1.06, 1.30)
        peace_gap = self._conf_ramp(tip_norm, self.undo_finger_gap_ratio + 0.02, self.peace_finger_gap_ratio + 0.10)
        peace_conf = float(_clamp(peace_spread * peace_gap * anti_pinch, 0.0, 1.0))
        return peace_conf, undo_conf

    def _onnx_override(
        self,
        fingers: List[int],
        pinch_ratio: float,
        tip_to_pip: float,
        tip_norm: float,
        peace_conf: float,
        undo_conf: float,
        open_palm: bool,
        three: bool,
    ) -> Tuple[bool, bool, bool, bool, float]:
        if not self.gesture_head.enabled:
            return False, False, False, False, 0.0
        try:
            features = np.array(
                [
                    float(pinch_ratio),
                    float(tip_to_pip),
                    float(tip_norm),
                    float(sum(fingers[1:])),
                    float(peace_conf),
                    float(undo_conf),
                    1.0 if open_palm else 0.0,
                    1.0 if three else 0.0,
                ],
                dtype=np.float32,
            )
            pred = self.gesture_head.infer(features)
            if pred is None:
                return False, False, False, False, 0.0
            label = pred.label.lower().strip()
            conf = float(pred.confidence)
            return (
                label == "peace",
                label == "undo",
                label == "tool",
                label == "clear",
                conf,
            )
        except Exception:
            return False, False, False, False, 0.0

    def _draw_confidence_bars(self, out: np.ndarray, hand_infos: List[Dict[str, object]]) -> None:
        h, w = out.shape[:2]
        x = max(10, w - 220)
        y = 44
        for idx, info in enumerate(hand_infos[:2]):
            label = str(info.get("label", f"H{idx}"))
            peace_conf = float(info.get("peace_conf", 0.0))
            undo_conf = float(info.get("undo_conf", 0.0))
            y0 = y + idx * 48

            cv2.putText(out, f"{label} peace", (x, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 235, 255), 1)
            cv2.rectangle(out, (x, y0 + 6), (x + 92, y0 + 16), (65, 65, 65), -1)
            cv2.rectangle(out, (x, y0 + 6), (x + int(92 * peace_conf), y0 + 16), (0, 220, 255), -1)

            cv2.putText(out, "undo", (x + 100, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (200, 235, 255), 1)
            cv2.rectangle(out, (x + 100, y0 + 6), (x + 192, y0 + 16), (65, 65, 65), -1)
            cv2.rectangle(out, (x + 100, y0 + 6), (x + 100 + int(92 * undo_conf), y0 + 16), (255, 180, 0), -1)

    def _gesture_gate(self, state: Dict[str, object], key: str, active: bool, min_frames: int) -> bool:
        counts = state.setdefault("gesture_counts", {})
        latches = state.setdefault("gesture_latch", {})
        if not isinstance(counts, dict) or not isinstance(latches, dict):
            state["gesture_counts"] = {}
            state["gesture_latch"] = {}
            counts = state["gesture_counts"]
            latches = state["gesture_latch"]

        if not active:
            prev = int(counts.get(key, 0))
            counts[key] = max(prev - 1, 0)
            if int(counts[key]) == 0:
                latches[key] = False
            return False

        counts[key] = int(counts.get(key, 0)) + 1
        ready = int(counts[key]) >= int(min_frames)
        if ready and not bool(latches.get(key, False)):
            latches[key] = True
            return True
        return False

    def _select_draw_label(self, hand_infos: List[Dict[str, object]]) -> Optional[str]:
        if not hand_infos:
            return None
        for info in hand_infos:
            raw = str(info.get("raw_label", ""))
            if raw == self.dominant_hand:
                return str(info["label"])
        return str(hand_infos[0]["label"])

    def _profile_key(self, profile_name: Optional[str] = None) -> str:
        name = str(profile_name or self.profile_name or "default").strip() or "default"
        return f"cam{int(self.camera.camera_index)}::{name}"

    def _read_profiles(self) -> Dict[str, Any]:
        if not self.profile_path.exists():
            return {"version": 1, "profiles": {}}
        try:
            with open(self.profile_path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            if not isinstance(payload, dict):
                return {"version": 1, "profiles": {}}
            profiles = payload.get("profiles", {})
            if not isinstance(profiles, dict):
                profiles = {}
            return {"version": int(payload.get("version", 1)), "profiles": profiles}
        except Exception:
            return {"version": 1, "profiles": {}}

    def _write_profiles(self, payload: Dict[str, Any]) -> None:
        self.profile_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.profile_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def _profile_snapshot(self) -> Dict[str, Any]:
        return {
            "updated_at": datetime.now().isoformat(timespec="seconds"),
            "camera_index": int(self.camera.camera_index),
            "dominant_hand": str(self.dominant_hand),
            "thresholds": {
                "pinch_press_ratio": float(self.pinch_press_ratio),
                "pinch_release_ratio": float(self.pinch_release_ratio),
                "undo_hold_sec": float(self.undo_hold_sec),
                "clear_hold_sec": float(self.clear_hold_sec),
            },
            "gates": {
                "pinch_confirm_frames": int(self.pinch_confirm_frames),
                "undo_pose_frames": int(self.undo_pose_frames),
                "tool_pose_frames": int(self.tool_pose_frames),
                "color_pose_frames": int(self.color_pose_frames),
                "clear_pose_frames": int(self.clear_pose_frames),
                "undo_finger_gap_ratio": float(self.undo_finger_gap_ratio),
                "peace_finger_gap_ratio": float(self.peace_finger_gap_ratio),
            },
            "render": {
                "enable_shape_snap": bool(self.enable_shape_snap),
                "pressure_enabled": bool(self.pressure_enabled),
                "target_fps": int(self.target_fps),
                "lightweight_render": bool(self.lightweight_render),
            },
        }

    def _apply_profile(self, profile: Dict[str, Any]) -> None:
        if not isinstance(profile, dict):
            return
        dominant = profile.get("dominant_hand")
        if isinstance(dominant, str) and dominant.strip():
            self.dominant_hand = "Right" if dominant.lower().startswith("r") else "Left"

        thresholds = profile.get("thresholds", {})
        if isinstance(thresholds, dict):
            self.pinch_press_ratio = float(_clamp(thresholds.get("pinch_press_ratio", self.pinch_press_ratio), 0.12, 0.85))
            self.pinch_release_ratio = float(
                _clamp(thresholds.get("pinch_release_ratio", self.pinch_release_ratio), self.pinch_press_ratio + 0.03, 1.0)
            )
            self.undo_hold_sec = float(_clamp(thresholds.get("undo_hold_sec", self.undo_hold_sec), 0.25, 1.6))
            self.clear_hold_sec = float(_clamp(thresholds.get("clear_hold_sec", self.clear_hold_sec), 0.45, 3.5))
            self.pinch_toggle_min_ratio = max(0.08, self.pinch_press_ratio * 0.86)

        gates = profile.get("gates", {})
        if isinstance(gates, dict):
            self.pinch_confirm_frames = int(_clamp(gates.get("pinch_confirm_frames", self.pinch_confirm_frames), 1, 8))
            self.undo_pose_frames = int(_clamp(gates.get("undo_pose_frames", self.undo_pose_frames), 1, 15))
            self.tool_pose_frames = int(_clamp(gates.get("tool_pose_frames", self.tool_pose_frames), 1, 15))
            self.color_pose_frames = int(_clamp(gates.get("color_pose_frames", self.color_pose_frames), 1, 15))
            self.clear_pose_frames = int(_clamp(gates.get("clear_pose_frames", self.clear_pose_frames), 1, 20))
            self.undo_finger_gap_ratio = float(_clamp(gates.get("undo_finger_gap_ratio", self.undo_finger_gap_ratio), 0.10, 0.40))
            self.peace_finger_gap_ratio = float(_clamp(gates.get("peace_finger_gap_ratio", self.peace_finger_gap_ratio), 0.12, 0.50))

        render = profile.get("render", {})
        if isinstance(render, dict):
            self.enable_shape_snap = bool(render.get("enable_shape_snap", self.enable_shape_snap))
            self.pressure_enabled = bool(render.get("pressure_enabled", self.pressure_enabled))
            self.target_fps = int(_clamp(render.get("target_fps", self.target_fps), 0, 120))
            self.lightweight_render = bool(render.get("lightweight_render", self.lightweight_render))

    def _save_profile(self, profile_name: Optional[str] = None, silent: bool = False) -> bool:
        key = self._profile_key(profile_name)
        payload = self._read_profiles()
        profiles = payload.setdefault("profiles", {})
        if not isinstance(profiles, dict):
            profiles = {}
            payload["profiles"] = profiles
        profiles[key] = self._profile_snapshot()
        self._write_profiles(payload)
        if not silent:
            print(f"Saved profile: {key} -> {self.profile_path}")
        return True

    def _load_profile(self, profile_name: Optional[str] = None, silent: bool = False) -> bool:
        key = self._profile_key(profile_name)
        payload = self._read_profiles()
        profiles = payload.get("profiles", {})
        if not isinstance(profiles, dict) or key not in profiles:
            if not silent:
                print(f"Profile not found: {key}")
            return False
        profile = profiles.get(key)
        if not isinstance(profile, dict):
            return False
        self._apply_profile(profile)
        if not silent:
            print(f"Loaded profile: {key}")
        return True

    def _list_camera_profiles(self) -> List[str]:
        prefix = f"cam{int(self.camera.camera_index)}::"
        payload = self._read_profiles()
        profiles = payload.get("profiles", {})
        if not isinstance(profiles, dict):
            return []
        names = [k[len(prefix):] for k in profiles.keys() if isinstance(k, str) and k.startswith(prefix)]
        names = sorted(set([n for n in names if n]))
        return names

    def _switch_profile(self, step: int) -> Optional[str]:
        names = self._list_camera_profiles()
        if self.profile_name not in names:
            names.append(self.profile_name)
            names = sorted(set(names))
        if not names:
            return None
        idx = names.index(self.profile_name) if self.profile_name in names else 0
        idx = (idx + int(step)) % len(names)
        target = names[idx]
        if target == self.profile_name:
            return target
        if self._load_profile(target, silent=False):
            self.profile_name = target
            return target
        return None

    def _emit_event(self, name: str, now: Optional[float] = None, **payload: Any) -> None:
        n = str(name).strip().lower()
        ts = float(now if now is not None else time.time())
        self.event_log.append({"t": ts, "event": n, **payload})
        self.event_counts[n] = int(self.event_counts.get(n, 0)) + 1

    @staticmethod
    def _draw_segment_to(
        target: np.ndarray,
        p1: Tuple[int, int],
        p2: Tuple[int, int],
        color: Tuple[int, int, int],
        thickness: int,
        alpha: float,
    ) -> None:
        if alpha >= 0.99:
            cv2.line(target, p1, p2, color, thickness)
            return
        overlay = target.copy()
        cv2.line(overlay, p1, p2, color, thickness)
        cv2.addWeighted(overlay, alpha, target, 1.0 - alpha, 0, target)

    def _ensure_layer_buffers(self, shape: Tuple[int, int, int]) -> None:
        if self.layer_canvases and self.layer_canvases[0].shape == shape:
            return
        self.layer_canvases = [np.zeros(shape, dtype=np.uint8) for _ in range(self.layer_count)]
        if self.canvas is None:
            self.canvas = np.zeros(shape, dtype=np.uint8)

    def _is_layer_visible(self, idx: int) -> bool:
        if idx < 0 or idx >= self.layer_count:
            return False
        if self.isolate_active_layer:
            return idx == self.active_layer
        return bool(self.layer_visible[idx])

    def _compose_visible_canvas(self) -> None:
        if self.canvas is None or not self.layer_canvases:
            return
        self.canvas[:] = 0
        for i, layer in enumerate(self.layer_canvases):
            if not self._is_layer_visible(i):
                continue
            gray = cv2.cvtColor(layer, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
            bg = cv2.bitwise_and(self.canvas, self.canvas, mask=cv2.bitwise_not(mask))
            fg = cv2.bitwise_and(layer, layer, mask=mask)
            self.canvas[:] = cv2.add(bg, fg)

    def _set_active_layer(self, idx: int) -> None:
        self.active_layer = int(idx) % self.layer_count
        print(f"Active layer -> {self.active_layer + 1}/{self.layer_count}")
        self._compose_visible_canvas()

    def _apply_color_to_open_strokes(self) -> None:
        color = (int(self.current_color[0]), int(self.current_color[1]), int(self.current_color[2]))
        for state in self.hand_states.values():
            stroke = state.get("current_stroke")
            if not isinstance(stroke, dict):
                continue
            tool = str(stroke.get("tool", "brush"))
            if tool == "eraser":
                continue
            stroke["color_bgr"] = [color[0], color[1], color[2]]

    def _cycle_color(self, now: float) -> None:
        self.color_index = (self.color_index + 1) % len(self.colors)
        self.last_color_change = now
        self.color_flash_until = now + 0.5
        self._apply_color_to_open_strokes()
        self._emit_event("color_cycle", now=now, color_index=int(self.color_index))

    def _toggle_active_layer_visibility(self) -> None:
        self.layer_visible[self.active_layer] = not bool(self.layer_visible[self.active_layer])
        state = "ON" if self.layer_visible[self.active_layer] else "OFF"
        print(f"Layer {self.active_layer + 1} visibility -> {state}")
        self._compose_visible_canvas()

    def _toggle_layer_isolation(self) -> None:
        self.isolate_active_layer = not self.isolate_active_layer
        mode = "ISOLATE" if self.isolate_active_layer else "ALL"
        print(f"Layer display mode -> {mode}")
        self._compose_visible_canvas()

    def _depth_pressure(self, state: Dict[str, object], landmarks) -> float:
        depth_buf = state.get("depth_buf")
        if not isinstance(depth_buf, deque):
            depth_buf = deque(maxlen=7)
            state["depth_buf"] = depth_buf

        # Relative depth (index tip vs index MCP) is more robust than absolute z.
        rel_z = float(landmarks[5].z - landmarks[8].z)
        depth_buf.append(rel_z)
        rel_smooth = float(np.mean(np.asarray(depth_buf, dtype=np.float32)))
        pressure = 1.0 + rel_smooth * 8.0
        return float(_clamp(pressure, 0.65, 1.90))

    def _draw_segment(self, p1: Tuple[int, int], p2: Tuple[int, int], color: Tuple[int, int, int], thickness: int, alpha: float) -> None:
        if self.canvas is None:
            return
        if self.layer_canvases:
            target = self.layer_canvases[self.active_layer]
            self._draw_segment_to(target, p1, p2, color, thickness, alpha)
            self._compose_visible_canvas()
            return
        super()._draw_segment(p1, p2, color, thickness, alpha)

    @staticmethod
    def _moving_average(points: np.ndarray, window: int = 5) -> np.ndarray:
        if len(points) <= 2:
            return points
        w = max(3, int(window))
        if w % 2 == 0:
            w += 1
        pad = w // 2
        padded = np.pad(points, ((pad, pad), (0, 0)), mode="edge")
        kernel = np.ones((w,), dtype=np.float32) / float(w)
        xs = np.convolve(padded[:, 0], kernel, mode="valid")
        ys = np.convolve(padded[:, 1], kernel, mode="valid")
        return np.stack([xs, ys], axis=1).astype(np.float32)

    @staticmethod
    def _stroke_points_to_array(stroke: Dict[str, object]) -> np.ndarray:
        pts = stroke.get("points", [])
        if not isinstance(pts, list):
            return np.zeros((0, 2), dtype=np.float32)
        out: List[Tuple[float, float]] = []
        for p in pts:
            if isinstance(p, dict) and "x" in p and "y" in p:
                out.append((float(p["x"]), float(p["y"])))
        if not out:
            return np.zeros((0, 2), dtype=np.float32)
        return np.asarray(out, dtype=np.float32)

    @staticmethod
    def _array_to_points(stroke: Dict[str, object], points: np.ndarray) -> None:
        old_points = stroke.get("points", [])
        default_thickness = 4
        if isinstance(old_points, list) and old_points:
            try:
                default_thickness = int(np.mean([int(p.get("thickness", 4)) for p in old_points if isinstance(p, dict)]))
            except Exception:
                default_thickness = 4
        default_thickness = int(_clamp(default_thickness, 2, 80))
        now = time.time()
        rebuilt = []
        for i, p in enumerate(points):
            rebuilt.append(
                {
                    "x": int(round(float(p[0]))),
                    "y": int(round(float(p[1]))),
                    "thickness": default_thickness,
                    "t": now + i * 0.005,
                }
            )
        stroke["points"] = rebuilt

    def _begin_stroke(
        self,
        label: str,
        tool: str,
        p: Tuple[int, int],
        color: Tuple[int, int, int],
        thickness: int,
        alpha: float,
    ) -> Dict[str, object]:
        stroke = super()._begin_stroke(label, tool, p, color, thickness, alpha)
        stroke["layer"] = int(self.active_layer)
        return stroke

    @staticmethod
    def _shape_line(points: np.ndarray) -> Optional[np.ndarray]:
        if len(points) < 6:
            return None
        line = cv2.fitLine(points.astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        vx, vy, x0, y0 = float(line[0]), float(line[1]), float(line[2]), float(line[3])
        direction = np.array([vx, vy], dtype=np.float32)
        proj = (points - np.array([x0, y0], dtype=np.float32)) @ direction
        p1 = np.array([x0, y0], dtype=np.float32) + direction * np.min(proj)
        p2 = np.array([x0, y0], dtype=np.float32) + direction * np.max(proj)
        length = float(np.linalg.norm(p2 - p1))
        if length < 45.0:
            return None
        dist = np.abs((points[:, 0] - x0) * vy - (points[:, 1] - y0) * vx)
        if float(np.mean(dist)) > 3.5:
            return None
        return np.vstack([p1, p2]).astype(np.float32)

    @staticmethod
    def _shape_rectangle(points: np.ndarray) -> Optional[np.ndarray]:
        if len(points) < 8:
            return None
        contour = points.astype(np.float32).reshape(-1, 1, 2)
        peri = float(cv2.arcLength(contour, True))
        approx = cv2.approxPolyDP(contour, 0.03 * peri, True)
        if len(approx) != 4:
            return None
        area = float(abs(cv2.contourArea(approx)))
        if area < 1200.0:
            return None
        rect = cv2.minAreaRect(points.astype(np.float32))
        box = cv2.boxPoints(rect)
        box = np.vstack([box, box[0]])
        return box.astype(np.float32)

    @staticmethod
    def _shape_circle(points: np.ndarray) -> Optional[np.ndarray]:
        if len(points) < 12:
            return None
        center, radius = cv2.minEnclosingCircle(points.astype(np.float32))
        if radius < 18.0:
            return None
        center_np = np.array([center[0], center[1]], dtype=np.float32)
        dist = np.linalg.norm(points - center_np, axis=1)
        rel_err = float(np.mean(np.abs(dist - radius)) / max(radius, 1.0))
        if rel_err > 0.15:
            return None
        theta = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False, dtype=np.float32)
        circ = np.stack(
            [center_np[0] + radius * np.cos(theta), center_np[1] + radius * np.sin(theta)],
            axis=1,
        )
        circ = np.vstack([circ, circ[0]])
        return circ.astype(np.float32)

    def _beautify_stroke(self, stroke: Dict[str, object]) -> None:
        tool = str(stroke.get("tool", "brush"))
        if tool in {"eraser", "line"}:
            return
        points = self._stroke_points_to_array(stroke)
        if len(points) < 4:
            return

        smooth = self._moving_average(points, window=5)
        diag = float(np.linalg.norm(np.max(smooth, axis=0) - np.min(smooth, axis=0)))
        closed = bool(np.linalg.norm(smooth[0] - smooth[-1]) <= max(18.0, diag * 0.12))

        snapped: Optional[np.ndarray] = None
        shape = "polyline"

        if self.enable_shape_snap:
            if closed:
                snapped = self._shape_rectangle(smooth)
                if snapped is not None:
                    shape = "rectangle"
                if snapped is None:
                    snapped = self._shape_circle(smooth)
                    if snapped is not None:
                        shape = "circle"
            if snapped is None:
                line = self._shape_line(smooth)
                if line is not None:
                    snapped = line
                    shape = "line"

        if snapped is None:
            contour = smooth.astype(np.float32).reshape(-1, 1, 2)
            epsilon = max(1.4, 0.008 * float(cv2.arcLength(contour, closed)))
            approx = cv2.approxPolyDP(contour, epsilon, closed).reshape(-1, 2)
            if len(approx) >= 2:
                snapped = approx.astype(np.float32)
            else:
                snapped = smooth.astype(np.float32)

        self._array_to_points(stroke, snapped)
        stroke["shape"] = shape
        stroke["beautified"] = True

    def _finalize_stroke(self, state: Dict[str, object]) -> None:
        stroke = state.get("current_stroke")
        if stroke is None or not isinstance(stroke, dict):
            state["line_anchor"] = None
            state["line_preview"] = None
            return

        tool = str(stroke.get("tool", self.current_tool))
        points = stroke.get("points")
        if not isinstance(points, list):
            points = []

        if tool == "line":
            anchor = state.get("line_anchor")
            preview = state.get("line_preview")
            if isinstance(anchor, tuple) and isinstance(preview, tuple):
                color_raw = stroke.get("color_bgr", [0, 255, 0])
                color = (int(color_raw[0]), int(color_raw[1]), int(color_raw[2]))
                alpha = float(stroke.get("alpha", 1.0))
                thickness = int(points[-1].get("thickness", 4)) if points else 4
                layer_idx = int(stroke.get("layer", self.active_layer))
                if self.layer_canvases:
                    layer_idx = max(0, min(layer_idx, self.layer_count - 1))
                    target = self.layer_canvases[layer_idx]
                    self._draw_segment_to(target, anchor, preview, color, thickness, alpha)
                    self._compose_visible_canvas()
                else:
                    self._draw_segment(anchor, preview, color, thickness, alpha)
                self._append_stroke_point(stroke, preview, thickness)

        points = stroke.get("points")
        if isinstance(points, list) and len(points) >= 2:
            if "layer" not in stroke:
                stroke["layer"] = int(self.active_layer)
            self._beautify_stroke(stroke)
            self.strokes.append(copy.deepcopy(stroke))
            self._redraw_from_strokes()
            self._snapshot()

        state["current_stroke"] = None
        state["line_anchor"] = None
        state["line_preview"] = None

    def _redraw_from_strokes(self) -> None:
        if self.canvas is None:
            return
        self._ensure_layer_buffers(self.canvas.shape)
        for layer in self.layer_canvases:
            layer[:] = 0

        for stroke in self.strokes:
            pts = stroke.get("points", [])
            if not isinstance(pts, list) or len(pts) < 2:
                continue
            c = stroke.get("color_bgr", [0, 255, 0])
            color = (int(c[0]), int(c[1]), int(c[2]))
            alpha = float(stroke.get("alpha", 1.0))
            layer_idx = int(stroke.get("layer", 0))
            layer_idx = max(0, min(layer_idx, self.layer_count - 1))
            target = self.layer_canvases[layer_idx]
            for i in range(1, len(pts)):
                p1 = (int(pts[i - 1]["x"]), int(pts[i - 1]["y"]))
                p2 = (int(pts[i]["x"]), int(pts[i]["y"]))
                thickness = int(pts[i].get("thickness", 4))
                self._draw_segment_to(target, p1, p2, color, thickness, alpha)

        self._compose_visible_canvas()

    def _draw_step(self, state: Dict[str, object], label: str, point: Tuple[int, int], now: float, pressure: float = 1.0) -> None:
        if self.replay_active:
            return

        last_point = state.get("last_point")
        last_time = float(state.get("last_time", 0.0))

        if last_point is None:
            color, thickness, alpha = self._segment_style_for(self.current_tool, 0.0, self.current_color)
            if self.pressure_enabled and self.current_tool in {"brush", "highlighter"}:
                thickness = int(_clamp(round(thickness * pressure), 2, 48))
            state["current_stroke"] = self._begin_stroke(label, self.current_tool, point, color, thickness, alpha)
            if self.current_tool == "line":
                state["line_anchor"] = point
                state["line_preview"] = point
            state["last_point"] = point
            state["last_time"] = now
            return

        stroke = state.get("current_stroke")
        stroke_tool = self.current_tool
        stroke_color = self.current_color
        if isinstance(stroke, dict):
            stroke_tool = str(stroke.get("tool", self.current_tool))
            c = stroke.get("color_bgr", list(self.current_color))
            stroke_color = (int(c[0]), int(c[1]), int(c[2]))

        dt = max(now - last_time, 1e-6)
        dist = float(np.linalg.norm(np.array(point, dtype=np.float32) - np.array(last_point, dtype=np.float32)))
        if dist < self.min_segment_px:
            return
        if dist > self.max_segment_px:
            state["last_point"] = point
            state["last_time"] = now
            return

        speed = dist / dt
        color, thickness, alpha = self._segment_style_for(stroke_tool, speed, stroke_color)
        if self.pressure_enabled and stroke_tool in {"brush", "highlighter"}:
            thickness = int(_clamp(round(thickness * pressure), 2, 48))
        if stroke_tool == "line":
            state["line_preview"] = point
        else:
            stroke_layer = int(stroke.get("layer", self.active_layer)) if isinstance(stroke, dict) else self.active_layer
            if self.layer_canvases:
                stroke_layer = max(0, min(stroke_layer, self.layer_count - 1))
                target = self.layer_canvases[stroke_layer]
                self._draw_segment_to(target, last_point, point, color, thickness, alpha)
                self._compose_visible_canvas()
            else:
                self._draw_segment(last_point, point, color, thickness, alpha)
            if isinstance(stroke, dict):
                self._append_stroke_point(stroke, point, thickness)
        state["last_point"] = point
        state["last_time"] = now

    def _reset_missing_hand_states(self, current_labels: List[str], now: float) -> None:
        stale: List[str] = []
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
                stale.append(label)

        for label in stale:
            self.hand_states.pop(label, None)

    def _clear_canvas(self) -> None:
        if self.layer_canvases:
            for layer in self.layer_canvases:
                layer[:] = 0
        if self.canvas is not None:
            self.canvas[:] = 0
        self.strokes = []
        self._snapshot()
        self._emit_event("clear_canvas")

    def _restore_snapshot(self, snap: Tuple[np.ndarray, List[Dict[str, object]]]) -> None:
        self.canvas = snap[0].copy()
        self.strokes = copy.deepcopy(snap[1])
        self._redraw_from_strokes()

    def _draw_help_overlay(self, out: np.ndarray) -> None:
        h, w = out.shape[:2]
        panel_w = min(430, max(320, int(w * 0.42)))
        panel_h = min(h - 20, 420)
        x0 = w - panel_w - 10
        y0 = 10
        x1 = w - 10
        y1 = y0 + panel_h

        overlay = out.copy()
        cv2.rectangle(overlay, (x0, y0), (x1, y1), (18, 20, 26), -1)
        cv2.addWeighted(overlay, 0.72, out, 0.28, 0.0, out)
        cv2.rectangle(out, (x0, y0), (x1, y1), (120, 145, 170), 1)

        lines = [
            "NEXT-GEN QUICK REFERENCE",
            "Keys: 1/2/3/4 tool | v color | u/r undo/redo",
            "      z/x layer | b vis | m isolate | h hand",
            "      n snap | d debug | t reload | s save",
            "      o/i save-load profile | [/ ] switch profile",
            "      y lightweight | f fps limiter",
            "Gestures:",
            "  Pinch draw hand: pen up/down",
            "  Peace sign (V spread): color cycle",
            "  Two-finger close hold: undo",
            "  Three fingers: tool cycle",
            "  Open palm hold: clear",
            "Tips: keep hand centered and well lit",
            "Press k to hide this panel",
        ]
        for i, text in enumerate(lines):
            color = (235, 245, 255) if i == 0 else (200, 225, 245)
            scale = 0.52 if i == 0 else 0.44
            thickness = 2 if i == 0 else 1
            cv2.putText(
                out,
                text,
                (x0 + 10, y0 + 24 + i * 26),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                color,
                thickness,
                cv2.LINE_AA,
            )

    def run(self) -> None:
        if not self.camera.start():
            print("Error: could not open webcam.")
            return

        print("=" * 72)
        print("Next-Gen Air Writing")
        print("=" * 72)
        print(f"Profile: {self._profile_key(self.profile_name)}")
        print(f"Dominant draw hand: {self.dominant_hand}")
        print("Features: shape snapping + bimanual roles + temporal grammar + pressure + layers")
        print("Keys: 1/2/3/4 tools | h switch draw hand | n toggle shape snap | v cycle color")
        print("      z/x prev/next layer | b toggle layer vis | m isolate layer")
        print("      d debug | t reload thresholds | u/r undo/redo | s save | k help | q quit")
        print("      o save profile | i reload profile | [/] switch profile")
        print("      y toggle lightweight render | f cycle FPS limiter")
        print(
            f"Performance: target_fps={self.target_fps if self.target_fps > 0 else 'unlimited'} "
            f"lightweight={'on' if self.lightweight_render else 'off'} "
            f"onnx={'on' if self.gesture_head.enabled else 'off'}"
        )
        if self.gesture_head.last_error and self.onnx_gesture_model:
            print(f"ONNX warning: {self.gesture_head.last_error}")
        self.last_frame_end = time.time()

        while True:
            frame_loop_start = time.time()
            ok, frame = self.camera.read()
            if not ok or frame is None:
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            if self.canvas is None:
                self.canvas = np.zeros_like(frame)
                self._ensure_layer_buffers(self.canvas.shape)
                self._snapshot()

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb)
            now = time.time()

            hand_infos: List[Dict[str, object]] = []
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

                    state = self._get_hand_state(label)
                    state["last_seen"] = now
                    state["missing_since"] = None

                    lm = hand_landmarks.landmark
                    fingers = self._finger_status(lm)
                    open_palm = self._is_open_palm(fingers)
                    peace = self._is_peace(fingers, lm)
                    three = self._is_three_fingers(fingers)
                    two_finger = self._is_two_finger_undo(fingers, lm)
                    finger_gap = self._finger_gap_ratio(lm)
                    tip_to_pip, tip_norm = self._two_finger_spread_metrics(lm)
                    spread_ratio = tip_to_pip
                    pinch_ratio = _pinch_ratio(lm)
                    peace_conf, undo_conf = self._gesture_confidences(
                        tip_to_pip=tip_to_pip,
                        tip_norm=tip_norm,
                        pinch_ratio=pinch_ratio,
                        is_two_pose=self._is_two_finger_pose(fingers),
                    )
                    onnx_peace, onnx_undo, onnx_tool, onnx_clear, onnx_conf = self._onnx_override(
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
                    pinch_now = self._pinch(pinch_ratio, pinch_prev=pinch_prev)
                    pressure = self._depth_pressure(state, lm)
                    ix, iy = int(lm[8].x * w), int(lm[8].y * h)
                    point = self._smooth_point(state, (ix, iy))

                    open_palm_any = open_palm_any or open_palm
                    two_finger_any = two_finger_any or two_finger

                    hand_infos.append(
                        {
                            "label": label,
                            "raw_label": raw_label,
                            "state": state,
                            "lm": lm,
                            "fingers": fingers,
                            "open_palm": open_palm,
                            "peace": peace,
                            "three": three,
                            "two_finger": two_finger,
                            "peace_conf": peace_conf,
                            "undo_conf": undo_conf,
                            "finger_gap": finger_gap,
                            "spread_ratio": spread_ratio,
                            "pinch_ratio": pinch_ratio,
                            "pinch_prev": pinch_prev,
                            "pinch_now": pinch_now,
                            "pressure": pressure,
                            "onnx_conf": float(onnx_conf),
                            "point": point,
                            "index": idx,
                            "landmarks": hand_landmarks,
                        }
                    )

            draw_label = self._select_draw_label(hand_infos)
            current_labels = [str(info["label"]) for info in hand_infos]
            control_count = sum(1 for info in hand_infos if str(info["label"]) != draw_label)
            any_pen_down = any(bool(info["state"].get("pen_down", False)) for info in hand_infos)

            for info in hand_infos:
                label = str(info["label"])
                state = info["state"]
                role = "DRAW" if label == draw_label else "CTRL"
                pinch_now = bool(info["pinch_now"])
                pinch_prev = bool(info["pinch_prev"])
                pinch_ratio = float(info["pinch_ratio"])

                if role == "DRAW":
                    peace_draw = bool(info["peace"])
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
                        and int(state.get("pinch_frames", 0)) >= self.pinch_confirm_frames
                        and pinch_ratio <= self.pinch_toggle_min_ratio
                        and toggle_allowed
                    ):
                        state["pen_down"] = not bool(state.get("pen_down", False))
                        state["last_toggle"] = now
                        state["pinch_pending"] = False
                        self._emit_event("pen_toggle", now=now, hand=label, pen_down=bool(state["pen_down"]))
                        if not bool(state.get("pen_down", False)):
                            self._finalize_stroke(state)
                            state["last_point"] = None
                            state["last_time"] = 0.0
                    state["pinch_prev"] = pinch_now

                    if self._gesture_gate(state, "draw_color_pose", peace_draw, self.color_pose_frames) and (now - self.last_color_change) > 0.45:
                        self._cycle_color(now)

                    if bool(state.get("pen_down", False)):
                        self._draw_step(
                            state,
                            label=label,
                            point=info["point"],
                            now=now,
                            pressure=float(info.get("pressure", 1.0)),
                        )
                        state["gesture"] = "drawing"
                    else:
                        if state.get("current_stroke") is not None:
                            self._finalize_stroke(state)
                        state["last_point"] = None
                        state["last_time"] = 0.0
                        state["gesture"] = "idle"

                else:
                    if state.get("current_stroke") is not None:
                        self._finalize_stroke(state)
                    state["pen_down"] = False
                    state["last_point"] = None
                    state["last_time"] = 0.0
                    state["pinch_prev"] = pinch_now
                    state["pinch_pending"] = False

                    two_finger = bool(info["two_finger"])
                    peace = bool(info["peace"])
                    three = bool(info["three"])

                    # Undo: close two-finger pose, temporally confirmed, then held for undo_hold_sec.
                    undo_pose_started = self._gesture_gate(state, "undo_pose", two_finger, self.undo_pose_frames)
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
                        and (now - float(state.get("two_finger_start", now))) >= self.undo_hold_sec
                        and now > self.undo_cooldown_until
                    ):
                        self.undo()
                        self._emit_event("undo", now=now, hand=label)
                        self.undo_cooldown_until = now + 0.9
                        state["undo_fired"] = True

                    # Color and tool events require stable temporal windows.
                    if (
                        self._gesture_gate(state, "color_pose", peace, self.color_pose_frames)
                        and (now - self.last_color_change) > 0.45
                    ):
                        self._cycle_color(now)

                    if (
                        self._gesture_gate(state, "tool_pose", three, self.tool_pose_frames)
                        and (now - self.last_tool_change) > 0.55
                        and not any_pen_down
                    ):
                        self.tool_index = (self.tool_index + 1) % len(self.tools)
                        self.last_tool_change = now
                        self._emit_event("tool_cycle", now=now, tool=self.current_tool)

                    if two_finger:
                        state["gesture"] = "undo-hold"
                    elif peace:
                        state["gesture"] = "color-cycle"
                    elif three:
                        state["gesture"] = "tool-cycle"
                    elif bool(info["open_palm"]):
                        state["gesture"] = "open-palm"
                    else:
                        state["gesture"] = "control-idle"

            # Single-hand fallback: if only one hand present, allow color/tool gestures on draw hand when pen is up.
            if len(hand_infos) == 1 and draw_label is not None:
                info = hand_infos[0]
                state = info["state"]
                if not bool(state.get("pen_down", False)):
                    if (
                        self._gesture_gate(state, "single_color_pose", bool(info["peace"]), self.color_pose_frames)
                        and (now - self.last_color_change) > 0.45
                    ):
                        self._cycle_color(now)
                    if (
                        self._gesture_gate(state, "single_tool_pose", bool(info["three"]), self.tool_pose_frames)
                        and (now - self.last_tool_change) > 0.55
                    ):
                        self.tool_index = (self.tool_index + 1) % len(self.tools)
                        self.last_tool_change = now
                        self._emit_event("tool_cycle", now=now, tool=self.current_tool)

            any_pen_down = any(bool(self._get_hand_state(lbl).get("pen_down", False)) for lbl in current_labels)
            self._reset_missing_hand_states(current_labels=current_labels, now=now)

            # Clear requires stable open-palm temporal window and no active drawing.
            clear_pose = open_palm_any and (not any_pen_down) and (not two_finger_any)
            if clear_pose:
                self.clear_pose_count += 1
                if self.clear_pose_count >= self.clear_pose_frames:
                    if self.clear_hold_start is None:
                        self.clear_hold_start = now
                    elif now - self.clear_hold_start >= self.clear_hold_sec and (now - self.last_clear_time) > 1.5:
                        self._clear_canvas()
                        self.last_clear_time = now
                        self.clear_hold_start = None
            else:
                self.clear_pose_count = 0
                self.clear_hold_start = None

            display_canvas = self.canvas if not self.replay_active else (self.replay_canvas if self.replay_canvas is not None else self.canvas)
            if display_canvas is None:
                display_canvas = np.zeros_like(frame)

            if self.replay_active:
                self._step_replay(segments_per_frame=12)

            if self.lightweight_render:
                out = cv2.add(frame, display_canvas)
            else:
                canvas_gray = cv2.cvtColor(display_canvas, cv2.COLOR_BGR2GRAY)
                _, mask = cv2.threshold(canvas_gray, 8, 255, cv2.THRESH_BINARY)
                frame_bg = cv2.bitwise_and(frame, frame, mask=cv2.bitwise_not(mask))
                canvas_fg = cv2.bitwise_and(display_canvas, display_canvas, mask=mask)
                out = cv2.add(frame_bg, canvas_fg)

            # Live line preview only for draw hand.
            if draw_label is not None:
                draw_state = self._get_hand_state(draw_label)
                if self.current_tool == "line" and bool(draw_state.get("pen_down", False)):
                    a = draw_state.get("line_anchor")
                    b = draw_state.get("line_preview")
                    if isinstance(a, tuple) and isinstance(b, tuple):
                        cv2.line(out, a, b, self.current_color, 1)

            hold_progress = 0.0
            if self.clear_hold_start is not None:
                hold_progress = min((now - self.clear_hold_start) / self.clear_hold_sec, 1.0)
            cv2.rectangle(out, (10, h - 30), (210, h - 16), (80, 80, 80), -1)
            cv2.rectangle(out, (10, h - 30), (10 + int(200 * hold_progress), h - 16), (0, 180, 255), -1)

            cv2.putText(out, f"{self.mode_name} Tool={self.current_tool} Color={self.color_index}", (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 1)
            cv2.putText(out, f"Draw={self.dominant_hand} Snap={'ON' if self.enable_shape_snap else 'OFF'}", (10, h - 58), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (170, 245, 190), 1)
            vis = "".join("1" if self._is_layer_visible(i) else "0" for i in range(self.layer_count))
            cv2.putText(out, f"Layer={self.active_layer + 1}/{self.layer_count} Visible={vis}", (10, h - 76), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (170, 245, 190), 1)
            cv2.putText(out, f"Drops={self.camera.dropped_frames} Reinits={self.camera.reinit_count}", (340, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (180, 220, 255), 1)
            onnx_txt = "ONNX=ON" if self.gesture_head.enabled else "ONNX=OFF"
            fps_txt = f"FPS={self.avg_fps:.1f}" if self.avg_fps > 0 else "FPS=--"
            tgt_txt = f"TGT={self.target_fps}" if self.target_fps > 0 else "TGT=OFF"
            cv2.putText(
                out,
                f"{fps_txt} {tgt_txt} {'LW=ON' if self.lightweight_render else 'LW=OFF'} {onnx_txt}",
                (340, h - 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (200, 245, 230),
                1,
            )
            if now < self.color_flash_until:
                cv2.putText(out, "COLOR CHANGED", (w - 220, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2)

            self._draw_confidence_bars(out, hand_infos)

            if self.debug_overlay:
                if not hand_infos:
                    cv2.putText(out, "No hands detected", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)
                for ridx, info in enumerate(hand_infos):
                    label = str(info["label"])
                    state = info["state"]
                    role = "DRAW" if label == draw_label else "CTRL"
                    pinch_ratio = float(info["pinch_ratio"])
                    finger_gap = float(info.get("finger_gap", 0.0))
                    spread_ratio = float(info.get("spread_ratio", 0.0))
                    pressure = float(info.get("pressure", 1.0))
                    peace_conf = float(info.get("peace_conf", 0.0))
                    undo_conf = float(info.get("undo_conf", 0.0))
                    onnx_conf = float(info.get("onnx_conf", 0.0))
                    gesture = str(state.get("gesture", "idle"))
                    status = "DOWN" if bool(state.get("pen_down", False)) else "UP"
                    cv2.putText(
                        out,
                        (
                            f"{label} [{role}] {status} pinch={pinch_ratio:.2f} gap={finger_gap:.2f} "
                            f"spread={spread_ratio:.2f} p={pressure:.2f} peace={peace_conf:.2f} "
                            f"undo={undo_conf:.2f} onnx={onnx_conf:.2f} {gesture}"
                        ),
                        (10, 22 + ridx * 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.50,
                        (255, 250, 170),
                        1,
                    )
                cv2.putText(out, f"Control hands={control_count}", (w - 190, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 230, 255), 1)

            if self.show_help_overlay:
                self._draw_help_overlay(out)

            if self.replay_active:
                cv2.putText(out, "REPLAY MODE", (w - 190, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

            # Draw landmarks late so they are clearly visible.
            if not self.lightweight_render:
                for info in hand_infos:
                    self.mp_drawing.draw_landmarks(out, info["landmarks"], self.mp_hands.HAND_CONNECTIONS)

            cv2.imshow("Next-Gen Air Writing", out)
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
            if key == ord("v"):
                self._cycle_color(now)
            if key == ord("u"):
                self.undo()
                self._emit_event("undo", now=now, hand="keyboard")
            if key == ord("r"):
                self.redo()
                self._emit_event("redo", now=now, hand="keyboard")
            if key == ord("c"):
                self._clear_canvas()
            if key == ord("z"):
                self._set_active_layer(self.active_layer - 1)
            if key == ord("x"):
                self._set_active_layer(self.active_layer + 1)
            if key == ord("b"):
                self._toggle_active_layer_visibility()
            if key == ord("m"):
                self._toggle_layer_isolation()
            if key == ord("d"):
                self.debug_overlay = not self.debug_overlay
            if key == ord("t"):
                self._reload_thresholds()
            if key == ord("k"):
                self.show_help_overlay = not self.show_help_overlay
            if key == ord("h"):
                self.dominant_hand = "Left" if self.dominant_hand == "Right" else "Right"
            if key == ord("n"):
                self.enable_shape_snap = not self.enable_shape_snap
            if key == ord("y"):
                self.lightweight_render = not self.lightweight_render
                print(f"Lightweight render -> {'ON' if self.lightweight_render else 'OFF'}")
            if key == ord("f"):
                seq = [0, 15, 24, 30, 45]
                cur = self.target_fps if self.target_fps in seq else 0
                nxt = seq[(seq.index(cur) + 1) % len(seq)]
                self.target_fps = nxt
                print(f"Target FPS -> {self.target_fps if self.target_fps > 0 else 'OFF'}")
            if key == ord("o"):
                self._save_profile(self.profile_name, silent=False)
            if key == ord("i"):
                self._load_profile(self.profile_name, silent=False)
            if key == ord("["):
                self._switch_profile(step=-1)
            if key == ord("]"):
                self._switch_profile(step=1)
            if key == ord("s"):
                self._save_exports(datetime.now().strftime("%Y%m%d_%H%M%S"))
            if key == ord("l"):
                self._load_latest_session()
            if key == ord("p"):
                self._start_replay()

            frame_loop_end = time.time()
            if self.target_fps > 0:
                target_dt = 1.0 / float(self.target_fps)
                elapsed = frame_loop_end - frame_loop_start
                if elapsed < target_dt:
                    time.sleep(target_dt - elapsed)
                    frame_loop_end = time.time()

            dt = frame_loop_end - float(self.last_frame_end)
            if dt > 1e-6:
                self.frame_times.append(dt)
                mean_dt = float(np.mean(np.asarray(self.frame_times, dtype=np.float32)))
                self.avg_fps = 1.0 / mean_dt if mean_dt > 1e-6 else 0.0
            self.last_frame_end = frame_loop_end

        self.camera.release()
        cv2.destroyAllWindows()


def nextgen_air_writing(
    camera_index: int = 0,
    calibrate_first: bool = False,
    dominant_hand: str = "Right",
    profile_name: str = "default",
    target_fps: int = 0,
    lightweight_render: bool = False,
    onnx_gesture_model: Optional[str] = None,
    onnx_min_confidence: float = 0.62,
) -> None:
    if calibrate_first:
        tune_air_writing_thresholds(camera_index=camera_index)
    app = NextGenAirWriter(
        camera_index=camera_index,
        dominant_hand=dominant_hand,
        profile_name=profile_name,
        target_fps=target_fps,
        lightweight_render=lightweight_render,
        onnx_gesture_model=onnx_gesture_model,
        onnx_min_confidence=onnx_min_confidence,
    )
    app.run()
