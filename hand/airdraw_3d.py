import json
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .optical_flow import CameraRuntime, _clamp, _pinch_ratio, load_air_writing_thresholds


class AirDraw3DPrototype:
    """Prototype 3D air drawing using MediaPipe landmark depth."""

    def __init__(self, camera_index: int = 0):
        try:
            import mediapipe as mp
        except Exception as exc:  # pragma: no cover
            raise RuntimeError("mediapipe is required. Install with: pip install mediapipe") from exc

        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.65,
            min_tracking_confidence=0.60,
        )
        self.camera = CameraRuntime(camera_index=camera_index)
        self.export_dir = Path("Hand_Tracking_Optical_Flow") / "exports"
        self.export_dir.mkdir(parents=True, exist_ok=True)

        t = load_air_writing_thresholds()
        self.pinch_press_ratio = float(t["pinch_press_ratio"])
        self.pinch_release_ratio = float(t["pinch_release_ratio"])
        self.pinch_toggle_min_ratio = max(0.08, self.pinch_press_ratio * 0.86)

        self.pen_down = False
        self.pinch_prev = False
        self.last_toggle = 0.0
        self.depth_scale = 1.0
        self.max_points_per_stroke = 4096

        self.current_stroke: Optional[List[Dict[str, float]]] = None
        self.strokes: List[Dict[str, object]] = []
        self.smooth_buf: deque[Tuple[float, float, float]] = deque(maxlen=6)
        self.last_xyz: Optional[np.ndarray] = None

    @staticmethod
    def _smooth(buf: deque[Tuple[float, float, float]], xyz: np.ndarray) -> np.ndarray:
        buf.append((float(xyz[0]), float(xyz[1]), float(xyz[2])))
        arr = np.asarray(buf, dtype=np.float32)
        w = np.arange(1, len(arr) + 1, dtype=np.float32)
        w /= np.sum(w)
        return np.sum(arr * w[:, None], axis=0)

    @staticmethod
    def _pad4(data: bytes) -> bytes:
        pad = (-len(data)) % 4
        if pad:
            return data + (b"\x00" * pad)
        return data

    def _start_stroke(self, xyz: np.ndarray) -> None:
        self.current_stroke = [{"x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2]), "t": float(time.time())}]

    def _append_point(self, xyz: np.ndarray) -> None:
        if self.current_stroke is None:
            self._start_stroke(xyz)
            return
        if len(self.current_stroke) >= self.max_points_per_stroke:
            return
        self.current_stroke.append({"x": float(xyz[0]), "y": float(xyz[1]), "z": float(xyz[2]), "t": float(time.time())})

    def _finish_stroke(self) -> None:
        if self.current_stroke is None:
            return
        if len(self.current_stroke) >= 2:
            self.strokes.append({"points": self.current_stroke, "color_bgr": [0, 255, 255]})
        self.current_stroke = None

    def _clear(self) -> None:
        self.current_stroke = None
        self.strokes = []
        self.last_xyz = None

    def _export_json(self, timestamp: str) -> Path:
        path = self.export_dir / f"airdraw3d_{timestamp}.json"
        payload = {
            "version": 1,
            "created_at": timestamp,
            "space": "normalized_camera",
            "depth_scale": float(self.depth_scale),
            "stroke_count": len(self.strokes),
            "strokes": self.strokes,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return path

    def _export_gltf(self, timestamp: str) -> Optional[Tuple[Path, Path]]:
        points: List[Tuple[float, float, float]] = []
        indices: List[int] = []
        cursor = 0

        for stroke in self.strokes:
            pts = stroke.get("points", [])
            if not isinstance(pts, list) or len(pts) < 2:
                continue
            local_idx: List[int] = []
            for p in pts:
                points.append((float(p["x"]), float(p["y"]), float(p["z"])))
                local_idx.append(cursor)
                cursor += 1
            for i in range(1, len(local_idx)):
                indices.extend([local_idx[i - 1], local_idx[i]])

        if len(points) < 2 or len(indices) < 2:
            return None

        pos = np.asarray(points, dtype=np.float32)
        idx = np.asarray(indices, dtype=np.uint32)

        pos_bytes = self._pad4(pos.tobytes())
        idx_offset = len(pos_bytes)
        idx_bytes = self._pad4(idx.tobytes())
        blob = pos_bytes + idx_bytes

        bin_path = self.export_dir / f"airdraw3d_{timestamp}.bin"
        gltf_path = self.export_dir / f"airdraw3d_{timestamp}.gltf"
        with open(bin_path, "wb") as f:
            f.write(blob)

        pos_min = [float(np.min(pos[:, 0])), float(np.min(pos[:, 1])), float(np.min(pos[:, 2]))]
        pos_max = [float(np.max(pos[:, 0])), float(np.max(pos[:, 1])), float(np.max(pos[:, 2]))]
        gltf = {
            "asset": {"version": "2.0", "generator": "NextGen3DAirDrawPrototype"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [
                {
                    "primitives": [
                        {
                            "attributes": {"POSITION": 0},
                            "indices": 1,
                            "mode": 1,
                        }
                    ]
                }
            ],
            "buffers": [{"byteLength": len(blob), "uri": bin_path.name}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes), "target": 34962},
                {"buffer": 0, "byteOffset": idx_offset, "byteLength": len(idx_bytes), "target": 34963},
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "byteOffset": 0,
                    "componentType": 5126,
                    "count": int(len(pos)),
                    "type": "VEC3",
                    "min": pos_min,
                    "max": pos_max,
                },
                {
                    "bufferView": 1,
                    "byteOffset": 0,
                    "componentType": 5125,
                    "count": int(len(idx)),
                    "type": "SCALAR",
                },
            ],
        }
        with open(gltf_path, "w", encoding="utf-8") as f:
            json.dump(gltf, f, indent=2)
        return gltf_path, bin_path

    def export(self) -> None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self._finish_stroke()
        json_path = self._export_json(timestamp)
        gltf_paths = self._export_gltf(timestamp)
        print(f"Saved 3D JSON: {json_path}")
        if gltf_paths is None:
            print("Not enough points for glTF export yet.")
        else:
            gltf_path, bin_path = gltf_paths
            print(f"Saved 3D glTF: {gltf_path}")
            print(f"Saved 3D BIN:  {bin_path}")

    def run(self) -> None:
        if not self.camera.start():
            print("Error: could not open webcam.")
            return

        print("=" * 72)
        print("3D Air Draw Prototype")
        print("=" * 72)
        print("Controls:")
        print("  - pinch (thumb-index): toggle pen up/down")
        print("  - q quit, c clear, e export 3D JSON+glTF")
        print("  - p manual pen toggle")
        print("  - -/+ depth scale down/up")

        while True:
            ok, frame = self.camera.read()
            if not ok or frame is None:
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb)
            now = time.time()

            if results.multi_hand_landmarks:
                lm = results.multi_hand_landmarks[0].landmark
                pinch_ratio = _pinch_ratio(lm)
                pinch_now = pinch_ratio <= (self.pinch_release_ratio if self.pinch_prev else self.pinch_press_ratio)
                if (
                    pinch_now
                    and not self.pinch_prev
                    and pinch_ratio <= self.pinch_toggle_min_ratio
                    and (now - self.last_toggle) > 0.25
                ):
                    self.pen_down = not self.pen_down
                    self.last_toggle = now
                    if not self.pen_down:
                        self._finish_stroke()
                        self.last_xyz = None
                self.pinch_prev = pinch_now

                x = float(lm[8].x)
                y = float(lm[8].y)
                z = float((lm[5].z - lm[8].z) * self.depth_scale)
                xyz = np.array([x, y, z], dtype=np.float32)
                xyz = self._smooth(self.smooth_buf, xyz)

                if self.pen_down:
                    if self.last_xyz is None:
                        self._start_stroke(xyz)
                    else:
                        dist = float(np.linalg.norm(xyz - self.last_xyz))
                        if dist > 0.0025:
                            self._append_point(xyz)
                    self.last_xyz = xyz
                else:
                    self.last_xyz = None

                self.mp_drawing.draw_landmarks(frame, results.multi_hand_landmarks[0], self.mp_hands.HAND_CONNECTIONS)
                px, py = int(xyz[0] * w), int(xyz[1] * h)
                cv2.circle(frame, (px, py), 5, (0, 255, 255), -1)
                cv2.putText(frame, f"z={xyz[2]:+.3f}", (px + 8, py - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

            # Draw projected historical strokes.
            for stroke in self.strokes:
                pts = stroke.get("points", [])
                if not isinstance(pts, list) or len(pts) < 2:
                    continue
                for i in range(1, len(pts)):
                    p1 = (int(float(pts[i - 1]["x"]) * w), int(float(pts[i - 1]["y"]) * h))
                    p2 = (int(float(pts[i]["x"]) * w), int(float(pts[i]["y"]) * h))
                    cv2.line(frame, p1, p2, (0, 200, 255), 2)

            if self.current_stroke is not None and len(self.current_stroke) >= 2:
                pts = self.current_stroke
                for i in range(1, len(pts)):
                    p1 = (int(float(pts[i - 1]["x"]) * w), int(float(pts[i - 1]["y"]) * h))
                    p2 = (int(float(pts[i]["x"]) * w), int(float(pts[i]["y"]) * h))
                    cv2.line(frame, p1, p2, (80, 255, 80), 2)

            cv2.putText(
                frame,
                f"3D Prototype | Pen={'DOWN' if self.pen_down else 'UP'} | Strokes={len(self.strokes)} | Scale={self.depth_scale:.2f}",
                (10, h - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (240, 240, 240),
                1,
            )
            cv2.imshow("3D Air Draw Prototype", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                self._clear()
            if key == ord("e"):
                self.export()
            if key == ord("p"):
                self.pen_down = not self.pen_down
                if not self.pen_down:
                    self._finish_stroke()
                    self.last_xyz = None
            if key in (ord("+"), ord("=")):
                self.depth_scale = float(_clamp(self.depth_scale + 0.1, 0.2, 3.0))
            if key in (ord("-"), ord("_")):
                self.depth_scale = float(_clamp(self.depth_scale - 0.1, 0.2, 3.0))

        self.camera.release()
        cv2.destroyAllWindows()


def airdraw_3d(camera_index: int = 0) -> None:
    app = AirDraw3DPrototype(camera_index=camera_index)
    app.run()

