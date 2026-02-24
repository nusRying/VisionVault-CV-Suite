import importlib
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import streamlit as st

st.set_page_config(page_title="Antigravity Unified CV Suite", page_icon="CV", layout="wide")

st.markdown(
    """
<style>
.main { background-color: #f3f5f9; }
.stButton > button {
  width: 100%; border-radius: 8px; height: 2.8em;
  background-color: #0b66ff; color: white; font-weight: 600; border: none;
}
.stButton > button:hover { background-color: #004ecc; color: white; }
</style>
""",
    unsafe_allow_html=True,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_PATH = Path(BASE_DIR)


def path_in_root(*parts: str) -> str:
    return os.path.join(BASE_DIR, *parts)


PROJECTS: Dict[str, Dict[str, object]] = {
    "P1": {
        "name": "Hand Gesture Recognition",
        "script": path_in_root("Hand_Gesture_Recognition", "main.py"),
        "cwd": path_in_root("Hand_Gesture_Recognition"),
        "required": [("Model", path_in_root("Hand_Gesture_Recognition", "models", "gesture_classifier.pkl"))],
    },
    "P2": {
        "name": "HOG + SVM Recognition",
        "script": path_in_root("HOG_SVM_Gesture_Recognition", "main_svm.py"),
        "cwd": path_in_root("HOG_SVM_Gesture_Recognition"),
        "required": [
            ("SVM model", path_in_root("HOG_SVM_Gesture_Recognition", "models", "svm_model.pkl")),
            ("Label map", path_in_root("HOG_SVM_Gesture_Recognition", "models", "label_map.pkl")),
        ],
    },
    "P2_VERIFY": {
        "name": "HOG + SVM Verification",
        "script": path_in_root("HOG_SVM_Gesture_Recognition", "verify_model.py"),
        "cwd": path_in_root("HOG_SVM_Gesture_Recognition"),
        "required": [
            ("SVM model", path_in_root("HOG_SVM_Gesture_Recognition", "models", "svm_model.pkl")),
            ("Label map", path_in_root("HOG_SVM_Gesture_Recognition", "models", "label_map.pkl")),
            ("Test data", path_in_root("HOG_SVM_Gesture_Recognition", "data", "test")),
        ],
    },
    "P3": {
        "name": "Hand Tracking and Air Writing",
        "script": path_in_root("Hand_Tracking_Optical_Flow", "advanced_air_writing.py"),
        "cwd": path_in_root("Hand_Tracking_Optical_Flow"),
        "required": [],
    },
    "P3_BASIC": {
        "name": "Basic Hand Tracking",
        "script": path_in_root("Hand_Tracking_Optical_Flow", "test_tracking.py"),
        "cwd": path_in_root("Hand_Tracking_Optical_Flow"),
        "required": [],
    },
    "P3_TUNE": {
        "name": "Air Writing Gesture Tuning",
        "script": path_in_root("Hand_Tracking_Optical_Flow", "tune_gestures.py"),
        "cwd": path_in_root("Hand_Tracking_Optical_Flow"),
        "required": [],
    },
    "P3_NEXT": {
        "name": "Next-Gen Air Writing",
        "script": path_in_root("Hand_Tracking_Optical_Flow", "nextgen_air_writing.py"),
        "cwd": path_in_root("Hand_Tracking_Optical_Flow"),
        "required": [],
    },
    "P3_RECAL": {
        "name": "Next-Gen Recalibration",
        "script": path_in_root("Hand_Tracking_Optical_Flow", "recalibrate_nextgen.py"),
        "cwd": path_in_root("Hand_Tracking_Optical_Flow"),
        "required": [],
    },
    "P3_3D": {
        "name": "3D Air Draw Prototype",
        "script": path_in_root("Hand_Tracking_Optical_Flow", "airdraw_3d.py"),
        "cwd": path_in_root("Hand_Tracking_Optical_Flow"),
        "required": [],
    },
    "P4_SETUP": {
        "name": "Camera Setup",
        "script": path_in_root("Camera_Estimation", "setup_dataset.py"),
        "cwd": path_in_root("Camera_Estimation"),
        "required": [],
    },
    "P4_CAPTURE": {
        "name": "Calibration Capture",
        "script": path_in_root("Camera_Estimation", "capture_calibration.py"),
        "cwd": path_in_root("Camera_Estimation"),
        "required": [],
    },
    "P4_CALIBRATE": {
        "name": "Camera Calibration",
        "script": path_in_root("Camera_Estimation", "calibrate_camera.py"),
        "cwd": path_in_root("Camera_Estimation"),
        "required": [],
    },
    "P5_SETUP": {
        "name": "Retinal Vessel Setup",
        "script": path_in_root("Optic_Disc_Detection", "setup_dataset.py"),
        "cwd": path_in_root("Optic_Disc_Detection"),
        "required": [],
    },
    "P6_ENROLL": {
        "name": "Face Enrollment",
        "script": path_in_root("Face_Recognition_Biometrics", "enroll.py"),
        "cwd": path_in_root("Face_Recognition_Biometrics"),
        "required": [],
    },
    "P6_RECOGNIZE": {
        "name": "Face Recognition",
        "script": path_in_root("Face_Recognition_Biometrics", "recognize.py"),
        "cwd": path_in_root("Face_Recognition_Biometrics"),
        "required": [],
    },
    "P8_ELECTRIC": {
        "name": "Electric Hand Tracking",
        "script": path_in_root("Electric_Hand_Tracking", "hand_tracker.py"),
        "cwd": path_in_root("Electric_Hand_Tracking"),
        "required": [],
    },
    "P9_PUZZLE": {
        "name": "AI Tile Puzzle",
        "script": path_in_root("AI_Tile_Puzzle", "tile_puzzle.py"),
        "cwd": path_in_root("AI_Tile_Puzzle"),
        "required": [],
    },
    "P7_TSR_WEBCAM": {
        "name": "Traffic Signs — Webcam",
        "script": r"C:\Users\umair\Traffic Signs Recognition\app.py",
        "cwd":    r"C:\Users\umair\Traffic Signs Recognition",
        "required": [
            ("Trained model", r"C:\Users\umair\Traffic Signs Recognition\models\traffic_signs_model.keras"),
        ],
    },
    "P7_TSR_IMAGE": {
        "name": "Traffic Signs — Image Inference",
        "script": r"C:\Users\umair\Traffic Signs Recognition\app.py",
        "cwd":    r"C:\Users\umair\Traffic Signs Recognition",
        "required": [
            ("Trained model", r"C:\Users\umair\Traffic Signs Recognition\models\traffic_signs_model.keras"),
        ],
    },
}

DEPENDENCIES: List[Tuple[str, str]] = [
    ("opencv-python", "cv2"),
    ("numpy", "numpy"),
    ("mediapipe", "mediapipe"),
    ("torch", "torch"),
    ("streamlit", "streamlit"),
    ("onnx", "onnx"),
    ("onnxruntime", "onnxruntime"),
]

ARTIFACT_DIRS: List[Path] = [
    BASE_PATH / "exports",
    BASE_PATH / "Hand_Tracking_Optical_Flow" / "exports",
    BASE_PATH / "Camera_Estimation" / "data",
    BASE_PATH / "sample_data",
]


def get_env_name() -> str:
    conda_env = os.environ.get("CONDA_DEFAULT_ENV")
    if conda_env:
        return conda_env
    venv = os.environ.get("VIRTUAL_ENV")
    if venv:
        return os.path.basename(venv)
    return "system"


@st.cache_data(ttl=60)
def resolve_launch_python() -> str:
    candidates: List[str] = []
    override = os.environ.get("CV_SUITE_PYTHON")
    if override:
        candidates.append(override)
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        candidates.append(os.path.join(conda_prefix, "python.exe" if os.name == "nt" else "bin/python"))
    candidates.append(sys.executable)

    seen = set()
    for candidate in candidates:
        c = os.path.abspath(candidate.strip().strip('"')) if candidate else ""
        if not c or c in seen:
            continue
        seen.add(c)
        if os.path.isfile(c):
            return c

    which_python = shutil.which("python")
    return which_python if which_python else sys.executable


@st.cache_data(ttl=300)
def detect_gpu_name() -> str:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
            timeout=2,
        )
        names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if names:
            return names[0]
    except Exception:
        pass
    return "Not detected"


def project_checks(proj_key: str) -> List[Tuple[str, bool, str]]:
    proj = PROJECTS[proj_key]
    checks = [("Script", os.path.exists(str(proj["script"])), str(proj["script"]))]
    for label, required_path in proj["required"]:
        checks.append((label, os.path.exists(required_path), required_path))
    return checks


def is_project_ready(proj_key: str) -> bool:
    return all(ok for _, ok, _ in project_checks(proj_key))


def launch_project(proj_key: str, show_feedback: bool = True) -> Tuple[bool, str]:
    if proj_key not in PROJECTS:
        msg = f"Unknown project key: {proj_key}"
        if show_feedback:
            st.error(msg)
        return False, msg

    proj = PROJECTS[proj_key]
    script_path = str(proj["script"])
    cwd = str(proj["cwd"])
    python_exe = resolve_launch_python()

    if not os.path.exists(script_path):
        msg = f"File not found: {script_path}"
        if show_feedback:
            st.error(msg)
        return False, msg
    if not os.path.isdir(cwd):
        msg = f"Working directory not found: {cwd}"
        if show_feedback:
            st.error(msg)
        return False, msg

    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUTF8"] = "1"
    try:
        subprocess.Popen(
            [python_exe, script_path],
            cwd=cwd,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0),
        )
        msg = f"Launched {proj['name']} using {python_exe}."
        if show_feedback:
            st.success(msg)
        return True, msg
    except Exception as exc:
        msg = f"Failed to launch {proj['name']}: {exc}"
        if show_feedback:
            st.error(msg)
        return False, msg


def run_python_script(script_path: str, args: List[str], timeout_sec: int = 900) -> Dict[str, object]:
    python_exe = resolve_launch_python()
    if not os.path.isfile(script_path):
        return {"ok": False, "returncode": -1, "stdout": "", "stderr": f"Script not found: {script_path}", "command": ""}

    env = os.environ.copy()
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONUTF8"] = "1"
    cmd = [python_exe, script_path] + list(args)
    command_str = " ".join(f'"{part}"' if " " in part else part for part in cmd)
    t0 = time.time()
    try:
        completed = subprocess.run(
            cmd,
            cwd=BASE_DIR,
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=max(int(timeout_sec), 1),
        )
        return {
            "ok": completed.returncode == 0,
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
            "command": command_str,
            "duration_s": round(time.time() - t0, 3),
        }
    except Exception as exc:
        return {
            "ok": False,
            "returncode": -1,
            "stdout": "",
            "stderr": str(exc),
            "command": command_str,
            "duration_s": round(time.time() - t0, 3),
        }


def append_task_history(task_name: str, result: Dict[str, object]) -> None:
    history = st.session_state.setdefault("task_history", [])
    history.insert(
        0,
        {
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Task": task_name,
            "Status": "Success" if bool(result.get("ok", False)) else "Failed",
            "Code": int(result.get("returncode", -1)),
            "Duration(s)": float(result.get("duration_s", 0.0)),
            "Command": str(result.get("command", "")),
        },
    )
    del history[50:]


def append_camera_history(report: Dict[str, object]) -> None:
    history = st.session_state.setdefault("camera_diag_history", [])
    history.insert(
        0,
        {
            "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Status": str(report.get("status", "Unknown")),
            "Captured": int(report.get("captured_frames", 0)),
            "Dropped": int(report.get("dropped_frames", 0)),
            "DropRate(%)": round(float(report.get("drop_rate", 0.0)) * 100.0, 2),
            "Reinits": int(report.get("reinit_count", 0)),
            "Latency(ms)": round(float(report.get("avg_read_latency_ms", 0.0)), 2),
            "FPS": round(float(report.get("effective_fps", 0.0)), 2),
            "Resolution": str(report.get("resolution", "Unknown")),
        },
    )
    del history[30:]


def set_active_task(task_name: str, status: str) -> None:
    st.session_state["active_task"] = {
        "task": task_name,
        "status": status,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def run_task_and_record(task_name: str, script_path: str, args: List[str], timeout_sec: int = 900) -> Dict[str, object]:
    set_active_task(task_name, "Running")
    result = run_python_script(script_path, args=args, timeout_sec=timeout_sec)
    set_active_task(task_name, "Success" if bool(result.get("ok", False)) else "Failed")
    st.session_state["last_task_result"] = result
    append_task_history(task_name, result)
    return result


def launch_project_and_record(proj_key: str, task_name: Optional[str] = None, show_feedback: bool = True) -> Dict[str, object]:
    ok, msg = launch_project(proj_key, show_feedback=show_feedback)
    result = {
        "ok": ok,
        "returncode": 0 if ok else 1,
        "stdout": msg if ok else "",
        "stderr": "" if ok else msg,
        "command": f"launch::{proj_key}",
        "duration_s": 0.0,
    }
    st.session_state["last_task_result"] = result
    if proj_key in PROJECTS:
        default_name = f"Launch {PROJECTS[proj_key]['name']}"
    else:
        default_name = f"Launch {proj_key}"
    append_task_history(task_name or default_name, result)
    return result


def render_global_status_bar(ready_count: int) -> None:
    last_result = st.session_state.get("last_task_result")
    last_status = "Idle"
    last_code = "-"
    if isinstance(last_result, dict):
        last_status = "Success" if bool(last_result.get("ok", False)) else "Failed"
        last_code = str(last_result.get("returncode", "-"))

    cam_report = st.session_state.get("camera_diag_report")
    cam_status = str(cam_report.get("status", "Unknown")) if isinstance(cam_report, dict) else "Not run"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ready Tasks", f"{ready_count}/{len(PROJECTS)}")
    c2.metric("Last Task", last_status, delta=f"code={last_code}")
    c3.metric("Camera", cam_status)
    c4.metric("Env", get_env_name())


def run_camera_health_check(
    camera_index: int = 0,
    sample_frames: int = 90,
    max_consecutive_drops: int = 5,
    max_reinits: int = 2,
) -> Dict[str, object]:
    backend = cv2.CAP_DSHOW if os.name == "nt" else 0
    report: Dict[str, object] = {
        "status": "Failed",
        "camera_index": camera_index,
        "backend": "Unknown",
        "sample_frames": sample_frames,
        "captured_frames": 0,
        "dropped_frames": 0,
        "drop_rate": 1.0,
        "reinit_count": 0,
        "peak_consecutive_drops": 0,
        "avg_read_latency_ms": 0.0,
        "effective_fps": 0.0,
        "driver_fps": 0.0,
        "resolution": "Unknown",
        "notes": [],
    }

    read_latencies_ms: List[float] = []
    consecutive_drops = 0

    def append_note(note: str) -> None:
        notes = report["notes"]
        if isinstance(notes, list):
            notes.append(note)

    def open_camera() -> cv2.VideoCapture:
        cap = cv2.VideoCapture(camera_index, backend)
        if cap.isOpened():
            try:
                report["backend"] = cap.getBackendName()
            except Exception:
                report["backend"] = "Unknown"
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            report["resolution"] = f"{w}x{h}" if w > 0 and h > 0 else "Unknown"
            report["driver_fps"] = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        return cap

    cap = open_camera()
    if not cap.isOpened():
        append_note("Initial open failed.")
        return report

    start = time.perf_counter()
    for _ in range(max(int(sample_frames), 1)):
        t0 = time.perf_counter()
        ok, frame = cap.read()
        dt_ms = (time.perf_counter() - t0) * 1000.0

        if ok and frame is not None and frame.size > 0:
            report["captured_frames"] = int(report["captured_frames"]) + 1
            read_latencies_ms.append(dt_ms)
            consecutive_drops = 0
            continue

        report["dropped_frames"] = int(report["dropped_frames"]) + 1
        consecutive_drops += 1
        report["peak_consecutive_drops"] = max(int(report["peak_consecutive_drops"]), consecutive_drops)

        if consecutive_drops >= max(int(max_consecutive_drops), 1) and int(report["reinit_count"]) < int(max_reinits):
            append_note(f"Reinitializing after {consecutive_drops} consecutive drops.")
            cap.release()
            cap = open_camera()
            report["reinit_count"] = int(report["reinit_count"]) + 1
            consecutive_drops = 0
            if not cap.isOpened():
                append_note("Camera failed to re-open during diagnostics.")
                break

    elapsed = max(time.perf_counter() - start, 1e-9)
    total = int(report["captured_frames"]) + int(report["dropped_frames"])
    report["drop_rate"] = float(int(report["dropped_frames"]) / max(total, 1))
    report["avg_read_latency_ms"] = float(sum(read_latencies_ms) / max(len(read_latencies_ms), 1))
    report["effective_fps"] = float(int(report["captured_frames"]) / elapsed)

    captured = int(report["captured_frames"])
    drop_rate = float(report["drop_rate"])
    reinits = int(report["reinit_count"])
    if captured == 0:
        report["status"] = "Failed"
    elif drop_rate <= 0.05 and reinits == 0:
        report["status"] = "Healthy"
    elif drop_rate <= 0.25:
        report["status"] = "Degraded"
    else:
        report["status"] = "Unstable"

    if cap.isOpened():
        cap.release()
    return report


def get_dependency_rows() -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for dep, mod in DEPENDENCIES:
        spec = importlib.util.find_spec(mod)
        ok = spec is not None
        version = "Not installed"
        if ok:
            try:
                module = importlib.import_module(mod)
                version = str(getattr(module, "__version__", "unknown"))
            except Exception:
                version = "import error"
        rows.append({"Dependency": dep, "Module": mod, "Installed": "Yes" if ok else "No", "Version": version})
    return rows


def list_recent_artifacts(limit: int = 40) -> List[Dict[str, object]]:
    exts = {".onnx", ".json", ".svg", ".png", ".jpg", ".jpeg", ".npz", ".pth", ".pkl", ".txt", ".csv"}
    rows: List[Dict[str, object]] = []
    for root in ARTIFACT_DIRS:
        if not root.exists():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in exts:
                continue
            stat = path.stat()
            rows.append(
                {
                    "Path": str(path.relative_to(BASE_PATH)),
                    "Size(KB)": round(stat.st_size / 1024.0, 2),
                    "Modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "_mtime": stat.st_mtime,
                }
            )
    rows.sort(key=lambda x: float(x["_mtime"]), reverse=True)
    out = rows[: max(int(limit), 1)]
    for row in out:
        row.pop("_mtime", None)
    return out


def render_task_result() -> None:
    result = st.session_state.get("last_task_result")
    if not isinstance(result, dict):
        st.caption("No task executed yet.")
        return
    if bool(result.get("ok", False)):
        st.success(f"Completed (code={result.get('returncode')})")
    else:
        st.error(f"Failed (code={result.get('returncode')})")
    st.caption(f"Command: {result.get('command', '')}")
    out = str(result.get("stdout", "")).strip()
    err = str(result.get("stderr", "")).strip()
    if out:
        st.code(out, language="text")
    if err:
        st.code(err, language="text")


def render_readiness_matrix(with_hints: bool = False) -> None:
    rows = []
    for key, proj in PROJECTS.items():
        checks = project_checks(key)
        rows.append(
            {
                "Project": str(proj["name"]),
                "Ready": "Yes" if all(ok for _, ok, _ in checks) else "No",
                "Checks": ", ".join(f"{name}={'OK' if ok else 'Missing'}" for name, ok, _ in checks),
            }
        )
    st.dataframe(rows, use_container_width=True, hide_index=True)

    if not with_hints:
        return

    hints_map = {
        "P1": [
            "Run `python Hand_Gesture_Recognition/data_collection.py --window_size 20`.",
            "Run `python Hand_Gesture_Recognition/train_classifier.py`.",
        ],
        "P2": [
            "Run `python HOG_SVM_Gesture_Recognition/setup_dataset.py` or collect custom data.",
            "Run `python HOG_SVM_Gesture_Recognition/train_svm.py`.",
        ],
        "P2_VERIFY": [
            "Generate model files with `python HOG_SVM_Gesture_Recognition/train_svm.py`.",
            "Ensure test split exists under `HOG_SVM_Gesture_Recognition/data/test`.",
        ],
        "P4_CALIBRATE": [
            "Capture checkerboard images first using `python Camera_Estimation/capture_calibration.py`.",
            "Then run `python Camera_Estimation/calibrate_camera.py`.",
        ],
    }

    for key, proj in PROJECTS.items():
        missing = [(n, p) for n, ok, p in project_checks(key) if not ok]
        if not missing:
            continue
        with st.expander(f"Fix hints: {proj['name']}"):
            st.write("Missing items:")
            for name, path in missing:
                st.write(f"- {name}: `{path}`")
            for hint in hints_map.get(key, []):
                st.write(f"- {hint}")


def render_launch_button(label: str, proj_key: str, button_key: str) -> None:
    ready = is_project_ready(proj_key)
    if st.button(label, key=button_key, disabled=not ready):
        launch_project_and_record(proj_key=proj_key, task_name=f"Launch {PROJECTS[proj_key]['name']}", show_feedback=True)
    if not ready:
        missing = [f"{name}: {path}" for name, ok, path in project_checks(proj_key) if not ok]
        st.warning("Not ready yet:\n\n" + "\n".join(f"- {m}" for m in missing))


st.sidebar.title("CV Project Suite")
st.sidebar.caption("Unified launcher for all project demos")

selected_page = st.sidebar.radio(
    "Select Project",
    [
        "Home",
        "1. Hand Gesture Recognition",
        "2. HOG + SVM Recognition",
        "3. Hand Tracking & Air Writing",
        "4. Camera Estimation",
        "5. Retinal Vessel Segmentation",
        "6. Face Recognition & Biometrics",
        "7. Traffic Signs Recognition",
        "8. Electric Hand Tracking",
        "9. AI Tile Puzzle",
        "10. Operations & Artifacts",
    ],
)

ready_count = sum(is_project_ready(k) for k in PROJECTS)
st.sidebar.divider()
st.sidebar.write(f"Python: `{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}`")
st.sidebar.write(f"Environment: `{get_env_name()}`")
st.sidebar.write(f"Launcher Python: `{resolve_launch_python()}`")
st.sidebar.write(f"Ready tasks: `{ready_count}/{len(PROJECTS)}`")

latest_diag = st.session_state.get("camera_diag_report")
if isinstance(latest_diag, dict):
    st.sidebar.divider()
    st.sidebar.write("Camera health:")
    st.sidebar.write(f"`{latest_diag.get('status', 'Unknown')}`")
    st.sidebar.write(
        f"Drops: `{int(latest_diag.get('dropped_frames', 0))}` | Reinits: `{int(latest_diag.get('reinit_count', 0))}`"
    )

active_task = st.session_state.get("active_task")
if isinstance(active_task, dict):
    st.sidebar.divider()
    st.sidebar.write("Task runner:")
    st.sidebar.write(f"`{active_task.get('task', 'N/A')}`")
    st.sidebar.write(f"Status: `{active_task.get('status', 'Idle')}`")

render_global_status_bar(ready_count)
st.divider()

if selected_page == "Home":
    st.title("Antigravity Unified CV Suite")
    st.write("Launch demos, run diagnostics, and monitor readiness from one place.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("System Status")
        st.write(f"Environment: `{get_env_name()}`")
        st.write(f"Python executable: `{sys.executable}`")
        st.write(f"Launcher Python: `{resolve_launch_python()}`")
        st.write(f"GPU: `{detect_gpu_name()}`")
        st.write(f"Project readiness: `{ready_count}/{len(PROJECTS)}`")
    with col2:
        st.subheader("Quick Launch")
        render_launch_button("Launch Project 1 (MediaPipe + RF)", "P1", "home_p1")
        render_launch_button("Launch Project 2 (HOG + SVM)", "P2", "home_p2")
        render_launch_button("Launch Project 3 (Advanced Air Writing)", "P3", "home_p3")
        render_launch_button("Launch Project 3 (Next-Gen Air Writing)", "P3_NEXT", "home_p3_next")
        render_launch_button("Launch Project 3 (3D Air Draw Prototype)", "P3_3D", "home_p3_3d")

    with st.expander("Camera Runtime Diagnostics", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            camera_index = int(st.number_input("Camera index", min_value=0, max_value=10, value=0, step=1))
        with c2:
            sample_frames = int(st.slider("Sample frames", min_value=30, max_value=300, value=90, step=10))
        with c3:
            max_consecutive_drops = int(st.slider("Max drops before reinit", min_value=2, max_value=20, value=5, step=1))
        with c4:
            max_reinits = int(st.slider("Max auto-reinits", min_value=0, max_value=10, value=2, step=1))

        if st.button("Run Camera Health Check", key="run_camera_health_check"):
            with st.spinner("Probing camera stream..."):
                report = run_camera_health_check(camera_index, sample_frames, max_consecutive_drops, max_reinits)
                st.session_state["camera_diag_report"] = report
                append_camera_history(report)

        report = st.session_state.get("camera_diag_report")
        if isinstance(report, dict):
            status = str(report.get("status", "Unknown"))
            if status == "Healthy":
                st.success(f"Camera status: {status}")
            elif status in {"Degraded", "Unstable"}:
                st.warning(f"Camera status: {status}")
            else:
                st.error(f"Camera status: {status}")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Captured", int(report.get("captured_frames", 0)))
            m2.metric("Dropped", int(report.get("dropped_frames", 0)))
            m3.metric("Drop rate", f"{float(report.get('drop_rate', 0.0))*100:.1f}%")
            m4.metric("Reinits", int(report.get("reinit_count", 0)))

    st.subheader("Readiness Matrix")
    render_readiness_matrix(with_hints=True)

    with st.expander("Latest Task Output", expanded=False):
        render_task_result()

elif selected_page == "1. Hand Gesture Recognition":
    st.title("Hand Gesture Recognition")
    st.write("Temporal hand-gesture classification using MediaPipe and RandomForest.")
    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown("""
### Features
- 21-keypoint hand landmark detection.
- Temporal-window inference for stability.
- Heuristic fusion and confidence dashboard.
""")
    with c2:
        st.subheader("Action")
        render_launch_button("Launch Real-Time Demo", "P1", "p1_main")

elif selected_page == "2. HOG + SVM Recognition":
    st.title("HOG + SVM Sign Language Recognition")
    st.write("Classical vision pipeline with HOG descriptors and linear SVM.")
    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown("""
### Pipeline
- Dataset setup from Sign Language MNIST.
- HOG feature extraction.
- SVM inference and offline verification.
""")
    with c2:
        st.subheader("Action")
        render_launch_button("Launch Webcam Inference", "P2", "p2_main")
        render_launch_button("Run Offline Verification", "P2_VERIFY", "p2_verify")

elif selected_page == "3. Hand Tracking & Air Writing":
    st.title("Hand Tracking and Air Writing")
    st.write("Interactive dual-hand drawing with gesture controls and multi-format export.")
    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown("""
### Capabilities
- Dual-hand tracking.
- Brush, highlighter, line, and eraser tools.
- Pinch pen toggle, two-finger undo, open-palm safety clear.
- One-pass camera-specific threshold tuning.
- Next-gen mode: shape snapping, bimanual role split, temporal grammar, pressure strokes, layers.
- PNG, SVG, JSON session export with replay metadata.
""")
    with c2:
        st.subheader("Action")
        render_launch_button("Tune Gestures (One Pass)", "P3_TUNE", "p3_tune")
        render_launch_button("One-Click Recalibrate + Save Profile", "P3_RECAL", "p3_recal")
        render_launch_button("Launch Next-Gen Air Writing", "P3_NEXT", "p3_next")
        render_launch_button("Launch 3D Air Draw Prototype", "P3_3D", "p3_3d")
        render_launch_button("Launch Advanced Air Writing", "P3", "p3_adv")
        render_launch_button("Launch Basic Tracking Test", "P3_BASIC", "p3_basic")

    with st.expander("Next-Gen Quick Reference", expanded=True):
        st.markdown("""
| Gesture / Key | Action | Notes |
|---|---|---|
| Pinch (draw hand) | Toggle pen up/down | Deliberate pinch-close works best |
| Peace sign (V spread) | Cycle color | Works on draw or control hand |
| Two-finger close hold | Undo | Hold steady until trigger |
| Three fingers | Cycle tool | Safer with pen up |
| Open palm hold | Clear canvas | Safety hold required |
| `1` `2` `3` `4` | Brush / Highlighter / Line / Eraser | Tool select |
| `v` | Cycle color manually | Fallback if gesture misses |
| `z` `x` | Prev / Next layer | 3 layers total |
| `b` | Toggle active layer visibility | Hide/show current layer |
| `m` | Isolate/unisolate active layer | Focus one layer |
| `h` | Switch dominant draw hand | Right/Left |
| `n` | Toggle shape snapping | Line/rect/circle assist |
| `d` | Toggle debug overlay | Shows pinch/gap/spread/pressure |
| `k` | Toggle in-app help panel | Runtime overlay in Next-Gen window |
| `t` | Reload tuned thresholds | Reads config without restart |
| `o` `i` | Save/reload profile | Persists camera-specific runtime tuning |
| `[` `]` | Previous/next profile | Cycles profile names for current camera |
| `y` | Toggle lightweight render | Lower-overhead canvas compositing |
| `f` | Cycle FPS limiter | OFF, 15, 24, 30, 45 |
| `s` `l` `p` | Save / Load latest / Replay | Session workflow |
| `q` | Quit | Exit runtime window |
""")
        st.caption("Detailed guide: `Hand_Tracking_Optical_Flow/NEXTGEN_AIR_WRITING_GUIDE.md`")
        st.caption("Cheat sheet: `Hand_Tracking_Optical_Flow/NEXTGEN_QUICK_REFERENCE.md`")

elif selected_page == "4. Camera Estimation":
    st.title("Camera Estimation and Calibration")
    st.write("Feature matching, essential matrix estimation, and camera calibration tools.")
    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown("""
### Setup Utility
- Generate checkerboard setup.
- Capture calibration images.
- Run calibration with reprojection error report.
""")
    with c2:
        st.subheader("Action")
        render_launch_button("Generate Checkerboard Setup", "P4_SETUP", "p4_setup")
        render_launch_button("Capture Calibration Images", "P4_CAPTURE", "p4_capture")
        render_launch_button("Run Camera Calibration", "P4_CALIBRATE", "p4_calibrate")

elif selected_page == "5. Retinal Vessel Segmentation":
    st.title("Retinal Vessel Segmentation")
    st.write("U-Net segmentation workflow for high-fidelity retinal blood vessel extraction.")
    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown("""
### Workflow
- DRIVE dataset setup.
- Transfer Learning U-Net (ResNet-34) for multi-resolution feature extraction.
- Automatic vessel tracing and segmentation.
""")
    with c2:
        st.subheader("Action")
        render_launch_button("Run Dataset Setup", "P5_SETUP", "p5_setup")

elif selected_page == "6. Face Recognition & Biometrics":
    st.title("Face Recognition & Biometrics")
    st.write("Real-time face recognition with liveness detection and head pose estimation.")
    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown("""
### Features
- **Face Detection**: OpenCV DNN (ResNet-10 SSD) — fast and accurate.
- **Face Recognition**: 128D encoding via `face_recognition` (dlib).
- **Eye Blink Detection**: Eye Aspect Ratio via MediaPipe FaceMesh.
- **Liveness Check**: Blink challenge to verify live person.
- **Head Pose**: Yaw / Pitch / Roll estimation from 3D landmarks.
""")
    with c2:
        st.subheader("Action")
        render_launch_button("Enroll a Face", "P6_ENROLL", "p6_enroll")
        render_launch_button("Launch Recognition", "P6_RECOGNIZE", "p6_recognize")

    with st.expander("Controls", expanded=True):
        st.markdown("""
| Key | Action |
|---|---|
| `L` | Start liveness blink challenge |
| `R` | Reset blink counter |
| `Q` | Quit |
""")

    enrolled_dir = path_in_root("Face_Recognition_Biometrics", "data", "known_faces")
    if os.path.isdir(enrolled_dir):
        pkl_files = [f for f in os.listdir(enrolled_dir) if f.endswith('.pkl')]
        if pkl_files:
            st.subheader(f"Enrolled Faces ({len(pkl_files)})")
            for f in pkl_files:
                st.write(f"- `{f}`")
        else:
            st.info("No faces enrolled yet. Use the **Enroll a Face** button above.")

elif selected_page == "7. Traffic Signs Recognition":
    TSR_ROOT = r"C:\Users\umair\Traffic Signs Recognition"
    st.title("🚦 Traffic Sign Recognition")
    st.write("Detect and classify 43 GTSRB traffic sign categories from images, video, or live webcam.")

    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown("""
### Pipeline
1. **Download** GTSRB dataset (~300 MB)
2. **Preprocess** — resize to 64×64, normalise, augment, 70/15/15 split
3. **Train** — CNN or MobileNetV2 transfer learning
4. **Evaluate** — confusion matrix, classification report
5. **Detect** — real-time webcam or image / video inference

### Architecture
| Model | Accuracy (est.) | Notes |
|---|---|---|
| Simple CNN (4-block) | ~95% | Fast, lightweight |
| MobileNetV2 (transfer) | ~98%+ | Recommended |
""")
    with c2:
        st.subheader("Launch")
        render_launch_button("🎥 Webcam Detection", "P7_TSR_WEBCAM", "p7_tsr_webcam")
        st.caption("Requires a trained model in `models/` folder.")

    st.divider()
    st.subheader("Step-by-Step Pipeline")

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Step 1 — Download Dataset**")
        if st.button("▶ Download GTSRB", key="tsr_download"):
            with st.spinner("Downloading GTSRB (~300 MB) …"):
                result = run_task_and_record(
                    "Download GTSRB",
                    os.path.join(TSR_ROOT, "data", "download_dataset.py"),
                    args=[],
                    timeout_sec=600,
                )
            if result.get("ok"):
                st.success("Dataset downloaded successfully.")
            else:
                st.error("Download failed — check output below.")

        st.markdown("**Step 2 — Preprocess**")
        aug_factor = st.slider("Augmentation factor", 0, 5, 2, key="tsr_aug")
        if st.button("▶ Preprocess Dataset", key="tsr_preprocess"):
            with st.spinner("Preprocessing GTSRB …"):
                result = run_task_and_record(
                    "Preprocess GTSRB",
                    os.path.join(TSR_ROOT, "data", "preprocess.py"),
                    args=["--augment-factor", str(aug_factor)],
                    timeout_sec=900,
                )
            if result.get("ok"):
                st.success("Preprocessing complete.")
            else:
                st.error("Preprocessing failed.")

    with col_b:
        st.markdown("**Step 3 — Train**")
        tsr_model_choice = st.selectbox("Model architecture", ["mobilenet", "cnn"], key="tsr_model")
        tsr_epochs = st.number_input("Epochs", min_value=5, max_value=100, value=30, step=5, key="tsr_epochs")
        tsr_finetune = st.checkbox("Fine-tune (MobileNetV2 phase 2)", value=False, key="tsr_finetune")
        if st.button("▶ Train Model", key="tsr_train"):
            train_args = ["--model", tsr_model_choice, "--epochs", str(tsr_epochs)]
            if tsr_finetune and tsr_model_choice == "mobilenet":
                train_args.append("--fine-tune")
            with st.spinner(f"Training {tsr_model_choice.upper()} for {tsr_epochs} epochs …"):
                result = run_task_and_record(
                    f"Train TSR ({tsr_model_choice})",
                    os.path.join(TSR_ROOT, "src", "train.py"),
                    args=train_args,
                    timeout_sec=7200,
                )
            if result.get("ok"):
                st.success("Training complete! Model saved to `models/traffic_signs_model.keras`.")
            else:
                st.error("Training failed.")

        st.markdown("**Step 4 — Evaluate**")
        if st.button("▶ Evaluate Model", key="tsr_evaluate"):
            with st.spinner("Evaluating on test split …"):
                result = run_task_and_record(
                    "Evaluate TSR Model",
                    os.path.join(TSR_ROOT, "src", "evaluate.py"),
                    args=[],
                    timeout_sec=300,
                )
            if result.get("ok"):
                st.success("Evaluation complete.")
            else:
                st.error("Evaluation failed.")

    with st.expander("Latest Task Output", expanded=True):
        render_task_result()

    # Show outputs if they exist
    cm_path = os.path.join(TSR_ROOT, "outputs", "confusion_matrix.png")
    curve_path = os.path.join(TSR_ROOT, "outputs", "training_curves_phase1.png")
    report_path = os.path.join(TSR_ROOT, "outputs", "classification_report.txt")

    out_col1, out_col2 = st.columns(2)
    with out_col1:
        if os.path.isfile(curve_path):
            st.subheader("Training Curves")
            st.image(curve_path, use_container_width=True)
    with out_col2:
        if os.path.isfile(cm_path):
            st.subheader("Confusion Matrix")
            st.image(cm_path, use_container_width=True)
    if os.path.isfile(report_path):
        with st.expander("Classification Report", expanded=False):
            with open(report_path) as _f:
                st.code(_f.read(), language="text")

elif selected_page == "8. Electric Hand Tracking":
    st.title("Electric Hand Tracking")
    st.write("Real-time hand tracking with MediaPipe and electric visual effects.")
    
    st.info("Uses MediaPipe Hands for 21-point tracking with custom glow and jitter effects.")
    
    if is_project_ready("P8_ELECTRIC"):
        if st.button("Launch Electric Hand Tracking", key="launch_electric"):
            launch_project_and_record("P8_ELECTRIC")
    else:
        st.warning("Project not ready. Ensure MediaPipe and OpenCV are installed.")
        
elif selected_page == "9. AI Tile Puzzle":
    st.title("AI Tile Puzzle")
    st.write("Interactive gesture-controlled 3x3 video puzzle.")
    
    st.info("Hover your index finger over tiles to select and swap. Solve the live video puzzle!")
    
    if is_project_ready("P9_PUZZLE"):
        if st.button("Launch AI Tile Puzzle", key="launch_puzzle"):
            launch_project_and_record("P9_PUZZLE")
    else:
        st.warning("Project not ready. Ensure MediaPipe and OpenCV are installed.")

elif selected_page == "10. Operations & Artifacts":
    st.title("Operations & Artifacts")
    st.write("Run automation workflows, inspect diagnostics, and manage generated artifacts.")

    st.subheader("Quick Ops")
    q1, q2 = st.columns(2)
    with q1:
        if st.button("Run Maintenance Pipeline (sample -> smoke -> regression-ci)", key="ops_quick_pipeline"):
            pipeline_steps = [
                ("Generate Sample Data", path_in_root("scripts", "create_sample_data.py"), [], 300),
                ("Smoke Checks", path_in_root("scripts", "smoke_checks.py"), [], 300),
                (
                    "Gesture Regression (CI)",
                    path_in_root("scripts", "gesture_regression.py"),
                    [
                        "--manifest",
                        path_in_root("sample_data", "gestures", "manifest_ci.json"),
                        "--report",
                        path_in_root("exports", "gesture_regression_ci_report.json"),
                    ],
                    600,
                ),
            ]
            with st.spinner("Running maintenance pipeline..."):
                pipeline_failed = False
                for task_name, script_path, args, timeout_sec in pipeline_steps:
                    result = run_task_and_record(task_name, script_path, args=args, timeout_sec=timeout_sec)
                    if not bool(result.get("ok", False)):
                        pipeline_failed = True
                        st.error(f"Pipeline stopped at: {task_name}")
                        break
                if not pipeline_failed:
                    st.success("Maintenance pipeline completed.")
    with q2:
        if os.name == "nt" and st.button("Open Exports Folder", key="ops_open_exports"):
            exports_dir = BASE_PATH / "exports"
            exports_dir.mkdir(parents=True, exist_ok=True)
            try:
                os.startfile(str(exports_dir))  # type: ignore[attr-defined]
                st.success(f"Opened: {exports_dir}")
            except Exception as exc:
                st.error(f"Could not open exports folder: {exc}")

    st.subheader("Task Runner")
    p1, p2, p3, p4 = st.columns([1, 2, 1, 1])
    with p1:
        ops_air_cam = int(st.number_input("Air camera index", min_value=0, max_value=10, value=0, step=1, key="ops_air_cam_idx"))
    with p2:
        ops_air_profile = st.text_input("Air profile name", value="default", key="ops_air_profile")
    with p3:
        ops_clip_count = int(st.number_input("Clips / gesture", min_value=1, max_value=20, value=5, step=1, key="ops_clip_count"))
    with p4:
        ops_clip_seconds = float(st.number_input("Clip seconds", min_value=1.0, max_value=12.0, value=3.5, step=0.5, key="ops_clip_seconds"))
    ops_pairs = st.text_input("Batch profile pairs (CAM:PROFILE ...)", value="0:default", key="ops_pairs")

    a1, a2, a3 = st.columns(3)
    with a1:
        if st.button("Run Smoke Checks", key="ops_smoke"):
            with st.spinner("Running smoke checks..."):
                run_task_and_record("Smoke Checks", path_in_root("scripts", "smoke_checks.py"), args=[], timeout_sec=300)
        if st.button("Generate Sample Data", key="ops_sample_gen"):
            with st.spinner("Generating sample data..."):
                run_task_and_record("Generate Sample Data", path_in_root("scripts", "create_sample_data.py"), args=[], timeout_sec=300)
        if st.button("Check Sample Data", key="ops_sample_check"):
            with st.spinner("Checking sample data..."):
                run_task_and_record("Check Sample Data", path_in_root("scripts", "create_sample_data.py"), args=["--check"], timeout_sec=120)
        if st.button("Build Gesture Manifest From Clips", key="ops_build_manifest"):
            with st.spinner("Building gesture manifest..."):
                run_task_and_record(
                    "Build Gesture Manifest",
                    path_in_root("scripts", "build_gesture_manifest.py"),
                    args=[
                        "--clips_dir",
                        path_in_root("sample_data", "gestures", "clips"),
                        "--output",
                        path_in_root("sample_data", "gestures", "manifest.json"),
                        "--include_negative_nohand",
                    ],
                    timeout_sec=120,
                )
        if st.button("Record Gesture Clips", key="ops_record_clips"):
            with st.spinner("Launching clip recorder..."):
                run_task_and_record(
                    "Record Gesture Clips",
                    path_in_root("scripts", "record_gesture_clips.py"),
                    args=[
                        "--camera_index",
                        str(ops_air_cam),
                        "--clips_per_gesture",
                        str(ops_clip_count),
                        "--seconds",
                        str(ops_clip_seconds),
                    ],
                    timeout_sec=7200,
                )

    with a2:
        if st.button("Launch Gesture Tuning", key="ops_air_tune"):
            launch_project_and_record("P3_TUNE", task_name="Launch Gesture Tuning", show_feedback=True)
        if st.button("Recalibrate + Save Next-Gen Profile", key="ops_air_recal"):
            with st.spinner("Running next-gen recalibration..."):
                run_task_and_record(
                    "Next-Gen Recalibration",
                    path_in_root("Hand_Tracking_Optical_Flow", "recalibrate_nextgen.py"),
                    args=["--camera_index", str(ops_air_cam), "--profile", ops_air_profile.strip() or "default"],
                    timeout_sec=1800,
                )
        if st.button("Batch Recalibrate Profiles", key="ops_air_recal_batch"):
            pairs = [part.strip() for part in ops_pairs.split() if part.strip()]
            if not pairs:
                st.warning("Provide at least one pair in format CAM:PROFILE (example: 0:desk_cam 1:overhead).")
            else:
                with st.spinner("Running batch recalibration..."):
                    run_task_and_record(
                        "Batch Next-Gen Recalibration",
                        path_in_root("scripts", "recalibrate_profiles.py"),
                        args=["--pairs", *pairs],
                        timeout_sec=5400,
                    )
        if st.button("Launch Next-Gen Air Writing", key="ops_air_next"):
            launch_project_and_record("P3_NEXT", task_name="Launch Next-Gen Air Writing", show_feedback=True)
        if st.button("Launch 3D Air Draw Prototype", key="ops_air_3d"):
            launch_project_and_record("P3_3D", task_name="Launch 3D Air Draw Prototype", show_feedback=True)
        if st.button("Launch Camera Setup", key="ops_cam_setup"):
            launch_project_and_record("P4_SETUP", task_name="Launch Camera Setup", show_feedback=True)
        if st.button("Launch Calibration Capture", key="ops_cam_capture"):
            launch_project_and_record("P4_CAPTURE", task_name="Launch Calibration Capture", show_feedback=True)
        if st.button("Run Calibration on Sample Data", key="ops_cam_calib_sample"):
            with st.spinner("Running sample calibration..."):
                run_task_and_record(
                    "Sample Camera Calibration",
                    path_in_root("Camera_Estimation", "calibrate_camera.py"),
                    args=[
                        "--images_dir", path_in_root("sample_data", "camera_estimation", "calibration_images"),
                        "--pattern", "*.png",
                        "--output", path_in_root("Camera_Estimation", "data", "camera_calibration.npz"),
                        "--report", path_in_root("Camera_Estimation", "data", "calibration_report.json"),
                    ],
                    timeout_sec=600,
                )

    with a3:
        onnx_model = st.selectbox("ONNX model", ["optic_disc"], key="ops_onnx_model")
        ckpt = st.text_input("Checkpoint path", value=path_in_root("checkpoints", "best_model.pth"), key="ops_onnx_ckpt")
        out = st.text_input("Output path", value=path_in_root("exports", "optic_disc_unet.onnx"), key="ops_onnx_out")
        c1, c2 = st.columns(2)
        with c1:
            img_size = int(st.number_input("Image size", min_value=64, max_value=2048, value=256, step=32))
        with c2:
            opset = int(st.number_input("Opset", min_value=11, max_value=20, value=17, step=1))

        if st.button("Export ONNX", key="ops_export_onnx"):
            with st.spinner("Exporting ONNX..."):
                run_task_and_record(
                    "ONNX Export",
                    path_in_root("scripts", "export_onnx.py"),
                    args=["--model", onnx_model, "--checkpoint", ckpt, "--output", out, "--img_size", str(img_size), "--opset", str(opset)],
                    timeout_sec=1200,
                )

    st.subheader("Gesture Regression Harness")
    g1, g2, g3 = st.columns(3)
    with g1:
        reg_manifest = st.text_input(
            "Manifest path",
            value=path_in_root("sample_data", "gestures", "manifest_ci.json"),
            key="ops_reg_manifest",
        )
    with g2:
        reg_profile = st.text_input("Profile", value="default", key="ops_reg_profile")
    with g3:
        reg_hand = st.selectbox("Dominant hand", ["Right", "Left"], key="ops_reg_hand")

    g4, g5 = st.columns(2)
    with g4:
        reg_max_frames = int(
            st.number_input(
                "Max frames per clip (0 = full)",
                min_value=0,
                max_value=100000,
                value=0,
                step=30,
                key="ops_reg_max_frames",
            )
        )
    with g5:
        reg_report = st.text_input(
            "Report output",
            value=path_in_root("exports", "gesture_regression_report.json"),
            key="ops_reg_report",
        )

    g6, g7 = st.columns(2)
    with g6:
        reg_onnx = st.text_input("Optional ONNX gesture model", value="", key="ops_reg_onnx")
    with g7:
        reg_onnx_conf = float(
            st.number_input(
                "ONNX min confidence",
                min_value=0.0,
                max_value=1.0,
                value=0.62,
                step=0.01,
                key="ops_reg_onnx_conf",
            )
        )

    if st.button("Run Gesture Regression", key="ops_reg_run"):
        manifest_path = reg_manifest.strip()
        onnx_path = reg_onnx.strip()
        if not manifest_path or not os.path.isfile(manifest_path):
            st.error(f"Manifest file not found: {manifest_path or '[empty]'}")
        elif onnx_path and not os.path.isfile(onnx_path):
            st.error(f"ONNX model file not found: {onnx_path}")
        else:
            with st.spinner("Running gesture regression..."):
                reg_args = [
                    "--manifest",
                    manifest_path,
                    "--report",
                    reg_report.strip() or path_in_root("exports", "gesture_regression_report.json"),
                    "--profile",
                    reg_profile.strip() or "default",
                    "--dominant_hand",
                    reg_hand,
                    "--max_frames",
                    str(reg_max_frames),
                ]
                if onnx_path:
                    reg_args.extend(["--onnx_gesture_model", onnx_path, "--onnx_min_confidence", str(reg_onnx_conf)])
                run_task_and_record(
                    "Gesture Regression",
                    path_in_root("scripts", "gesture_regression.py"),
                    args=reg_args,
                    timeout_sec=1800,
                )

    active = st.session_state.get("active_task")
    if isinstance(active, dict):
        st.info(f"Task status: {active.get('task','N/A')} | {active.get('status','Idle')} | {active.get('updated_at','')}")

    with st.expander("Latest Task Output", expanded=True):
        render_task_result()

    st.subheader("Recent Task History")
    h1, h2 = st.columns([1, 1])
    with h1:
        if st.button("Clear Task History", key="ops_clear_task_history"):
            st.session_state["task_history"] = []
            st.success("Task history cleared.")
    with h2:
        if st.button("Clear Camera Diagnostics History", key="ops_clear_cam_history"):
            st.session_state["camera_diag_history"] = []
            st.success("Camera diagnostics history cleared.")
    history = st.session_state.get("task_history", [])
    if history:
        st.dataframe(history, use_container_width=True, hide_index=True)
    else:
        st.caption("No task history yet.")

    d1, d2 = st.columns(2)
    with d1:
        st.subheader("Dependency Checks")
        st.dataframe(get_dependency_rows(), use_container_width=True, hide_index=True)
    with d2:
        st.subheader("Camera Diagnostics History")
        if st.button("Run Quick Camera Diagnostic", key="ops_quick_cam_diag"):
            with st.spinner("Running camera diagnostic..."):
                rep = run_camera_health_check(camera_index=0, sample_frames=60, max_consecutive_drops=5, max_reinits=2)
                st.session_state["camera_diag_report"] = rep
                append_camera_history(rep)
        cam_hist = st.session_state.get("camera_diag_history", [])
        if cam_hist:
            st.dataframe(cam_hist, use_container_width=True, hide_index=True)
        else:
            st.caption("No camera diagnostics history yet.")

    st.subheader("Artifact Center")
    limit = int(st.slider("Artifacts shown", min_value=10, max_value=100, value=30, step=10))
    artifacts_all = list_recent_artifacts(limit=limit)
    ext_options = sorted({Path(str(r["Path"])).suffix.lower() for r in artifacts_all if Path(str(r["Path"])).suffix})
    af1, af2 = st.columns([2, 1])
    with af1:
        path_query = st.text_input("Artifact path filter", value="", key="artifact_path_query")
    with af2:
        selected_exts = st.multiselect("Extensions", options=ext_options, default=ext_options, key="artifact_ext_filter")
    artifacts = []
    for row in artifacts_all:
        p = str(row["Path"])
        ext = Path(p).suffix.lower()
        if selected_exts and ext not in selected_exts:
            continue
        if path_query.strip() and path_query.strip().lower() not in p.lower():
            continue
        artifacts.append(row)

    st.caption(f"Artifacts matched: {len(artifacts)}")
    if artifacts:
        st.dataframe(artifacts, use_container_width=True, hide_index=True)
        selected = st.selectbox("Selected artifact", [r["Path"] for r in artifacts], key="artifact_select")
        abs_path = BASE_PATH / selected
        st.caption("Copy-ready absolute path:")
        st.code(str(abs_path), language="text")
        if os.name == "nt" and st.button("Open Containing Folder", key="open_artifact_folder"):
            try:
                os.startfile(str(abs_path.parent))  # type: ignore[attr-defined]
                st.success(f"Opened folder: {abs_path.parent}")
            except Exception as exc:
                st.error(f"Could not open folder: {exc}")
    else:
        st.caption("No artifacts found in tracked directories.")

st.divider()
st.caption("Powered by Antigravity CV Suite | Windows launcher dashboard")
