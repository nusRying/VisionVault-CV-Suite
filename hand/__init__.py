"""Unified hand-related utilities and demos.

This package consolidates the various gesture recognition and optical-flow
scripts scattered across multiple subprojects.  By importing from `hand`
submodules, other projects can share functionality and the codebase becomes
much easier to maintain.
"""

# Make submodules available at package level for convenience.
# Optional imports are guarded so lightweight utilities can run even when
# heavy optional dependencies (e.g., mediapipe) are not installed yet.
from . import hog_utils
from . import preprocessing
from . import optical_flow

try:  # pragma: no cover - depends on optional runtime packages
    from . import hand_detector
except Exception:
    hand_detector = None  # type: ignore[assignment]
