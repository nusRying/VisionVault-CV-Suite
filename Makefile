PYTHON ?= python
PAIRS ?= 0:default

.PHONY: install install-dev run smoke sample-data regression regression-ci record-gestures build-gesture-manifest recalibrate-profiles export-onnx ci

install:
	$(PYTHON) -m pip install -r requirements-pinned.txt

install-dev:
	$(PYTHON) -m pip install -r requirements.txt

run:
	$(PYTHON) -m streamlit run dashboard.py

smoke:
	$(PYTHON) scripts/smoke_checks.py

sample-data:
	$(PYTHON) scripts/create_sample_data.py

regression:
	$(PYTHON) scripts/gesture_regression.py --manifest sample_data/gestures/manifest.json --report exports/gesture_regression_report.json

regression-ci:
	$(PYTHON) scripts/gesture_regression.py --manifest sample_data/gestures/manifest_ci.json --report exports/gesture_regression_ci_report.json

record-gestures:
	$(PYTHON) scripts/record_gesture_clips.py --camera_index 0 --clips_per_gesture 5 --seconds 3.5

build-gesture-manifest:
	$(PYTHON) scripts/build_gesture_manifest.py --include_negative_nohand

recalibrate-profiles:
	$(PYTHON) scripts/recalibrate_profiles.py --pairs $(PAIRS)

export-onnx:
	$(PYTHON) scripts/export_onnx.py --model optic_disc

ci:
	$(PYTHON) -m compileall -q .
	$(PYTHON) scripts/create_sample_data.py
	$(PYTHON) scripts/smoke_checks.py
	$(PYTHON) scripts/gesture_regression.py --manifest sample_data/gestures/manifest_ci.json --report exports/gesture_regression_ci_report.json
