# Dataset Download Quick Start

Only two projects require manual external dataset download:

1. Sign Language MNIST (`HOG_SVM_Gesture_Recognition`)
2. DRIVE (`Optic_Disc_Detection`)

Run commands from repository root:

```bash
cd "c:/Users/umair/Videos/CV Project 2"
```

## 1. Sign Language MNIST (HOG + SVM)

Dataset page: https://www.kaggle.com/datamunge/sign-language-mnist

Website flow:

1. Download `sign-language-mnist.zip`.
2. Place it in `HOG_SVM_Gesture_Recognition/downloads/`.
3. Run `python HOG_SVM_Gesture_Recognition/setup_dataset.py`.

CLI flow:

```bash
kaggle datasets download -d datamunge/sign-language-mnist -p HOG_SVM_Gesture_Recognition/downloads
python HOG_SVM_Gesture_Recognition/setup_dataset.py
```

Detailed doc: `HOG_SVM_Gesture_Recognition/DATASET_DOWNLOAD.md`

## 2. DRIVE (Optic Disc Detection)

Dataset page: https://drive.grand-challenge.org/

1. Request access.
2. Download DRIVE archive.
3. Place archive in `Optic_Disc_Detection/downloads/`.
4. Run `python Optic_Disc_Detection/setup_dataset.py`.

Detailed doc: `Optic_Disc_Detection/DATASET_DOWNLOAD.md`

## If You Only Need Demo/CI Runs

You can skip manual downloads and use deterministic sample assets:

```bash
python scripts/create_sample_data.py
python scripts/smoke_checks.py
python scripts/gesture_regression.py --manifest sample_data/gestures/manifest_ci.json
```
