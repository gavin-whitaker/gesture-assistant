# Gesture-Controlled Desktop Assistant (CS 5680 Application Track)

Real-time static hand-gesture recognition that drives desktop actions.
**MediaPipe Hands** extracts 21 3D landmarks. Engineered invariant features
feed lightweight classifiers (**SVM**, **Random Forest**, **PyTorch MLP**),
which are benchmarked against a **rule-based heuristic** on a 6-class subset
of **HaGRID**. Confirmed gestures are debounced over time and mapped to OS
actions via **PyAutoGUI**.

| Gesture | Description | Action |
|---|---|---|
| `palm` | Open palm | Toggle play/pause media |
| `fist` | Closed fist | Mute system audio |
| `like` | Thumbs up | Volume up (repeats while held) |
| `dislike` | Thumbs down | Volume down (repeats while held) |
| `peace` | V-sign | App switch (Cmd+Tab on macOS, Alt+Tab elsewhere) |
| `ok` | OK sign | Hold for 1 s to close the camera |

## Project layout

```text
gesture_assistant/
├── data/
│   ├── raw_hagrid/        # <class>/*.jpg + annotations/<class>.json
│   ├── custom_samples/    # optional webcam captures: <class>/*.jpg
│   └── processed/         # hagrid_landmarks.csv, split_indices.json
├── src/
│   ├── config.py              # paths, classes, MediaPipe + debounce params
│   ├── feature_engineering.py # invariant 93-D feature vector
│   ├── data_download.py       # Kaggle HaGRID subset download/filter
│   ├── dataset_extractor.py   # images -> MediaPipe -> features CSV
│   ├── baseline_heuristic.py  # rule-based classifier
│   ├── models.py              # SVM, RF, PyTorch MLP (+ loader)
│   ├── train.py               # stratified split, training, tuning
│   ├── evaluate.py            # metrics, per-class accuracy, confusion matrices
│   ├── debouncer.py           # temporal sliding-window debouncer
│   ├── desktop_actions.py     # PyAutoGUI action layer
│   ├── failure_analysis.py    # robustness under perturbations
│   └── live_app.py            # real-time webcam application
├── models/                # svm.pkl, rf.pkl, mlp.pt, metadata.json
├── reports/               # benchmark + failure analysis outputs
└── tests/                 # pytest unit tests
```

## Setup

MediaPipe 0.10.14 (which provides the `mp.solutions.hands` API) requires
Python 3.9–3.12. The project was developed with Python 3.11:

```bash
conda create -n jarvis python=3.11 -y
conda activate jarvis
cd gesture_assistant
pip install -r requirements.txt
```

Kaggle credentials are needed for the dataset download: either
`~/.kaggle/kaggle.json`, `~/.kaggle/access_token`, or the `KAGGLE_USERNAME` /
`KAGGLE_KEY` environment variables.

**macOS permissions.** In System Settings > Privacy & Security, grant your
terminal or IDE **Camera** access (for the live app) and **Accessibility**
access (so PyAutoGUI key events reach other apps).

## Pipeline

Run all commands from `gesture_assistant/`:

```bash
# 1. Download the HaGRID 30k/384p sample (~860 MB) and keep the 6 classes
python -m src.data_download

# 2. Extract MediaPipe landmarks + features
#    (images are cropped to the HaGRID gesture box)
python -m src.dataset_extractor            # --limit-per-class N for a quick run

# 3. Train SVM / RF / MLP (80/20 stratified split, mirror augmentation)
python -m src.train                        # add --tune for GridSearchCV

# 4. Offline benchmark: metrics, per-class accuracy, confusion matrices
python -m src.evaluate

# 5. Robustness: low light, noise, motion blur, rotation
python -m src.failure_analysis --per-class 60

# 6. Live webcam assistant (start with --dry-run to only log actions)
python -m src.live_app --model mlp --dry-run
python -m src.live_app --model svm
```

### Quick launch

`scripts/jarvis` starts the live app from any directory, and extra flags pass
through to it. `scripts/jarvis-launch` opens it in a new iTerm window, which
reuses iTerm's Camera and Accessibility permissions. Link both into your PATH:

```bash
ln -sf "$PWD/scripts/jarvis" ~/.local/bin/jarvis
ln -sf "$PWD/scripts/jarvis-launch" ~/.local/bin/jarvis-launch
jarvis --dry-run
```

To start it with a global keyboard shortcut, use the Shortcuts app:

1. Create a new shortcut and add a **Run Shell Script** action with the
   script `~/.local/bin/jarvis-launch`.
2. Open the shortcut's details and use **Add Keyboard Shortcut**, for example
   Ctrl+Opt+Cmd+J.

To close the camera, hold the OK sign for about a second, or press `q`.

To use your own captures, place images in `data/custom_samples/<class>/` and run:

```bash
python -m src.dataset_extractor --input data/custom_samples \
    --output data/processed/custom_landmarks.csv --no-crop
```

Run the tests with `python -m pytest -q`.

## Method

### Features (`feature_engineering.py`)

For landmarks \(P_i=(x_i,y_i,z_i)\), \(i\in[0,20]\), with x/y rescaled by the
image width/height so the aspect ratio is correct:

1. **Translation invariance:** \(P_i' = P_i - P_0\) (wrist centering).
2. **Scale invariance:** \(\hat P_i = P_i' / \max_i \lVert P_i' \rVert_2\).
3. **Pairwise distances:** the 15 distances among the wrist and the five
   fingertips (0, 4, 8, 12, 16, 20).
4. **Joint angles:** \(\theta = \arccos\frac{v_1\cdot v_2}{\lVert v_1\rVert\lVert v_2\rVert}\)
   at the three inner joints of every finger (MCP/PIP/DIP; CMC/MCP/IP for the
   thumb). That gives 15 angles.

The result is \(63 + 15 + 15 = 93\) features. Blocks 3 and 4 are also
rotation invariant, which the unit tests verify.

### Heuristic baseline (`baseline_heuristic.py`)

* A finger counts as extended when its tip lies beyond its PIP joint along
  the hand's up axis. For an upright hand this is the classic `tip.y < pip.y`
  test.
* The thumb counts as extended based on the 4-to-17 distance, normalized by
  palm size.
* Thumb direction separates like from dislike.
* Thumb-index tip contact identifies OK.

### Models (`models.py`)

* **SVM:** `StandardScaler` followed by `SVC(kernel='rbf', C=10, probability=True)`.
* **Random Forest:** `RandomForestClassifier(n_estimators=100)`.
* **MLP:** `Linear(93,128)`, ReLU, `Dropout(0.2)`, `Linear(128,64)`, ReLU,
  `Linear(64,6)`. Trained with Adam and cross-entropy, keeping the best
  weights on a 10% validation split.

Training adds horizontally mirrored copies of the training hands, so models
work for left and right hands and with the mirrored live feed.

### Debouncing (`debouncer.py`)

A gesture is confirmed when at least `CONSISTENCY_THRESHOLD = 5` of the last
`WINDOW_SIZE = 7` frames agree. When it fires:

* It must wait out `COOLDOWN_SECONDS = 1.0` since the previous trigger.
* It won't fire again until the hand changes or leaves the frame.
* The exception is volume up/down, which repeat once per cooldown while held.

## Results

`python -m src.evaluate` writes `reports/metrics_summary.md`,
`per_class_accuracy.csv`, and `confusion_<model>.png`.
`python -m src.failure_analysis` writes `reports/failure_analysis.{csv,md,png}`.
