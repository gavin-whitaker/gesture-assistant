# Gesture Assistant

Real-time static hand-gesture recognition that drives desktop actions.
**MediaPipe Hands** extracts 21 3D landmarks. Engineered invariant features
feed lightweight classifiers (**SVM**, **Random Forest**, **PyTorch MLP**),
which are benchmarked against a **rule-based heuristic** on a 6-class subset
of **HaGRID**. Confirmed gestures are debounced over time and trigger
user-defined macros (shortcuts, media keys, apps, window tiling, scripts).

A macOS menu bar app, **Gesture Assistant.app**, wraps the assistant in a
dashboard where every binding, macro, setting and even the gesture set can be
changed (see [Desktop app](#desktop-app)).

Default bindings (all editable in the app):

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
gesture-assistant/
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
│   ├── ablation.py            # feature, mirror, learning-curve & debounce ablations
│   ├── debouncer.py           # temporal sliding-window debouncer
│   ├── pipeline.py            # frame -> MediaPipe -> features -> label
│   ├── profile.py             # settings, macros and bindings (JSON profile)
│   ├── triggers.py            # tap / repeat / hold / combo matching
│   ├── macros.py              # macro step types and runner
│   ├── assistant.py           # recognizer + debouncer + triggers + macros
│   ├── custom_gestures.py     # sample recording and model retraining
│   ├── camera.py, overlay.py  # camera opening, on-frame drawing
│   ├── failure_analysis.py    # robustness under perturbations
│   ├── presentation_figures.py # render summary plots to reports/presentation/
│   └── live_app.py            # OpenCV-window version of the assistant
├── app/                   # PySide6 dashboard + menu bar app
├── macos/                 # PyInstaller spec, launcher, icon renderer
├── models/                # svm.pkl, rf.pkl, mlp.pt, metadata.json, base_landmarks.npz
├── reports/               # benchmark + failure analysis outputs
├── scripts/               # jarvis launchers, build_app.sh
├── tests/                 # pytest unit tests
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

## Setup

MediaPipe 0.10.15 (which provides the `mp.solutions.hands` API) requires
Python 3.9–3.12. The project was developed with Python 3.11:

```bash
git clone https://github.com/gavin-whitaker/gesture-assistant.git
cd gesture-assistant
conda create -n jarvis python=3.11 -y
conda activate jarvis
pip install -r requirements.txt
```

Kaggle credentials are needed for the dataset download: either
`~/.kaggle/kaggle.json`, `~/.kaggle/access_token`, or the `KAGGLE_USERNAME` /
`KAGGLE_KEY` environment variables.

**macOS permissions.** In System Settings > Privacy & Security, grant your
terminal or IDE **Camera** access (for the live app) and **Accessibility**
access (so PyAutoGUI key events reach other apps).

## Pipeline

Run all commands from the repository root:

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

# 5. Robustness & ablations: perturbations, feature blocks, mirror, debounce
python -m src.failure_analysis --per-class 60
python -m src.ablation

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

## Desktop app

Run it from source with `python -m app` (add `--background` to start hidden in
the menu bar), or build and install the standalone app:

```bash
scripts/build_app.sh            # builds dist/, installs to /Applications
scripts/build_app.sh --no-install
```

The build needs the trained models in `models/` and takes a few minutes. The
first launch asks for camera access. Shortcuts and window moves also need
**Gesture Assistant** enabled under System Settings > Privacy & Security >
Accessibility. Because the app is ad-hoc signed, macOS may ask again after
each rebuild.

The dashboard has five tabs:

* **Live:** camera preview, recognized gesture, confidence, hold progress and
  an activity log. Start/stop and dry run.
* **Bindings:** connect a gesture to a macro. Triggers are a tap (optionally
  repeating while held), a hold for N seconds, or a combo of two gestures
  within a time window, each for any hand or only the left or right hand.
  When a gesture also has a hold or starts a combo, its tap fires on release
  so the two don't collide.
* **Macros:** ordered steps: keyboard shortcut, key press, typed text, media
  key, open app or URL, move/resize the front window, AppleScript, shell
  command, notification, delay, or close the camera. Each macro can be test
  run after a 3-second delay.
* **Gestures:** record samples of a new gesture (or more samples of a
  built-in one) from the camera, then retrain. Retraining combines the
  bundled HaGRID landmarks with your samples and takes about a minute; the
  original model can be restored at any time.
* **Settings:** camera, model, confidence and timing, dry run, start on
  launch, launch at login, permission status, and reset to defaults.

Closing the window keeps the assistant running in the menu bar. User data
lives in `~/Library/Application Support/GestureAssistant/` (`profile.json`,
recorded samples, the retrained model); the log is
`~/Library/Logs/GestureAssistant.log`. The `jarvis` command and
`python -m src.live_app` read the same profile.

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

The confirmed gesture stream then goes to the trigger engine
(`triggers.py`):

* A binding won't fire again within `COOLDOWN_SECONDS = 1.0`.
* A tap fires once per continuous run of the gesture, until the hand
  changes or leaves the frame.
* The exception is repeating taps (volume up/down by default), which fire
  once per cooldown while held.

## Results

Offline benchmark on the held-out 20% stratified test split (`n = 1911` samples):

| Model | Accuracy | Macro F1 | Latency (ms / sample) |
|---|---:|---:|---:|
| Heuristic | 96.49% | 0.9636 | 0.0160 |
| SVM (RBF) | 99.06% | 0.9904 | 0.0973 |
| Random Forest | 99.32% | 0.9931 | 0.0214 |
| PyTorch MLP | 99.27% | 0.9925 | 0.0090 |

`python -m src.evaluate` writes `reports/metrics_summary.md`,
`per_class_accuracy.csv`, and `confusion_<model>.png`.
`python -m src.failure_analysis` writes `reports/failure_analysis.{csv,md,png}`.
`python -m src.ablation` writes `reports/ablation.md` and supporting CSVs.

## License

MIT — see [LICENSE](LICENSE).
