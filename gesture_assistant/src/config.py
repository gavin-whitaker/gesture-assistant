"""Centralized configuration for the Gesture-Controlled Desktop Assistant.

All paths, class definitions, MediaPipe parameters, feature dimensions,
action mappings, and real-time hyperparameters live here so every module
shares a single source of truth.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_HAGRID_DIR = DATA_DIR / "raw_hagrid"
CUSTOM_SAMPLES_DIR = DATA_DIR / "custom_samples"
PROCESSED_DIR = DATA_DIR / "processed"
HAGRID_CSV = PROCESSED_DIR / "hagrid_landmarks.csv"
CUSTOM_CSV = PROCESSED_DIR / "custom_landmarks.csv"
SPLIT_FILE = PROCESSED_DIR / "split_indices.json"

MODELS_DIR = PROJECT_ROOT / "models"
SVM_PATH = MODELS_DIR / "svm.pkl"
RF_PATH = MODELS_DIR / "rf.pkl"
MLP_PATH = MODELS_DIR / "mlp.pt"
METADATA_PATH = MODELS_DIR / "metadata.json"

REPORTS_DIR = PROJECT_ROOT / "reports"

# ---------------------------------------------------------------------------
# Gesture classes
# ---------------------------------------------------------------------------
CLASSES: list[str] = ["palm", "fist", "like", "dislike", "peace", "ok"]
CLASS_TO_ID: dict[str, int] = {name: i for i, name in enumerate(CLASSES)}
ID_TO_CLASS: dict[int, str] = {i: name for name, i in CLASS_TO_ID.items()}
NUM_CLASSES = len(CLASSES)

# ---------------------------------------------------------------------------
# MediaPipe Hands
# ---------------------------------------------------------------------------
MP_STATIC_CONFIG = {
    "static_image_mode": True,
    "max_num_hands": 1,
    "min_detection_confidence": 0.7,
}
MP_STREAM_CONFIG = {
    "static_image_mode": False,
    "max_num_hands": 1,
    "min_detection_confidence": 0.7,
    "min_tracking_confidence": 0.5,
}

# ---------------------------------------------------------------------------
# Landmark topology and feature dimensions
# ---------------------------------------------------------------------------
NUM_LANDMARKS = 21
WRIST = 0
FINGERTIPS = [4, 8, 12, 16, 20]
PIP_JOINTS = [6, 10, 14, 18]

# Each finger chain from wrist to tip: (wrist, mcp/cmc, pip/mcp, dip/ip, tip)
FINGER_CHAINS: list[list[int]] = [
    [0, 1, 2, 3, 4],      # thumb
    [0, 5, 6, 7, 8],      # index
    [0, 9, 10, 11, 12],   # middle
    [0, 13, 14, 15, 16],  # ring
    [0, 17, 18, 19, 20],  # pinky
]

DISTANCE_LANDMARKS = [WRIST] + FINGERTIPS
NUM_COORD_FEATURES = NUM_LANDMARKS * 3                                 # 63
NUM_DISTANCE_FEATURES = len(DISTANCE_LANDMARKS) * (len(DISTANCE_LANDMARKS) - 1) // 2  # 15
NUM_ANGLE_FEATURES = len(FINGER_CHAINS) * 3                            # 15
FEATURE_DIM = NUM_COORD_FEATURES + NUM_DISTANCE_FEATURES + NUM_ANGLE_FEATURES  # 93
FEATURE_COLUMNS = [f"f{i}" for i in range(FEATURE_DIM)]
RAW_COLUMNS = [f"r{i}" for i in range(NUM_COORD_FEATURES)]

# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------
ACTION_MAP: dict[str, str] = {
    "palm": "play_pause",
    "fist": "mute",
    "like": "volume_up",
    "dislike": "volume_down",
    "peace": "app_switch",
    "ok": "quit",
}
ACTION_DESCRIPTIONS: dict[str, str] = {
    "play_pause": "Toggle Play/Pause Media",
    "mute": "Mute System Audio",
    "volume_up": "Volume Up",
    "volume_down": "Volume Down",
    "app_switch": "Next Track / App Switch",
    "custom_hotkey": "Custom Hotkey / Notification",
    "quit": "Close the camera",
}

# Holding this gesture for EXIT_HOLD_SECONDS closes the live app.
EXIT_GESTURE = "ok"
EXIT_HOLD_SECONDS = 1.0

# ---------------------------------------------------------------------------
# Real-time / debouncing
# ---------------------------------------------------------------------------
WINDOW_SIZE = 7
CONSISTENCY_THRESHOLD = 5
COOLDOWN_SECONDS = 1.0
MIN_CONFIDENCE = 0.6
TARGET_FPS = 30
# With an iPhone nearby, Continuity Camera takes index 0 and the built-in
# camera is 1; the live app falls back to other indices if this one fails.
CAMERA_INDEX = 1

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
SEED = 42
TEST_SIZE = 0.2
MLP_EPOCHS = 150
MLP_BATCH_SIZE = 64
MLP_LR = 1e-3
MLP_WEIGHT_DECAY = 1e-4
