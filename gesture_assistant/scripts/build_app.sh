#!/usr/bin/env bash
# Build "Gesture Assistant.app" with PyInstaller and install it to /Applications.
# Usage: scripts/build_app.sh [--no-install]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-$HOME/anaconda3/envs/jarvis/bin/python}"
APP_NAME="Gesture Assistant.app"
cd "$ROOT"

for f in mlp.pt svm.pkl rf.pkl metadata.json; do
  [[ -f "models/$f" ]] || { echo "models/$f missing - run 'python -m src.train' first." >&2; exit 1; }
done
if [[ ! -f models/base_landmarks.npz ]]; then
  echo "Exporting base landmarks for in-app retraining..."
  "$PY" -m src.custom_gestures --export-base
fi

echo "Rendering icon..."
QT_QPA_PLATFORM=offscreen "$PY" -m macos.make_icon

echo "Running PyInstaller (takes a few minutes)..."
"$PY" -m PyInstaller --noconfirm --clean \
  --distpath "$ROOT/dist" --workpath "$ROOT/build" macos/GestureAssistant.spec

APP="$ROOT/dist/$APP_NAME"
echo "Ad-hoc signing..."
codesign --force --deep --sign - "$APP"

if [[ "${1:-}" != "--no-install" ]]; then
  pkill -f "$APP_NAME/Contents/MacOS" 2>/dev/null || true
  rm -rf "/Applications/$APP_NAME"
  ditto "$APP" "/Applications/$APP_NAME"
  echo "Installed to /Applications/$APP_NAME"
else
  echo "Built $APP"
fi
