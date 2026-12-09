# PyInstaller spec for Gesture Assistant.app. Build with scripts/build_app.sh.
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT = Path(SPECPATH).parent
MODEL_FILES = ["mlp.pt", "svm.pkl", "rf.pkl", "metadata.json", "base_landmarks.npz"]

datas = [(str(ROOT / "models" / f), "models") for f in MODEL_FILES]
datas += [(str(ROOT / "app" / "assets" / f), "app/assets") for f in ("icon.png", "tray.png")]
datas += collect_data_files("mediapipe", includes=["**/*.tflite", "**/*.binarypb", "**/*.txt"])
binaries = collect_dynamic_libs("mediapipe")

a = Analysis(
    [str(ROOT / "macos" / "launcher.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=[
        "AppKit", "Quartz", "Foundation",
        "sklearn.svm", "sklearn.ensemble", "sklearn.pipeline", "sklearn.preprocessing",
    ],
    excludes=[
        "seaborn", "tkinter", "jupyter", "notebook", "kaggle",
        "pytest", "torchvision", "torchaudio", "tensorboard", "tensorflow", "jax", "jaxlib",
        "sounddevice", "dask", "cupy", "IPython", "jinja2", "pygments",
        "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtQuick",
        "PySide6.QtQml", "PySide6.Qt3DCore", "PySide6.QtCharts", "PySide6.QtDataVisualization",
        "PySide6.QtMultimedia", "PySide6.QtPdf", "PySide6.QtDesigner",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Gesture Assistant",
    console=False,
    argv_emulation=False,
    codesign_identity=None,
)
coll = COLLECT(exe, a.binaries, a.datas, name="Gesture Assistant")
app = BUNDLE(
    coll,
    name="Gesture Assistant.app",
    icon=str(ROOT / "macos" / "GestureAssistant.icns"),
    bundle_identifier="com.gavinwhitaker.gestureassistant",
    version="1.0.0",
    info_plist={
        "CFBundleDisplayName": "Gesture Assistant",
        "LSMinimumSystemVersion": "12.0",
        "NSHighResolutionCapable": True,
        "NSCameraUsageDescription":
            "Gesture Assistant watches your hand through the camera to recognize gestures.",
        "NSAppleEventsUsageDescription":
            "Gesture Assistant runs your macros, e.g. moving windows or controlling apps.",
    },
)
