"""Make ``src`` importable and keep tests away from the real user profile."""

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("GESTURE_ASSISTANT_HOME", tempfile.mkdtemp(prefix="ga-test-"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
