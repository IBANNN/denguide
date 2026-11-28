"""Point WORK_DIR at a temporary folder before any src module is imported."""
import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
_TMP_DIR = tempfile.mkdtemp(prefix="denguide_test_")
os.environ["DENGUIDE_DIR"] = _TMP_DIR
atexit.register(shutil.rmtree, _TMP_DIR, ignore_errors=True)