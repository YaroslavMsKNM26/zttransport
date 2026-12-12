import os
import sys
import tempfile
from pathlib import Path

_tmp = tempfile.mkdtemp()
os.environ.setdefault("ZT_DB", os.path.join(_tmp, "test.db"))
os.environ.setdefault("ZT_MODELS", os.path.join(_tmp, "models"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
