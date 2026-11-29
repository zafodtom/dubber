from __future__ import annotations

import subprocess
import sys
from pathlib import Path


target = Path(sys.argv[1])
target.parent.mkdir(parents=True, exist_ok=True)
result = subprocess.run([sys.executable, "-m", "pip", "freeze", "--all"], check=True, capture_output=True, text=True)
target.write_text("# Exact build environment (including transitive dependencies)\n" + result.stdout, encoding="utf-8")
