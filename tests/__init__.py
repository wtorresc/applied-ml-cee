"""Run tests with the same sibling imports as the command-line scripts."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _folder in ("lectures/figures", "lectures/tools", "scripts"):
    sys.path.insert(0, str(_ROOT / _folder))
