"""Expose the project root for NA imports when running a script directly."""
import sys
from pathlib import Path

_NA_ROOT = Path(__file__).resolve().parent.parent
_root = str(_NA_ROOT.parent)
if _root not in sys.path:
    sys.path.insert(0, _root)
