"""Expose the project root for T2M imports when running a script directly."""
import sys
from pathlib import Path

_T2M_ROOT = Path(__file__).resolve().parent.parent
_root = str(_T2M_ROOT.parent)
if _root not in sys.path:
    sys.path.insert(0, _root)
