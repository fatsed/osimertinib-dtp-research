"""Compatibility entry point; implementation lives in src/rankcert/reference.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from rankcert.reference import lower, bounds, box
