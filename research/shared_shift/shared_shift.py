"""Compatibility entry point; implementation lives in src/rankcert/shared_threshold.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from rankcert.shared_threshold import cutoff_interval, ba_bounds, calls, checked_cutoff_interval
