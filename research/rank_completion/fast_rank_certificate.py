"""Compatibility entry point; implementation lives in src/rankcert/rank_completion.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from rankcert.rank_completion import lower, bounds
