"""Compatibility entry point; implementation lives in src/rankcert/classical.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from rankcert.classical import chain_lower, chain_bounds, gap_bound
