"""Run this reproduction demo (equivalent to: python -m react_reproduction)."""
import subprocess
import sys
from pathlib import Path

subprocess.run([sys.executable, "-m", "react_reproduction"], cwd=Path(__file__).resolve().parents[1], check=True)
