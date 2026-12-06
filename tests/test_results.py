"""The README results table must match the evidence in runs/."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_readme_table_matches_runs():
    done = subprocess.run([sys.executable, str(ROOT / "make_results.py"), "--check"], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
