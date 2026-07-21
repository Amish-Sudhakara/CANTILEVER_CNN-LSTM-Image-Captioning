"""Verify the copied deployment bundle without importing TensorFlow."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.artifact_loader import verify_artifact_manifest


if __name__ == "__main__":
    verified = verify_artifact_manifest(ROOT / "artifacts")
    print(f"Verified {len(verified)} artifacts:")
    for name in verified:
        print(f"  {name}")
