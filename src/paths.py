"""Portable paths shared by the repository's pipeline stages.

Set ``SFBM_DATA_ROOT`` when large working data live outside the repository and
``SFBM_EXTERNAL_DATA_ROOT`` for raw videos and map/camera images. Generated
outputs can be redirected with ``SFBM_OUTPUT_ROOT``.
"""

from __future__ import annotations

import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("SFBM_DATA_ROOT", REPO_ROOT / "data")).expanduser().resolve()
EXTERNAL_DATA_ROOT = Path(
    os.environ.get("SFBM_EXTERNAL_DATA_ROOT", DATA_ROOT / "external")
).expanduser().resolve()
OUTPUT_ROOT = Path(
    os.environ.get("SFBM_OUTPUT_ROOT", REPO_ROOT / "outputs")
).expanduser().resolve()

INTERIM_DATA_ROOT = DATA_ROOT / "interim"
PROCESSED_DATA_ROOT = DATA_ROOT / "processed"
DERIVED_DATA_ROOT = DATA_ROOT / "derived"
CALIBRATION_DIR = REPO_ROOT / "config" / "calibration"


def ensure_directory(path: Path) -> Path:
    """Create an output directory and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path
