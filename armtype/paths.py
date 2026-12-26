"""Persistent paths inside the Modal container."""

import os
from pathlib import Path


# Keep the standard Volume locations together so remote jobs share the same layout.
WORKSPACE = Path("/workspace")
DATA = WORKSPACE / "data"
MODELS = WORKSPACE / "models"
RUNS = WORKSPACE / "runs"
CACHE = WORKSPACE / "cache"


# Require a Modal task so remote jobs cannot accidentally run on the workstation.
def require_modal() -> None:
    """Require a Modal container before data processing or model execution."""
    if not os.environ.get("MODAL_TASK_ID"):
        raise RuntimeError("Run model and dataset code in a Modal container.")
