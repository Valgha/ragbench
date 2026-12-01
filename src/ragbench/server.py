"""ASGI entrypoint: ``uvicorn ragbench.server:app``. Preloads RAGBENCH_PRELOAD (jsonl) if set."""

import os
from pathlib import Path

from ragbench.api import create_app

_preload = os.environ.get("RAGBENCH_PRELOAD")
app = create_app(preload=Path(_preload) if _preload else None)
