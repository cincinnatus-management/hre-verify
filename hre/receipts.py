"""Atomic computational receipts shared by typed and translated CLI inputs."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile


def write_receipt(filename, payload):
    """Publish one complete receipt atomically for either success or failure."""
    target = Path(filename)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent,
                                         prefix=target.name + ".", suffix=".tmp", delete=False) as handle:
            temporary = handle.name
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, target)
    finally:
        if temporary and Path(temporary).exists():
            Path(temporary).unlink()
    return target.resolve()
