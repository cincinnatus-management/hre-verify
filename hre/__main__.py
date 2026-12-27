"""Allow running the standalone CLI via `python -m hre`."""
from __future__ import annotations

from hre.sdk import cli

if __name__ == "__main__":
    raise SystemExit(cli())
