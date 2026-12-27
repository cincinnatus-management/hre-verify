"""Deterministic verification engine and anti-theater gate for AI workflows.

Pure Python standard library (zero third-party runtime dependencies).
Use lazy module attribute loading (PEP 562) so `python -m hre.sdk` runs
without emitting a runpy RuntimeWarning.
"""
from __future__ import annotations

__version__ = "0.2.0"

_LAZY_SDK_EXPORTS = (
    "HREClient",
    "decide",
    "evaluate_gate",
    "list_families",
    "plan_only",
    "run_operator",
    "verify_claims",
)

__all__ = ["__version__", *_LAZY_SDK_EXPORTS]


def __getattr__(name: str):
    if name in _LAZY_SDK_EXPORTS:
        from hre import sdk

        return getattr(sdk, name)
    raise AttributeError(f"module 'hre' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted([*globals().keys(), *_LAZY_SDK_EXPORTS])
