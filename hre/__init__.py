"""Hybrid Reasoning Engine - non-LLM formal reasoning operators + decision engine.

See README.md. Version is the single source for packaging metadata display;
the engine itself has no third-party dependencies.
"""
__version__ = "0.1.2"

from hre.sdk import HREClient, decide, list_families, plan_only, run_operator, verify_claims

__all__ = [
    "__version__",
    "HREClient",
    "decide",
    "list_families",
    "plan_only",
    "run_operator",
    "verify_claims",
]
