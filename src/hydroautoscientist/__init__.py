"""
HydroAutoScientist - AI Scientist system for automatic hydrological model architecture search.

A multi-agent collaboration system that automatically searches optimal architectures
in the hybrid space of mechanistic models and data-driven models for rainfall-runoff prediction.
"""

import asyncio
import sys

__version__ = "0.1.0"


def _configure_asyncio_policy() -> None:
    """Use a safer default event loop policy on Windows.

    The default Proactor policy can crash during interpreter shutdown when
    background transports are garbage-collected. Selector policy is more stable
    for this project's CLI/tests.
    """
    if sys.platform.startswith("win") and hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        try:
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        except Exception:
            pass


_configure_asyncio_policy()

from hydroautoscientist.cli import main

__all__ = ["main"]
