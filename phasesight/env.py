"""Shared runtime environment helpers for PhaseSight."""

from __future__ import annotations

import os


def is_hosted_environment() -> bool:
    """Return True when running inside a hosted/demo deployment (Render or explicit env flags)."""
    for var in (
        "RENDER",
        "PHASESIGHT_HOSTED_MODE",
        "PHASESIGHT_HOSTED_DEMO",
        "PHASESIGHT_DEMO_MODE",
    ):
        if os.environ.get(var, "").strip().lower() in ("1", "true", "yes"):
            return True
    return False
