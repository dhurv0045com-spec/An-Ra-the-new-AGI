"""Gauntlet test registry public exports."""

from __future__ import annotations

from .bootstrap import build_default_registry
from .catalog import TestRegistry

__all__ = ["TestRegistry", "build_default_registry"]
