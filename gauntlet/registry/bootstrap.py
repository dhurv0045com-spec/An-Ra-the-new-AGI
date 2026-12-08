"""Default registry construction registering all 61 Gauntlet testers."""

from __future__ import annotations

from gauntlet.algorithm import build_algorithm_contracts
from gauntlet.architecture import build_architecture_contracts
from gauntlet.cognition import build_cognition_contracts
from gauntlet.data import build_data_contracts
from gauntlet.efficiency import build_efficiency_contracts
from gauntlet.integrity import build_integrity_contracts
from gauntlet.integration import build_integration_contracts

from .catalog import TestRegistry


def build_default_registry() -> TestRegistry:
    """Create and populate the canonical Gauntlet v2.0 registry (61 versioned testers)."""
    reg = TestRegistry()
    reg.register_many(build_integrity_contracts())
    reg.register_many(build_data_contracts())
    reg.register_many(build_architecture_contracts())
    reg.register_many(build_algorithm_contracts())
    reg.register_many(build_cognition_contracts())
    reg.register_many(build_integration_contracts())
    reg.register_many(build_efficiency_contracts())
    return reg
