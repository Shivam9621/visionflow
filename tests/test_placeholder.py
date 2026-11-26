"""Placeholder test to verify test harness setup for Phase 0."""

import visionflow


def test_package_version() -> None:
    """Verify visionflow package imports and exports version."""
    assert visionflow.__version__ == "0.1.0"
