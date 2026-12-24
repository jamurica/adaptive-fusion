"""Smoke test: the package is installed and reports a consistent version."""

from importlib.metadata import version

import adaptive_fusion


def test_version_matches_installed_package():
    assert adaptive_fusion.__version__ == "0.1.0"
    assert version("adaptive-fusion") == adaptive_fusion.__version__
