"""EPO: edge-based pose and depth refinement of 3D foundation model output.

``from epo import EPO, EPOLM``. Both classes are imported on first use, so
``import epo`` and ``epo.wrapper.deps`` stay light.
"""

import os

# The checkout. third_party/, pyproject.toml and scripts/ sit beside src/, so
# the package is installed in place (``pip install -e .``).
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def __getattr__(name):
    """Import ``EPO`` / ``EPOLM`` on first access (PEP 562)."""
    if name == "EPO":
        from epo.epo import EPO

        return EPO
    if name == "EPOLM":
        from epo.epolm import EPOLM

        return EPOLM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
