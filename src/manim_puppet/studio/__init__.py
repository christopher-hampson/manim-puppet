"""Live recording studio: a browser UI with a live puppet preview.

Run ``manim-puppet studio my.puppet.toml`` (needs the ``studio`` extra).
"""

from .engine import DEFAULT_SETTINGS, Studio
from .server import serve, start_background

__all__ = ["Studio", "serve", "start_background", "DEFAULT_SETTINGS"]
