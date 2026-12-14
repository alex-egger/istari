"""What the tests share, and none of it a test.

The fakes stand in for a model, a server or git; the fixtures are responses
recorded from a real endpoint. Each module is imported as
tests.support.<name>.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

FIXTURES: Final[Path] = Path(__file__).resolve().parent / "fixtures"
"""The recorded hosted responses the fake replays and the tests check for shape."""
