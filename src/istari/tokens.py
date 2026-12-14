"""Token estimates without a tokenizer.

One ratio, used wherever a token count has to be made without the model's own
tokenizer: the scheduler's admission check, and the cap on what one tool result
may put into a slot. 3.5 characters per token is conservative for English and
code, so an estimate errs towards refusing work that would have fitted and
towards capping a result that would have been fine. Both are the cheap direction
to be wrong in: the expensive one is a slot that overflows halfway through a run.
"""

from __future__ import annotations

import math
from typing import Final

CHARS_PER_TOKEN: Final[float] = 3.5

DEFAULT_MAX_TOKENS: Final[int] = 1024
"""What one model call may produce.

The report, a tool call and a small edit fit in it; a file written whole does
not. It is a default rather than a measurement, and every front end can raise
it, because the cap that binds a builder is this one and not the slot.
"""


def estimate_tokens(text: str) -> int:
    """Tokens for text, without a tokenizer."""
    return math.ceil(len(text) / CHARS_PER_TOKEN)
