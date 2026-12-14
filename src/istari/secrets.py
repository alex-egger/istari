"""Which paths name a file whose contents must not be shown, archived or searched.

The rule is a name rule, not a content rule: it is cheap, it is explainable, and
it gives the same answer for the same path on every run. The dotenv rule exempts
templates - .env.example is meant to be read - and catches the variants that are
not: .env.toml, .env.local, .env.production.

It lives here, and not beside the trajectory writer that used to own it, because
the tools need it too: a file whose content must not be archived must not be
handed to the model in the first place. Nothing here imports the agent, so the
tools can depend on it without a cycle.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Final

SECRET_NAMES: Final[frozenset[str]] = frozenset({
    ".env", ".envrc", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519",
})
SECRET_SUFFIXES: Final[tuple[str, ...]] = (".pem", ".key", ".p12", ".pfx")
SAFE_DOTENV_SUFFIXES: Final[tuple[str, ...]] = (".example", ".sample", ".template", ".dist")


def is_secret_path(path: str | Path) -> bool:
    """Whether a path names a file whose contents must not be archived."""
    name = PurePosixPath(str(path).replace("\\", "/")).name.lower()
    if name in SECRET_NAMES or name.endswith(SECRET_SUFFIXES):
        return True
    return name.startswith(".env.") and not name.endswith(SAFE_DOTENV_SUFFIXES)
