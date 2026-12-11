"""An optional .env.toml: credentials in a file, mapped onto istari's variables.

istari reads its configuration from the environment, and this is the one place
that fills the environment from a file. The file is TOML rather than a shell
snippet, so nothing in it is ever executed; it is gitignored, so a key in it
cannot be committed; and the mapping is explicit, so a key named for some other
tool is never silently adopted by this one.

A variable already set in the environment always wins: the file is a default,
not an override.
"""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Final

from istari.bench.models import REPO_ROOT

ENV_FILE_VAR: Final[str] = "ISTARI_ENV_FILE"
DEFAULT_NAME: Final[str] = ".env.toml"

MAPPING: Final[dict[str, str]] = {
    # An OpenAI-compatible base URL, and the key that goes with it.
    "or_url": "OPENAI_BASE_URL",
    "personal": "OPENAI_API_KEY",
}


def env_file_path() -> Path | None:
    """Where the env file is, or None when loading is switched off.

    $ISTARI_ENV_FILE names another file; setting it to an empty string disables
    loading, which is what the test suite does so a developer's real credentials
    never reach a test process.
    """
    override = os.environ.get(ENV_FILE_VAR)
    if override is not None:
        return Path(override).expanduser() if override else None
    return REPO_ROOT / DEFAULT_NAME


def load(path: Path | None = None) -> dict[str, str]:
    """Apply the env file to os.environ and return what it set.

    The result maps each variable onto the key it came from - names only, never
    values - so a caller can log it without leaking a credential. A missing file
    is not an error; a malformed one is.
    """
    target = path if path is not None else env_file_path()
    if target is None or not target.is_file():
        return {}
    try:
        data = tomllib.loads(target.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise SystemExit(f"{target} is not valid TOML: {exc}") from exc

    applied: dict[str, str] = {}
    for key, variable in MAPPING.items():
        value = data.get(key)
        if not isinstance(value, str) or not value:
            continue
        if os.environ.get(variable):
            continue  # the environment wins
        os.environ[variable] = value
        applied[variable] = key
    return applied
