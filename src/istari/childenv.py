"""What a child process is allowed to see of istari's environment.

istari runs with credentials in its environment: envfile.py puts the gateway
keys there, and the operator's shell may hold more. A child inherits all of it,
and the builder's test command runs the target repository's own code - code
nobody has read - while git is a program that will stop to ask for a credential
on a terminal. So a child gets a fixed list: what a command needs to find its
tools, its caches and its locale, and nothing that names a credential.

An allowlist, not a blocklist of names that look secret. A key in a variable
called OR_TOKEN, or a password in DB_PASS, would be the blocklist's first miss,
and the miss is silent. A command that needs more than this says so in its
output, and the operator can hand it over in the command itself
(env NAME=value ...), where it is visible in the run's own record.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Final

INHERITED: Final[frozenset[str]] = frozenset({
    # Where the command and its tools are found.
    "PATH", "VIRTUAL_ENV", "PYTHONPATH",
    # Where a tool keeps its caches, its configuration and its scratch files.
    "HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "TMPDIR",
    # How text is encoded, and how time and colour are shown.
    "LANG", "LC_ALL", "LC_CTYPE", "TZ", "TERM",
    # Which certificate authorities a tool that reaches the network trusts.
    "SSL_CERT_FILE", "SSL_CERT_DIR",
})
"""The variables a child inherits, when this process has them."""


def child_env(*, extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment for a child process: the inherited list, plus extra."""
    env = {name: os.environ[name] for name in INHERITED if name in os.environ}
    if extra:
        env.update(extra)
    return env
