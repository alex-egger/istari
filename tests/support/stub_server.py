"""A llama-server on PATH that is a few lines of Python.

The real binary needs weights and minutes to load them. What the lifecycle code
has to get right - spawn, wait for health, stop, clean up after a failure -
needs neither, only a process that answers /health and exits on SIGTERM. These
are the three behaviours the tests need: a healthy server, one that never
answers, and one that exits at once.
"""

from __future__ import annotations

import sys
from pathlib import Path

HEALTHY = '''"""A stand-in for llama-server: /health, /props, and an exit on SIGTERM."""
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            body = b'{"status": "ok"}'
        elif self.path == "/props":
            body = json.dumps({"default_generation_settings": {"n_ctx": 4096}}).encode()
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


print(" ".join(sys.argv[1:]), flush=True)
port = int(sys.argv[sys.argv.index("--port") + 1])
HTTPServer(("127.0.0.1", port), Handler).serve_forever()
'''

NEVER_HEALTHY = '''"""A server that comes up and never answers."""
import sys
import time

print(" ".join(sys.argv[1:]), flush=True)
time.sleep(600)
'''

EXITS = '''"""A server that cannot start."""
import sys

print("cannot load the model", flush=True)
sys.exit(3)
'''


def install(directory: Path, body: str) -> Path:
    """Write body as the llama-server in directory, and return the directory."""
    directory.mkdir(parents=True, exist_ok=True)
    script = directory / "stub.py"
    script.write_text(body, encoding="utf-8")
    launcher = directory / "llama-server"
    launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n', encoding="utf-8")
    launcher.chmod(0o755)
    return directory
