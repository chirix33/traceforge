"""Settings from the environment, optionally seeded from a ``.env`` file.

Credentials are read only from the environment: ``ANTHROPIC_API_KEY`` (or an
``ant auth login`` profile) for Claude, ``OPENAI_API_KEY`` for OpenAI. A
``.env`` file may supply them; values already set in the environment win.
Values are never printed or logged, only the names of what was loaded.
"""

from __future__ import annotations

import os
from pathlib import Path


def load_env(path: str | Path = ".env") -> list[str]:
    """Load KEY=VALUE lines into os.environ (without overriding). Returns the names loaded."""
    path = Path(path)
    if not path.is_file():
        return []
    loaded = []
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        name, _, value = line.partition("=")
        name, value = name.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if name and name.replace("_", "").isalnum() and name not in os.environ:
            os.environ[name] = value
            loaded.append(name)
    return loaded
