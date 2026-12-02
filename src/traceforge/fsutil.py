"""File-system help shared by the run store and the package writer."""

from __future__ import annotations

import time


def retry_while_busy(operation, attempts: int = 50, pause_s: float = 0.02):
    """On Windows another process (a virus scanner, the search indexer) may hold a
    just-written file open for a moment; replace/unlink then fail with
    PermissionError. Retry briefly instead of failing the commit."""
    for attempt in range(attempts):
        try:
            return operation()
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(pause_s)
