"""TraceForge core package."""

from __future__ import annotations

import hashlib
from pathlib import Path

# 1.0.0: the version frozen for the NAACL 2027 demo paper's evaluation (2026-11-23 freeze candidate)
__version__ = "1.0.0"


def _fingerprint() -> str:
    root = Path(__file__).parent
    h = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        h.update(path.relative_to(root).as_posix().encode() + b"\0")
        h.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()


# taken when TraceForge is imported, so a receipt names the code that was loaded, even if the files
# change while a long run is under way
_CODE_SHA256 = _fingerprint()


def code_sha256() -> str:
    """A fingerprint of the code itself: the sha256 of every ``.py`` file of the package (path and
    content, line endings normalised), taken at import, so two receipts can show they were made by
    identical code even if nobody bumped a version number in between."""
    return _CODE_SHA256


def code_stamp() -> str:
    """The version and code fingerprint, as one short string for receipts: ``1.0.0+<12 hex>``."""
    return f"{__version__}+{code_sha256()[:12]}"
