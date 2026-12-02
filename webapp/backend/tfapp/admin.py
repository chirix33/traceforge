"""Admin: the host's own recording, unlocked by the admin password for a few hours.

The password is the server setting TF_HOST_CODE (the page calls it the admin password). A correct
password marks this visitor as admin on the server, keyed by the visitor (a hash of the session
cookie) and kept on disk with an expiry; the browser never says whether it is admin. Wrong tries
are limited per address. Admin lifts the episode limit and the per-visitor run counts, and spends
from its own daily ceilings (see ``budget``); everyone else is unaffected.
"""

from __future__ import annotations

import hmac
import json
import threading
import time
from collections import defaultdict, deque

from . import config
from .jobs import UserFacing

WRONG_TRIES = 5  # per address, per hour
_lock = threading.Lock()
_wrong: dict[str, deque[float]] = defaultdict(deque)


def _path():
    return config.DATA / "admin.json"


def _load() -> dict[str, float]:
    try:
        return {k: float(v) for k, v in json.loads(_path().read_text()).items()}
    except (OSError, ValueError, AttributeError):
        return {}


def _save(d: dict[str, float]) -> None:
    config.DATA.mkdir(parents=True, exist_ok=True)
    tmp = _path().with_suffix(".tmp")
    tmp.write_text(json.dumps(d))
    tmp.replace(_path())


def until(visitor: str) -> float | None:
    """When this visitor's admin ends, or None if it is not admin now."""
    with _lock:
        t = _load().get(visitor)
    return t if t is not None and t > time.time() else None


def password_ok(address: str, given: str) -> bool:
    """Check the admin password. Refuses outright after too many wrong tries from one address."""
    if not config.HOST_CODE:
        raise UserFacing("This server has no admin password.")
    now = time.time()
    with _lock:
        q = _wrong[address]
        while q and now - q[0] > 3600:
            q.popleft()
        if len(q) >= WRONG_TRIES:
            raise UserFacing("Too many wrong tries. Please wait an hour and try again.")
        ok = hmac.compare_digest(given.encode(), config.HOST_CODE.encode())
        if not ok:
            q.append(now)
    return ok


def grant(visitor: str, address: str, given: str) -> float:
    if not password_ok(address, given):
        raise UserFacing("That admin password is not right.")
    with _lock:
        d = {k: v for k, v in _load().items() if v > time.time()}  # drop the expired ones
        d[visitor] = time.time() + config.ADMIN_HOURS * 3600
        _save(d)
        return d[visitor]


def revoke(visitor: str) -> None:
    with _lock:
        d = _load()
        if d.pop(visitor, None) is not None:
            _save(d)
