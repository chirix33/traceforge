"""Daily spending and per-visitor limits for live model runs, kept on disk so a restart does not reset them."""

from __future__ import annotations

import json
import threading
import time
from collections import defaultdict, deque
from datetime import UTC, datetime

from traceforge.describe.cost import PRICES, usd

from . import config
from .jobs import UserFacing

_lock = threading.Lock()
_reserved: dict[str, float] = {}
_admin: set[str] = set()  # keys of runs started as admin: they spend from the admin ceilings
_hits: dict[str, deque[float]] = defaultdict(deque)


def _path():
    return config.DATA / "spend.json"


def _load() -> dict:
    today = f"{datetime.now(UTC):%Y-%m-%d}"
    try:
        d = json.loads(_path().read_text())
    except (OSError, ValueError):
        d = {}
    return d if d.get("day") == today else {"day": today, "usd": 0.0, "runs": {}, "ollama": 0}


def _save(d: dict) -> None:
    config.DATA.mkdir(parents=True, exist_ok=True)
    tmp = _path().with_suffix(".tmp")
    tmp.write_text(json.dumps(d))
    tmp.replace(_path())


def _held(admin: bool) -> float:
    return sum(v for k, v in _reserved.items() if (k in _admin) == admin)


def begin(provider: str, visitor: str, address: str, key: str, worst: float, admin: bool = False) -> None:
    """Refuse before anything is sent; otherwise count the run and hold its worst case.
    Counted per visitor and per address, so clearing cookies does not reset the limit.
    An admin run is not counted per visitor, and spends from the admin ceilings, not the public's."""
    if provider == "local":
        return
    with _lock:
        d = _load()
        if admin:
            if provider == "openai" and d.get("admin_usd", 0.0) + _held(True) + worst > config.ADMIN_DAILY_USD:
                raise UserFacing(f"Today's admin budget for this model (${config.ADMIN_DAILY_USD:.0f}) is used up.")
            if provider == "ollama" and d.get("admin_ollama", 0) >= config.ADMIN_DAILY_GEMMA:
                raise UserFacing("Today's admin Gemma runs are used up.")
            if provider == "ollama":
                d["admin_ollama"] = d.get("admin_ollama", 0) + 1
            else:
                _reserved[key] = worst
                _admin.add(key)
            _save(d)
            return
        limit = config.RUNS_PER_DAY[provider]
        mine, theirs = f"{provider}:{visitor}", f"{provider}@{address}"
        # a conference shares one address, so an address may hold several visitors
        if d["runs"].get(mine, 0) >= limit or d["runs"].get(theirs, 0) >= limit * 8:
            raise UserFacing("You have used today's live runs for this model. Replay a recorded run, or choose another model.")
        if provider == "openai" and d["usd"] + _held(False) + worst > config.DAILY_USD:
            raise UserFacing("Today's live budget for this model is used up. Replay a recorded run, or choose another model.")
        if provider == "ollama" and d["ollama"] >= config.DAILY_OLLAMA:
            raise UserFacing("Today's live Gemma runs are used up. Replay a recorded run instead.")
        for k in (mine, theirs):
            d["runs"][k] = d["runs"].get(k, 0) + 1
        if provider == "ollama":
            d["ollama"] += 1
        else:
            _reserved[key] = worst
        _save(d)


def spend(provider: str, model: str, key: str, response) -> None:
    cost = usd(response.usage, PRICES.get(model)) if provider == "openai" and response.usage else None
    if cost:
        with _lock:
            d = _load()
            field = "admin_usd" if key in _admin else "usd"
            d[field] = round(d.get(field, 0.0) + cost, 6)
            _save(d)
            if key in _reserved:
                _reserved[key] = max(0.0, _reserved[key] - cost)


def end(key: str) -> None:
    with _lock:
        _reserved.pop(key, None)
        _admin.discard(key)


def left(provider: str, visitor: str, admin: bool = False) -> int | None:
    if provider not in config.RUNS_PER_DAY or admin:
        return None
    with _lock:
        return max(0, config.RUNS_PER_DAY[provider] - _load()["runs"].get(f"{provider}:{visitor}", 0))


def throttle(name: str, who: str, limit: int, per_s: float) -> None:
    now = time.time()
    with _lock:
        if len(_hits) > 20000:
            for k in [k for k, v in _hits.items() if not v or now - v[-1] > 3600]:
                del _hits[k]
        q = _hits[f"{name}:{who}"]
        while q and now - q[0] > per_s:
            q.popleft()
        if len(q) >= limit:
            raise UserFacing("That was a lot of requests at once. Please wait a little and try again.")
        q.append(now)
