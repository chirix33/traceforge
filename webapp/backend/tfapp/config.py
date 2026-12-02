"""Settings. Secrets come only from the environment or a .env file, and are never sent to the browser."""

from __future__ import annotations

import os
from pathlib import Path

import traceforge
from traceforge.config import load_env

WEBAPP = Path(__file__).resolve().parents[2]
for _env in (WEBAPP / ".env", WEBAPP.parent / ".env"):
    load_env(_env)

EXPECTED_STAMP = "1.0.0+fd018a01e36c"
DATA = Path(os.environ.get("TF_DATA", WEBAPP / "data")).resolve()
SAMPLES = WEBAPP / "samples"
DIST = WEBAPP / "frontend" / "dist"


def _int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


MB = 1024 * 1024
MAX_UPLOAD = _int("TF_MAX_UPLOAD_MB", 10) * MB
MAX_UNPACKED = _int("TF_MAX_UNPACKED_MB", 60) * MB
MAX_FILES = _int("TF_MAX_FILES", 300)
MAX_PROJECTS = _int("TF_MAX_PROJECTS", 5)
LIVE_EPISODES = _int("TF_LIVE_EPISODES", 20)
RUNS_PER_DAY = {"openai": _int("TF_OPENAI_RUNS", 3), "ollama": _int("TF_GEMMA_RUNS", 6)}  # per visitor
DAILY_USD = float(os.environ.get("TF_DAILY_USD", "10"))
RUN_CAP_USD = float(os.environ.get("TF_RUN_CAP_USD", "3"))
DAILY_OLLAMA = _int("TF_DAILY_GEMMA_RUNS", 60)  # everyone together
# admin (the host's own recording, behind the admin password): no episode limit or per-visitor run counts,
# but its own ceilings, apart from the public's
ADMIN_HOURS = _int("TF_ADMIN_HOURS", 12)
ADMIN_RUN_CAP_USD = float(os.environ.get("TF_ADMIN_RUN_CAP_USD", "15"))
ADMIN_DAILY_USD = float(os.environ.get("TF_ADMIN_DAILY_USD", "25"))
ADMIN_DAILY_GEMMA = _int("TF_ADMIN_DAILY_GEMMA_RUNS", 60)
KEEP_HOURS = _int("TF_KEEP_HOURS", 24)
REVIEW_DAYS = 14
WORKERS = _int("TF_WORKERS", 4)
TRUST_PROXY = os.environ.get("TF_TRUST_PROXY") == "1"
SECURE_COOKIE = os.environ.get("TF_SECURE_COOKIE") == "1"
PUBLIC_URL = os.environ.get("TF_PUBLIC_URL", "").rstrip("/")
HOST_CODE = os.environ.get("TF_HOST_CODE", "")
SMTP = {k: os.environ.get(f"SMTP_{k}", "") for k in ("HOST", "PORT", "USER", "PASSWORD", "FROM")}
LOCAL_URL, LOCAL_MODEL = os.environ.get("TF_LOCAL_URL", ""), os.environ.get("TF_LOCAL_MODEL", "")

PROVIDERS = {
    "ollama": {"label": "Gemma 4 31B", "host": "Ollama Cloud", "model": os.environ.get("TF_GEMMA_MODEL", "gemma4:31b-cloud"), "effort": None, "thinking": True},
    "openai": {"label": "GPT-5.6 Sol", "host": "OpenAI", "model": os.environ.get("TF_OPENAI_MODEL", "gpt-5.6-sol"), "effort": "low", "thinking": None},
}
if LOCAL_URL and LOCAL_MODEL:
    PROVIDERS["local"] = {"label": LOCAL_MODEL, "host": "your local server", "model": LOCAL_MODEL, "effort": None, "thinking": False}


def available(provider: str) -> bool:
    return {"openai": bool(os.environ.get("OPENAI_API_KEY")), "ollama": bool(os.environ.get("OLLAMA_API_KEY")), "local": True}.get(provider, False)


def email_ready() -> bool:
    return not email_missing()


def email_missing() -> list[str]:
    """The names (never the values) of the settings email still needs."""
    needed = {"SMTP_HOST": SMTP["HOST"], "SMTP_PASSWORD": SMTP["PASSWORD"], "SMTP_FROM": SMTP["FROM"], "TF_HOST_CODE": HOST_CODE, "TF_PUBLIC_URL": PUBLIC_URL}
    return [k for k, v in needed.items() if not v]


def check_core() -> str:
    stamp = traceforge.code_stamp()
    if stamp != EXPECTED_STAMP and os.environ.get("TF_ALLOW_OTHER_CORE") != "1":
        raise RuntimeError(f"this app expects TraceForge {EXPECTED_STAMP}, but {stamp} is installed")
    return stamp
