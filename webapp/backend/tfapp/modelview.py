"""What the reading model would see of a bundle, at each consent level, without any model.

It calls the frozen core's own reading tools (BundleTools) the way the reading agent does, on a fresh
instance that is thrown away afterwards: nothing is sent anywhere and nothing is counted as sent.
Each answer is cut exactly as the agent's tool calls are cut.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from traceforge.ingest import load_bundle
from traceforge.ingest.agent_tools import CAPS, OUT_CHARS, BundleTools, cut
from traceforge.ingest.manifest import Manifest
from traceforge.ingest.profile import profile_bundle

from . import preview as PV

TIERS = ("shapes", "samples")
TABLES = 20      # tables shown
START = 5000     # the agent's opening profile cuts each part at this length (traceforge.ingest.agent.task_text)


def _call(tools: BundleTools, name: str, arg: str | None) -> str:
    """One tool call, as the agent's wrapper makes it (errors reported in the answer, then cut)."""
    try:
        out = getattr(tools, name)(arg)
    except (KeyError, ValueError, IndexError) as exc:
        out = f"{name} could not run with argument {arg!r}: {str(exc).strip(chr(39))}"
    return cut(out, CAPS.get(name, OUT_CHARS))


def _start(text: str) -> str:
    return text if len(text) <= START else text[:START] + " ...(cut; call the tool for the rest)"


def _build(root: Path) -> dict[str, Any]:
    root = root.resolve()
    manifest = Manifest.model_validate_json((root / "manifest.json").read_text(encoding="utf-8"))
    PV._files(root, manifest)  # every file inside the bundle, before anything is read
    bundle = load_bundle(root)
    profile = profile_bundle(bundle)  # the same for both levels; computed once
    seen: dict[str, BundleTools] = {t: BundleTools(bundle, t, profile=profile) for t in TIERS}
    both = lambda name, arg=None: {t: _call(seen[t], name, arg) for t in TIERS}  # noqa: E731
    first_doc = next(iter(bundle.documents), None)
    out = {
        "start": {t: _start(seen[t].overview(None)) + "\n\n" + _start(seen[t].structure(None)) for t in TIERS},
        "tables": [{"id": spec.id, "file": spec.path, "fields": both("fields", spec.id), "sample": both("sample", spec.id)}
                   for spec in manifest.tables[:TABLES]],
        "document": {"id": first_doc, **both("document", first_doc)} if first_doc else None,
        "has_description": bool(manifest.description),
    }
    seen.clear()  # the instances and their call logs go; nothing here was sent
    return out


def model_view(root: Path) -> dict[str, Any]:
    return PV.cached(root, "model", _build)
