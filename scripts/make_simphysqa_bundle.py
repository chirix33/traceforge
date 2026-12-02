"""Assemble SimPhysQA source records into a TraceForge upload bundle.

Accepts single records, lists of records, or keyed bundles
({"schema_version", "samples": {key: record}}), and writes
``bundles/<name>/records.jsonl`` plus a manifest. With no arguments it uses the
two real simulator records shipped as review examples in the SimPhysQA repo.

With ``--release-partition`` it instead copies one partition of the four-domain
release (its inputs / references / evaluator files) in the split layout.

    python scripts/make_simphysqa_bundle.py [--name NAME] [record.json ...]
    python scripts/make_simphysqa_bundle.py --release-partition RELEASE_ROOT/driving/test_id
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent / "simphysqa"
DEFAULT_INPUTS = [
    REPO / "docs/reviews/artifacts/PDS/driving-example.json",
    REPO / "docs/reviews/artifacts/PDS/quadruped-quarantined-example.json",
]


def records_from(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data
    if isinstance(data.get("samples"), dict):
        return list(data["samples"].values())
    return [data]


SPLIT_TABLES = ("inputs", "references", "evaluator")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name")
    parser.add_argument("--release-partition", type=Path)
    parser.add_argument("inputs", nargs="*", type=Path)
    args = parser.parse_args()

    if args.release_partition:
        part = args.release_partition
        name = args.name or f"simphysqa-{part.parent.name}-{part.name}"
    else:
        name = args.name or "simphysqa-examples"
    out = HERE.parent / "bundles" / name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    if args.release_partition:
        for table in SPLIT_TABLES:
            shutil.copy2(part / f"{table}.jsonl", out / f"{table}.jsonl")
        tables = [{"id": t, "path": f"{t}.jsonl"} for t in SPLIT_TABLES]
        license_ = "CC-BY-4.0 (rights-holder Kaushik Roy; see the release's LICENSE.md)"
        summary = f"partition {part.parent.name}/{part.name}"
    else:
        records = [r for p in (args.inputs or DEFAULT_INPUTS) for r in records_from(p)]
        with (out / "records.jsonl").open("w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, separators=(",", ":")) + "\n")
        tables = [{"id": "records", "path": "records.jsonl"}]
        license_ = "see licenses/ in the SimPhysQA repository"
        summary = f"{len(records)} records"

    manifest = {
        "manifest_version": "1",
        "dataset_id": name,
        "domain": "physics_simulation",
        "adapter": "simphysqa",
        "description": "SimPhysQA simulator source records (schema 1.0.0)",
        "license": license_,
        "source_url": "https://github.com/chirix33/simphysqa",
        "tables": tables,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} ({summary})")


if __name__ == "__main__":
    main()
