"""Bundle SimPhysQA's SPQ02 matched-omission pairs for TraceForge.

For each pair in the SPQ02 selection manifest this collects the parent's whole
trajectory group from the four-domain release (both questions), the matched
alternative record, and a ``pairs`` table row naming the omitted intervention.
Only pairs whose SPQ02 receipt is completed and qualified are included.

    python scripts/make_spq02_pairs_bundle.py RELEASE_ROOT SPQ02_DIR [--name NAME]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPLIT = (("inputs", None), ("references", "reference"), ("evaluator", "metadata"))


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def group_records(partition: Path, group_id: str) -> list[dict]:
    """Full records of one trajectory group, joined from the split release files."""
    ids = [r["sample_id"] for r in read_jsonl(partition / "evaluator.jsonl") if r["metadata"]["base_scenario_id"] == group_id]
    records = {sid: {} for sid in ids}
    for table, key in SPLIT:
        for row in read_jsonl(partition / f"{table}.jsonl"):
            if row["sample_id"] in records:
                records[row["sample_id"]].update(row if key is None else {key: row[key]})
    return list(records.values())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("release_root", type=Path)
    parser.add_argument("spq02_dir", type=Path)
    parser.add_argument("--name", default="simphysqa-spq02-pairs")
    args = parser.parse_args()

    selection = json.loads((args.spq02_dir / "selection-manifest.json").read_text(encoding="utf-8"))["selected"]
    records, pairs, skipped = [], [], []
    for sel in selection:
        pair_id = sel["pair_id"]
        receipt = json.loads((args.spq02_dir / "runs" / "pairs" / f"{pair_id}.json").read_text(encoding="utf-8"))
        if receipt.get("status") != "completed" or not receipt.get("qualified"):
            skipped.append(pair_id)
            continue
        alternative = json.loads(
            (args.spq02_dir / "runs" / "alternative-records" / f"{pair_id}.json").read_text(encoding="utf-8")
        )
        group = group_records(args.release_root / sel["domain"] / sel["split"], sel["group_id"])
        if sel["parent_sample_id"] not in {r["sample_id"] for r in group}:
            raise SystemExit(f"{pair_id}: parent {sel['parent_sample_id']} not in release group {sel['group_id']}")
        records += group + [alternative]
        pairs.append(
            {
                "alternative_sample_id": alternative["sample_id"],
                "parent_sample_id": sel["parent_sample_id"],
                "omitted_event_id": sel["scheduled_event_id"],
                "pair_id": pair_id,
            }
        )

    out = HERE.parent / "bundles" / args.name
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    with (out / "records.jsonl").open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    (out / "pairs.json").write_text(json.dumps(pairs, indent=2) + "\n", encoding="utf-8")
    manifest = {
        "manifest_version": "1",
        "dataset_id": args.name,
        "domain": "physics_simulation",
        "adapter": "simphysqa",
        "description": "SimPhysQA SPQ02 matched-omission pairs with their parent trajectory groups",
        "license": "CC-BY-4.0 (rights-holder Kaushik Roy; see the release's LICENSE.md)",
        "source_url": "https://github.com/chirix33/simphysqa",
        "tables": [{"id": "records", "path": "records.jsonl"}, {"id": "pairs", "path": "pairs.json"}],
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(records)} records, {len(pairs)} pairs, skipped {skipped or 'none'})")


if __name__ == "__main__":
    main()
