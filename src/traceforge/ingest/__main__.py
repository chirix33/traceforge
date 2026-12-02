"""Summarise an ingest run:
``python -m traceforge.ingest <bundle> [--edits edits.json] [--json out.json]``."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from traceforge.ingest import MappingEdits, ingest


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m traceforge.ingest")
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--json", type=Path, help="write the TraceDataset as JSON")
    parser.add_argument("--all", action="store_true", help="list every finding, not only a summary")
    parser.add_argument("--edits", type=Path, help="Gate 1 mapping edits (JSON) to preview")
    args = parser.parse_args()

    edits = MappingEdits.model_validate_json(args.edits.read_text(encoding="utf-8")) if args.edits else None
    result = ingest(args.bundle, edits)
    ds = result.dataset
    print(f"dataset {ds.dataset_id}  domain={ds.domain}  adapter={ds.adapter}  schema={ds.schema_version}")
    print(f"episodes: {len(ds.episodes)}  splits: {dict(Counter(e.split for e in ds.episodes))}")
    print(f"time models: {dict(Counter(e.time_model.value for e in ds.episodes))}")
    print(
        "events: {}  relations: {}  observations: {}".format(
            sum(len(e.events) for e in ds.episodes),
            sum(len(e.relations) for e in ds.episodes),
            sum(len(e.observations) for e in ds.episodes),
        )
    )
    rel = Counter(r.relation.value for e in ds.episodes for r in e.relations)
    print(f"relation types: {dict(rel)}")
    print(f"vocabulary terms: {len(ds.vocabulary)}")

    print(f"\nfindings ({'OK for Gate 1' if result.ok else 'BLOCKED: errors present'}):")
    by_code = Counter((f.severity.value, f.code) for f in result.findings)
    for (sev, code), n in sorted(by_code.items()):
        example = next(f for f in result.findings if f.code == code)
        where = f" [{example.episode_id}]" if example.episode_id else ""
        print(f"  {sev:7} {code:22} x{n:<4} e.g.{where} {example.message}")
    if args.all:
        for f in result.findings:
            print(f"  - {f.severity.value} {f.code} {f.episode_id or ''}: {f.message}")

    if args.json:
        args.json.write_text(ds.model_dump_json(indent=1), encoding="utf-8")
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
