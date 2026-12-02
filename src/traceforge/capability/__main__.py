"""Print the Capability Report for a bundle:
``python -m traceforge.capability <bundle> [--json out.json] [--spec]``.

This is a read-only preview; decisions go through ``python -m traceforge.run``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from traceforge.capability import build_report, contract_spec
from traceforge.capability.render import render_text
from traceforge.ingest import ingest


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m traceforge.capability")
    parser.add_argument("bundle", type=Path, nargs="?")
    parser.add_argument("--json", type=Path, help="write the report as JSON")
    parser.add_argument("--spec", action="store_true", help="print the family contracts and exit")
    args = parser.parse_args()

    if args.spec:
        print(json.dumps(contract_spec(), indent=2))
        return
    if args.bundle is None:
        parser.error("bundle is required unless --spec is given")

    result = ingest(args.bundle)
    if not result.ok:
        print("Gate 1 is blocked; fix these first:")
        for f in result.findings:
            if f.severity == "error":
                print(f"  {f.code} {f.episode_id or ''}: {f.message}")
        sys.exit(1)

    report = build_report(result.dataset)
    print(render_text(report))
    if args.json:
        args.json.write_text(report.model_dump_json(indent=2), encoding="utf-8")
        print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
