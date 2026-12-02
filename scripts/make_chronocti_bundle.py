"""Assemble the ChronoCTI evaluation set into a TraceForge upload bundle.

Copies the gold temporal-relation spreadsheet and the 94 evaluation reports
into ``bundles/chronocti-eval/`` with a manifest, i.e. exactly what a user
would zip and upload.

    python scripts/make_chronocti_bundle.py [path/to/ChronoCTI-main]
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_REPO = HERE.parent.parent / "ChronoCTI-main" / "ChronoCTI-main"
OUT = HERE.parent / "bundles" / "chronocti-eval"


def main(repo: Path) -> None:
    data = repo / "Datasets" / "Dataset"
    reports = data / "CTI Reports" / "curated CTI report sets for evaluation"
    if not reports.is_dir():
        sys.exit(f"ChronoCTI evaluation reports not found under {repo}")

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "reports").mkdir(parents=True)
    shutil.copy2(data / "temporal_relation_dataset.xlsx", OUT / "temporal_relation_dataset.xlsx")
    for md in sorted(reports.glob("*.md")):
        shutil.copy2(md, OUT / "reports" / md.name)

    manifest = {
        "manifest_version": "1",
        "dataset_id": "chronocti-eval",
        "domain": "cti",
        "adapter": "chronocti",
        "description": "ChronoCTI curated CTI report set for evaluation with gold temporal relations",
        "license": "Apache-2.0 (ChronoCTI repository); report texts are third-party web articles",
        "source_url": "https://arxiv.org/abs/2401.01883",
        "tables": [{"id": "relations", "path": "temporal_relation_dataset.xlsx", "sheet": "Sheet1"}],
        "documents": [{"path": "reports", "pattern": "*.md"}],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(list((OUT / 'reports').iterdir()))} reports)")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_REPO)
