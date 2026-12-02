"""Copies the demo's datasets and recorded 1.0.0 reading receipts into webapp/samples. Reads only."""
import json, shutil
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent
OUT = HERE / "samples"
EVAL = ROOT / "runs/stage1-eval-v1/blind"
PICK = {"simphysqa-spq02-pairs": 1, "chronocti-eval": 1, "h2-sim-events": 3, "simglucose-t1d": 1}
# h2-sim-events: run 3, not 2 (2026-11-30). Both were right in the evaluation, but run 2 left the pushes unscheduled
# (9 of the 12 GPT readings mark them scheduled), so its build could make no counterfactual or explanation questions.
PATIENTS = 6  # simglucose: the full set takes minutes per stage

for name, n in PICK.items():
    src, dst = ROOT / "bundles" / name, OUT / name
    shutil.rmtree(dst, ignore_errors=True)
    (dst / "bundle").mkdir(parents=True)
    m = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    for t in m["tables"]:
        shutil.copy(src / t["path"], dst / "bundle" / t["path"])
    for d in m.get("documents", []):
        shutil.copytree(src / d["path"], dst / "bundle" / d["path"])
    shutil.copy(src / "manifest.json", dst / "bundle/manifest.json")
    if name == "simglucose-t1d":
        read = lambda f: [json.loads(x) for x in (src / f).read_text(encoding="utf-8").splitlines() if x.strip()]
        write = lambda f, rows: (dst / "bundle" / f).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")
        patients = read("patients.jsonl")[:PATIENTS]
        keep = {p["patient_id"] for p in patients}
        runs = [r for r in read("runs.jsonl") if r["patient_id"] in keep]
        ids = {v for r in runs for v in r.values() if isinstance(v, str)}
        variants = [v for v in read("variants.jsonl") if all(x in ids for k, x in v.items() if k.endswith("run_id"))]
        write("patients.jsonl", patients); write("runs.jsonl", runs); write("variants.jsonl", variants)
        print(name, len(patients), len(runs), len(variants), list(variants[0]) if variants else read("variants.jsonl")[0])
    base = EVAL / name / f"openai-shapes-original-r{n}"
    shutil.copy(f"{base}.json", dst / "proposal.json")
    if Path(f"{base}.repaired.json").exists():
        shutil.copy(f"{base}.repaired.json", dst / "correction.json")
    print(name, sorted(p.name for p in dst.iterdir()))
