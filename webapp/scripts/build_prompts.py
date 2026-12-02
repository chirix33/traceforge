"""Write the prompts the /evaluation page shows, from the frozen TraceForge code itself.

    python webapp/scripts/build_prompts.py        (from the repository root, with TraceForge importable)

Nothing here is typed by hand: every prompt is produced by the same code that sent it. The script
refuses to write when a reading-agent prompt's fingerprint (``agent.prompt_sha256``, which every run
receipt records) differs from the four the evaluation used. It runs the same in the private and the
public repository: where the evaluation records exist (``runs/``), it also checks the run counts, the
accuracy shares and the dataset descriptions against them, and refreshes the description copies kept
beside this script; where they do not, it checks those copies against their recorded fingerprints.

Output: webapp/frontend/src/content/prompts.json (not under a "data" folder: webapp/.gitignore ignores those)
"""

from __future__ import annotations

import glob
import hashlib
import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

import traceforge  # noqa: E402
from traceforge.capability.contracts import Family  # noqa: E402
from traceforge.describe import DescribeOptions  # noqa: E402
from traceforge.describe import prompt as describe_prompt  # noqa: E402
from traceforge.ingest import agent as A  # noqa: E402
from traceforge.ingest import plan as plan_module  # noqa: E402
from traceforge.link import linker  # noqa: E402
from traceforge.review import example as judge  # noqa: E402
from traceforge.review import rubric  # noqa: E402

from scripts.stage1_prompt_variants import VARIANTS  # noqa: E402

STAMP = "1.0.0+fd018a01e36c"
OUT = ROOT / "webapp" / "frontend" / "src" / "content" / "prompts.json"
COPIES = Path(__file__).resolve().parent / "contexts"
REPO = "https://github.com/chirix33/traceforge/blob/main/"

# The four reading-agent prompts of the evaluation, checked against all 198 run receipts.
READING = [
    # (variant, label, fingerprint, runs)
    ("original", "Original", "b7533e413d34", 144),
    ("r1", "Rewording 1", "7b4a93d90e61", 18),
    ("r2", "Rewording 2", "96fac107e33e", 18),
    ("r3", "Rewording 3", "3eeb02d39d03", 18),
]
# Share of right verdicts per wording, structure-only access (the paper's wording table). Each is
# (right verdicts, verdicts); checked against runs/stage1-eval-v1/table.md where it exists.
ACCURACY = {
    "GPT-5.6 Sol": {"original": (88, 90), "r1": (28, 30), "r2": (28, 30), "r3": (30, 30)},
    "Gemma 4 31B": {"original": (68, 90), "r1": (25, 30), "r2": (20, 30), "r3": (25, 30)},
    "Qwen3.6 27B, reasoning off": {"original": (15, 30), "r1": (25, 30), "r2": (17, 30), "r3": (25, 30)},
}
TABLE_LLM = {"GPT-5.6 Sol": "openai", "Gemma 4 31B": "gemma", "Qwen3.6 27B, reasoning off": "qwen"}
# What each dataset's owner told the reading agent, by bundle. SimPhysQA's is that paper's abstract,
# under review elsewhere, so the page says only that the dataset's own summary was supplied.
CONTEXTS = {
    "chronocti-eval": "Threat reports (ChronoCTI)",
    "h2-sim-events": "Humanoid robot event log (Unitree H2)",
    "simglucose-t1d": "Glucose days (simglucose)",
}
WITHHELD = {"simphysqa-examples", "simphysqa-robotic_arm-test_id", "simphysqa-spq02-pairs"}
DESCRIBE_LIMITS = {"summary_limit": 250, "sentence_limit": 140}  # the end-to-end runs' receipts


def fail(message: str) -> None:
    sys.exit(f"build_prompts: {message}. Nothing was written.")


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def reading_system(instructions: str) -> str:
    """The system text the reading agent's loop sends, built as ``agent.prompt_sha256`` builds it."""
    tools = [A.Tool(name, description, lambda a: "") for name, description in A.TOOL_DESCRIPTIONS.items()]
    return A._system(instructions, tools, None, A.PLAN_ARGUMENT)


def reading_fingerprint(system: str) -> str:
    """``agent.prompt_sha256``'s blob, from the shown system text, so the shown text is the one hashed."""
    tools = [A.Tool(name, description, lambda a: "") for name, description in A.TOOL_DESCRIPTIONS.items()]
    blob = json.dumps({"system": system, "step": A.step_schema(tools, A.FINAL_SCHEMA, A.PLAN_ARGUMENT), "final": A.FINAL_SCHEMA,
                       "plan": A.PLAN_ARGUMENT.schema, "nudge": A.NUDGE}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def receipts() -> list[dict]:
    files = [f for f in glob.glob(str(ROOT / "runs" / "stage1-eval-v1" / "*" / "*" / "*.json"))
             if not f.endswith((".score.json", ".repaired.json", ".steps.json"))]
    return [json.loads(Path(f).read_text(encoding="utf-8")) | {"_file": f} for f in files]


def check_records(rows: list[dict]) -> None:
    """Run counts, accuracy shares and contexts against the evaluation records (private repository)."""
    if len(rows) != 198:
        fail(f"expected 198 reading receipts, found {len(rows)}")
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["prompt_sha256"][:12]] = counts.get(r["prompt_sha256"][:12], 0) + 1
    for _, label, fp, runs in READING:
        if counts.get(fp) != runs:
            fail(f"{label}: {counts.get(fp)} receipts carry {fp}, not {runs}")
    table = (ROOT / "runs" / "stage1-eval-v1" / "table.md").read_text(encoding="utf-8")
    for model, shares in ACCURACY.items():
        for variant, (right, of) in shares.items():
            pattern = rf"^\| {TABLE_LLM[model]} \| shapes \| blind \| {variant} \| \d+ \| [^|]+ \| {right}/{of} \|"
            if not re.search(pattern, table, re.M):
                fail(f"{model}, {variant}: {right}/{of} is not in runs/stage1-eval-v1/table.md")
    COPIES.mkdir(exist_ok=True)
    sums = {}
    for bundle in [*CONTEXTS, *WITHHELD]:
        sent = {(r["context"]["sha256"], r["context"]["text"], r["context"].get("dataset_name")) for r in rows
                if f"{Path('context') / bundle}" in r["_file"] and r.get("context")}
        if len(sent) != 1:
            fail(f"{bundle}: the receipts hold {len(sent)} different dataset descriptions, not one")
        digest, text, name = sent.pop()
        if sha(text) != digest or name is not None:
            fail(f"{bundle}: a receipt's description does not match its own fingerprint, or carried the dataset's name")
        if bundle in CONTEXTS:
            (COPIES / f"{bundle}.txt").write_text(text, encoding="utf-8", newline="")
            sums[bundle] = digest
    (COPIES / "SHA256SUMS.json").write_text(json.dumps(sums, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def contexts() -> list[dict]:
    sums = json.loads((COPIES / "SHA256SUMS.json").read_text(encoding="utf-8"))
    out = []
    for bundle, name in CONTEXTS.items():
        text = (COPIES / f"{bundle}.txt").read_text(encoding="utf-8")
        if sha(text) != sums.get(bundle):
            fail(f"the copy of {bundle}'s description does not match its recorded fingerprint")
        out.append({"dataset": name, "bundle": bundle, "text": text, "sha256": sums[bundle], "chars": len(text)})
    return out


def judge_rubric() -> list[dict]:
    """What the judges' read_rubric tool returned, by question type (only its last note changes)."""
    out = []
    for family in Family:
        stand_in = SimpleNamespace(item=SimpleNamespace(family=family))
        tool = next(t for t in judge.example_tools(stand_in) if t.name == "read_rubric")
        out.append({"family": family.value, "text": tool.run(None)})
    return out


def main() -> None:
    stamp = traceforge.code_stamp()
    if stamp != STAMP:
        fail(f"TraceForge {stamp} is importable, not the frozen {STAMP}")
    tabs = []
    for variant, label, fp, runs in READING:
        instructions = VARIANTS[variant] or A.INSTRUCTIONS
        system = reading_system(instructions)
        got = A.prompt_sha256(VARIANTS[variant])
        if got[:12] != fp or reading_fingerprint(system) != got:
            fail(f"{label}: its prompt fingerprint is {got[:12]}, not {fp}")
        tabs.append({"id": variant, "label": label, "fingerprint": fp, "runs": runs, "text": system,
                     "accuracy": [{"model": m, "right": s[variant][0], "of": s[variant][1]} for m, s in ACCURACY.items()]})
    if (ROOT / "runs" / "stage1-eval-v1").is_dir():
        check_records(receipts())
        checked = "the evaluation records"
    else:
        checked = "the frozen code"

    judge_tools = judge.example_tools(None)
    data = {
        "stamp": stamp,
        "checked_against": checked,
        "reading": {
            "name": "Reading agent", "version": A.PROMPT_VERSION, "agent": A.AGENT_VERSION, "plan_language": plan_module.PLAN_VERSION,
            "use": "Writes the reading plan for an uploaded dataset, at the first review point.",
            "sources": [{"path": "src/traceforge/ingest/agent.py", "url": REPO + "src/traceforge/ingest/agent.py"},
                        {"path": "src/traceforge/ingest/plan.py", "url": REPO + "src/traceforge/ingest/plan.py"},
                        {"path": "scripts/stage1_prompt_variants.py", "url": REPO + "scripts/stage1_prompt_variants.py"}],
            "tabs": tabs,
            "task": A.TASK,
            "nudge": A.NUDGE,
        },
        "context": {
            "name": "What each dataset's owner told the reading agent", "use": "Sent only in the runs that could read the dataset's description, after the task, inside this frame.",
            "frame": A.CONTEXT_FRAME,
            "datasets": contexts(),
            "withheld": "SimPhysQA (all three datasets): the dataset's own summary was supplied.",
            "sources": [{"path": "src/traceforge/ingest/agent.py", "url": REPO + "src/traceforge/ingest/agent.py"}],
        },
        "describe": {
            "name": "Description writer", "version": describe_prompt.PROMPT_VERSION,
            "use": "Writes a plain-language description of each episode's public part, before questions are built.",
            "text": describe_prompt.instructions(DescribeOptions(provider="openai", model="gpt-5.6-sol", **DESCRIBE_LIMITS)),
            "sources": [{"path": "src/traceforge/describe/prompt.py", "url": REPO + "src/traceforge/describe/prompt.py"}],
        },
        "link": {
            "name": "Evidence linker", "version": linker.PROMPT_VERSION,
            "use": "Ties each fact of a report to the sentences that show it, then looks again for sentences it missed.",
            "tabs": [{"id": "link", "label": "Linking", "text": linker.instructions()},
                     {"id": "recall", "label": "Recall pass", "text": linker.instructions(step="recall")}],
            "sources": [{"path": "src/traceforge/link/linker.py", "url": REPO + "src/traceforge/link/linker.py"}],
        },
        "judge": {
            "name": "Model judge", "version": judge.PROMPT_VERSION, "rubric_version": rubric.RUBRIC_VERSION,
            "use": "Judges one question of an expert's packet against the rubric, as the experts did, without seeing their verdicts.",
            "text": None,  # set below
            "task": "Write the worked example for question {question id}.",
            "rubric": judge_rubric(),
            "sources": [{"path": "src/traceforge/review/example.py", "url": REPO + "src/traceforge/review/example.py"},
                        {"path": "src/traceforge/review/rubric.py", "url": REPO + "src/traceforge/review/rubric.py"}],
        },
    }
    # the judges' system text, as the frozen agent loop builds it for the worked-example agent
    from traceforge.agent.loop import _system
    data["judge"]["text"] = _system(judge.INSTRUCTIONS_TEXT, judge_tools, None)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: 4 reading prompts ({', '.join(t['fingerprint'] for t in tabs)}), checked against {checked}")


if __name__ == "__main__":
    main()
