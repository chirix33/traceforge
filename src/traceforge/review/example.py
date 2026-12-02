"""A worked example for reviewers: an agent reviews one direct question by the rubric and shows
its steps, so a reviewer can see one way to approach the work.

It is guidance and nothing else. It never produces a ``Judgment``, never touches the form, and
Gate 3 cannot read it. The question stays in the review, and the packet says the reviewer judges
it too. The question is drawn by a seed from the item set's digest, so nobody can choose a
flattering one; the requester reads the result before sending, and a rerun needs a stated reason.

The tools read the packet record of that question, so the agent sees what a reviewer sees and
needs no knowledge of the domain. The checker proves the answer follows the rubric and quotes
only what the agent opened. It cannot prove the judgment is right; that is why a person reads it.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from traceforge.agent import FINISH, AgentStep, Tool, run_agent, step_schema
from traceforge.capability.contracts import Family
from traceforge.describe.llm import LLMClient
from traceforge.describe.models import CLAUDE_EFFORTS, OLLAMA_EFFORTS, Attempt, DescribeOptions
from traceforge.items.models import Item, ItemSet
from traceforge.items.render import answer_format, completion_line, supplied_line
from traceforge.link.linker import _norm
from traceforge.review.models import ExampleFinding, ExampleFormField, ExampleStep, ExampleView, PacketItem
from traceforge.review.render import criterion_label
from traceforge.review.rubric import CATEGORIES, CRITERIA, FAMILY_NOTES, FORM_INSTRUCTIONS, INSTRUCTIONS

# The agent works with the names reviewers see in the form; records keep the rubric's own names.
LABELS = [criterion_label(c) for c in CRITERIA]
_INTERNAL = {criterion_label(c): c for c in CRITERIA}


def _internal(name: Any) -> str:
    """A criterion by its rubric name, whichever name was given."""
    return _INTERNAL.get(str(name), str(name))

EXAMPLE_VERSION = "traceforge-worked-example/0.1.0"
PROMPT_VERSION = "traceforge-worked-example-prompt/0.3.0"  # 0.3.0: criteria by the names the form shows
EXAMPLE_FAMILY = Family.DIRECT  # a worked example shows one direct question; no other family stands in
OBSERVATION_SHOWN = 1500  # how much of each tool result the packet shows; the artifact keeps it all
HELD_BACK_SHOWN = 60  # held-back facts one tool result names
FINDINGS = ("acceptable", "material_error", "not_applicable")
JUDGMENTS = ("acceptable", "material_error")
FORM_FIELDS = ("judgment", "criteria columns", "category columns", "note")
MIN_QUOTE = 4

INSTRUCTIONS_TEXT = """You are writing a worked example for expert reviewers. You review ONE question the way the rubric asks, and show your steps, so that a reviewer can see one way to approach the work. Your judgment is not counted and does not replace the reviewer's.

Start by reading the question and the rubric. Then check the source evidence for yourself: open what the rubric asks you to check rather than assuming it. Follow the rubric exactly, and say which part of it each step serves. Rely only on what the tools show you, not on outside knowledge of the subject. If something is wrong, say so plainly: a material error is as good an example as an acceptable item.

Write for a reviewer reading along: for example, "This is a direct question, so the rubric asks me to check the value against the source and that the question names exactly one reading, so I will open the evidence for ...".

When you finish, your answer gives:
- approach: what kind of question this is and what the rubric therefore asks you to check;
- criteria: every criterion once, with your finding, why, and quotes copied exactly from what the tools returned (not_applicable needs only the why);
- judgment, categories and note: a material_error needs at least one category and a note saying what is wrong and where. For this example, also give no categories to an acceptable item, and make the judgment material_error exactly when some criterion is;
- filling_the_form: for each of the form's fields (judgment, criteria columns, category columns, note), what you would enter or leave empty, and why, including which fields are optional.

Say truthfully where each rule comes from. read_rubric shows the rubric and the form's instructions: credit only what they say to them. The two rules above marked "for this example" are this example's, not the rubric's, so do not say the rubric requires them.

The output is checked automatically: a quote that is not in what the tools returned is refused."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExampleOptions(_Strict):
    provider: Literal["claude", "openai", "ollama", "local"]
    model: str
    base_url: str | None = None  # local servers
    effort: str | None = None
    thinking: bool | None = None  # local servers and Ollama
    timeout_s: float = Field(default=600.0, gt=0)
    max_tokens: int = 8000
    max_steps: int = Field(default=16, ge=1, le=30)  # a question resting on many facts takes more reads

    @model_validator(mode="after")
    def _fits_provider(self) -> ExampleOptions:
        if self.provider == "claude" and self.effort is not None and self.effort not in CLAUDE_EFFORTS:
            raise ValueError(f"Claude effort must be one of {sorted(CLAUDE_EFFORTS)}")
        if self.provider == "ollama" and self.effort is not None and self.effort not in OLLAMA_EFFORTS:
            raise ValueError(f"Ollama effort must be one of {sorted(OLLAMA_EFFORTS)}")
        if self.thinking is not None and self.provider not in ("local", "ollama"):
            raise ValueError("the thinking switch applies to local servers and Ollama only")
        return self

    def label(self) -> str:
        extra = self.effort or {True: "thinking", False: "no thinking", None: None}[self.thinking]
        return f"{self.provider} {self.model}" + (f" ({extra})" if extra else "")

    def client_options(self) -> DescribeOptions:
        return DescribeOptions(
            provider=self.provider,
            model=self.model,
            base_url=self.base_url,
            effort=self.effort,
            thinking=self.thinking,
            timeout_s=self.timeout_s,
        )


class WorkedExample(_Strict):
    version: str = EXAMPLE_VERSION
    code: str | None = None  # the TraceForge version and code fingerprint that made it (None: before 1.0.0)
    prompt_version: str = PROMPT_VERSION
    schema_sha256: str
    options: ExampleOptions
    item_set: str
    item_set_digest: str
    item_id: str
    number: int  # 1 for the first run of these items; later runs are reruns
    rerun_reason: str | None = None
    consent: list[dict[str, Any]] = Field(default_factory=list)  # when the question, its answer and its evidence left this machine
    started_at: datetime
    status: Literal["finished", "failed"]
    finding: str | None = None  # why it failed
    repaired: bool = False
    steps: list[AgentStep]
    final: dict[str, Any] | None = None
    attempts: list[Attempt] = Field(default_factory=list)

    def digest(self) -> str:
        """The example's content; the code stamp (which code made it) is a receipt, not content."""
        return hashlib.sha256(json.dumps(self.model_dump(mode="json", exclude={"code"}), sort_keys=True).encode()).hexdigest()


class WorkedExampleRecord(_Strict):
    """A worked example of the current attempt, as the run tracks it."""

    item_set: str
    item_set_digest: str
    item_id: str
    number: int
    label: str  # provider and model; never shown to a reviewer
    status: Literal["finished", "failed"]
    judgment: str | None = None
    rerun_reason: str | None = None
    digest: str


def choose_item(items: ItemSet, seed: str) -> Item | None:
    """The question to show, drawn by a seed from the item set's digest; None if there is no direct question."""
    candidates = sorted((i for i in items.items if i.family is EXAMPLE_FAMILY), key=lambda i: i.item_id)
    return random.Random(f"{seed}:worked-example").choice(candidates) if candidates else None


def final_schema() -> dict:
    def fixed(*required, **properties) -> dict:
        return {"type": "object", "additionalProperties": False, "required": list(required), "properties": properties}

    text = {"type": "string"}
    finding = fixed(
        "criterion",
        "finding",
        "why",
        "quotes",
        criterion={"type": "string", "enum": LABELS},
        finding={"type": "string", "enum": list(FINDINGS)},
        why=text,
        quotes={"type": "array", "items": text},
    )
    field = fixed("field", "value", "why", field={"type": "string", "enum": list(FORM_FIELDS)}, value=text, why=text)
    return fixed(
        "approach",
        "criteria",
        "judgment",
        "categories",
        "note",
        "filling_the_form",
        approach=text,
        criteria={"type": "array", "items": finding},
        judgment={"type": "string", "enum": list(JUDGMENTS)},
        categories={"type": "array", "items": {"type": "string", "enum": list(CATEGORIES)}},
        note=text,
        filling_the_form={"type": "array", "items": field},
    )


def schema_sha256(tools: list[Tool] | None = None) -> str:
    schema = step_schema(tools or example_tools(None), final_schema())
    return hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()


def _json(value: Any) -> str:
    return json.dumps(value, indent=1, ensure_ascii=False, default=str)


def example_tools(p: PacketItem | None) -> list[Tool]:
    """Read-only views of one question's packet record. ``p`` may be None only to name the tools."""

    def fact_of(argument: str | None):
        wanted = (argument or "").strip()
        return next((f for f in p.facts if wanted in (f.ref, f.ref.split("#", 1)[-1])), None)

    def unknown(argument: str | None) -> str:
        return f"There is no fact {argument!r}. The facts are: {', '.join(f.ref for f in p.facts) or 'none'}."

    def read_question(_):
        item, pub, pr = p.item, p.item.public, p.item.private
        given = [supplied_line(s) for s in pub.supplied] + [f"discloses {d.fact}: {d.reason}" for d in pub.disclosed]
        reference = [f"{c.kind}: {c.text}" for c in pr.claims] + [completion_line(c) for c in pr.completions]
        return _json(
            {
                "family": item.family.value,
                "question": pub.question,
                "answer_format": answer_format(item),
                "also_given_to_the_model": given,
                "reference_answer_private": pr.answer_text,
                "reference_details": reference,
                "facts": [{"ref": f.ref, "name": f.name, "roles": f.roles, "seen_by_the_model": f.visibility} for f in p.facts],
            }
        )

    def read_rubric(_):
        return _json(
            {
                "how_to_judge": INSTRUCTIONS,
                "form_instructions": FORM_INSTRUCTIONS,
                "criteria": {criterion_label(name): text for name, text in CRITERIA.items()},  # as the form names them
                "error_categories": CATEGORIES,
                "note_on_this_family": FAMILY_NOTES[p.item.family],
            }
        )

    def read_fact(argument):
        f = fact_of(argument)
        if f is None:
            return unknown(argument)
        return _json({"ref": f.ref, "name": f.name, "roles": f.roles, "seen_by_the_model": f.visibility, "provenance": f.provenance, "content": f.content})

    def read_evidence(argument):
        f = fact_of(argument)
        if f is None:
            return unknown(argument)
        rows = [{"where": e.pointer, "placed_by_traceforge": e.derived, "shows": e.text} for e in f.evidence]
        return _json({"fact": f.name, "evidence": rows} if rows else {"fact": f.name, "evidence": "this fact points to no source evidence"})

    def read_annotation(_):
        rows = []
        for c in p.context:
            a = c.annotation
            units = [{"sentence": s.unit_id or "summary", "text": s.text} for s in ([a.summary] if a.summary else []) + a.units]
            rows.append({"episode": c.episode_id, "description": a.description_status, "shown_with_the_question": units})
        return _json(rows)

    def read_cut(_):
        rows = []
        for c in p.context:
            texts = []
            for audit in c.text_audit:
                public = [{"sentence": s.n, "text": s.text} for s in audit.sentences if s.shown != "no"]
                texts.append({"file": audit.file or audit.source_id, "shown": audit.shown, "public_sentences": public, "hidden_sentences": len(audit.sentences) - len(public)})
            names = [f.name for f in c.held_back]
            rows.append(
                {
                    "episode": c.episode_id,
                    "cutoff": c.cutoff.rule.value,
                    "texts": texts or "this episode has no text",
                    "held_back_count": len(names),
                    "held_back_from_the_model": names[:HELD_BACK_SHOWN],  # a measured series can hold back hundreds of readings
                }
            )
        return _json(rows)

    return [
        Tool("read_question", "the question, its answer format, the private reference answer, and the facts it rests on (no argument)", read_question),
        Tool("read_rubric", "how to judge, the form's instructions, the criteria, the error categories, and the note on this question's family (no argument)", read_rubric),
        Tool("read_fact", "one fact's content and provenance (argument: its ref, from read_question)", read_fact),
        Tool("read_evidence", "where a fact comes from in the source files, and what is there (argument: its ref)", read_evidence),
        Tool("read_annotation", "the annotation the model is shown with the question (no argument)", read_annotation),
        Tool("read_cut", "what the model sees of the text, and which facts are held back from it (no argument)", read_cut),
    ]


_NOISE = re.compile(r'[\\"\[\]]')


def _plain(text: str) -> str:
    """For comparing a quote with a tool result: JSON escapes and excerpt marks do not count."""
    return _norm(_NOISE.sub("", text.replace("\\n", " ")))


def check_final(final: dict[str, Any], steps: list[AgentStep], p: PacketItem) -> list[str]:
    """Why the answer does not follow the rubric or quotes what the agent did not open; [] if it is fine."""
    problems: list[str] = []
    used = {s.tool for s in steps if s.tool != FINISH}
    read = " ".join(_plain(s.observation or "") for s in steps if s.tool != FINISH)
    for tool in ("read_question", "read_rubric"):
        if tool not in used:
            problems.append(f"{tool} was never called")
    if "read_evidence" not in used and any(f.evidence for f in p.facts):
        problems.append("read_evidence was never called, though the facts have evidence")
    if not str(final.get("approach") or "").strip():
        problems.append("approach is empty")

    rows = final.get("criteria") if isinstance(final.get("criteria"), list) else []
    rows = [r for r in rows if isinstance(r, dict)]
    named = [_internal(r.get("criterion")) for r in rows]
    missing = [criterion_label(c) for c in CRITERIA if c not in named]
    if missing:
        problems.append(f"criteria lacks {missing}")
    if len(named) != len(set(map(str, named))) or set(map(str, named)) - set(CRITERIA):
        problems.append("criteria must name each criterion of the rubric exactly once")
    for r in rows:
        name, finding = criterion_label(_internal(r.get("criterion"))), r.get("finding")
        if finding not in FINDINGS:
            problems.append(f"{name}: the finding must be one of {list(FINDINGS)}")
        if not str(r.get("why") or "").strip():
            problems.append(f"{name}: why is empty")
        quotes = r.get("quotes") if isinstance(r.get("quotes"), list) else []
        if finding in ("acceptable", "material_error") and not quotes:
            problems.append(f"{name}: a finding needs a quote from what the tools returned")
        for quote in quotes:
            q = _plain(str(quote))
            if len(q) < MIN_QUOTE or q not in read:
                problems.append(f"{name}: the quote {str(quote)[:80]!r} is not in what the tools returned")
    findings = {_internal(r.get("criterion")): r.get("finding") for r in rows}
    if findings.get("language_fidelity") in ("acceptable", "material_error") and "read_annotation" not in used:
        problems.append("language_fidelity has a finding, but read_annotation was never called")
    if findings.get("public_private_separation") in ("acceptable", "material_error") and "read_cut" not in used:
        problems.append("public_private_separation has a finding, but read_cut was never called")

    judgment = final.get("judgment")
    categories = final.get("categories") if isinstance(final.get("categories"), list) else []
    if judgment not in JUDGMENTS:
        problems.append(f"judgment must be one of {list(JUDGMENTS)}")
    if (judgment == "material_error") != ("material_error" in findings.values()):
        problems.append("the judgment is material_error exactly when some criterion's finding is")
    if [c for c in categories if c not in CATEGORIES]:
        problems.append(f"categories must be from {sorted(CATEGORIES)}")
    if judgment == "material_error" and (not categories or not str(final.get("note") or "").strip()):
        problems.append("a material_error needs at least one category and a note saying what is wrong and where")
    if judgment == "acceptable" and categories:
        problems.append("an acceptable item has no categories")

    form = final.get("filling_the_form") if isinstance(final.get("filling_the_form"), list) else []
    form = [r for r in form if isinstance(r, dict)]
    absent = [f for f in FORM_FIELDS if f not in {str(r.get("field")) for r in form}]
    if absent:
        problems.append(f"filling_the_form lacks {absent}")
    for r in form:
        if r.get("field") == "judgment" and str(r.get("value") or "").strip() != judgment:
            problems.append("filling_the_form's judgment value differs from the judgment")
        if not str(r.get("why") or "").strip():
            problems.append(f"filling_the_form {r.get('field')}: why is empty")
    return problems


def run_example(p: PacketItem, client: LLMClient, options: ExampleOptions):
    """Run the agent on one question's packet record. Raises ``LLMError`` if the provider fails."""
    tools = example_tools(p)
    task = f"Write the worked example for question {p.item.item_id}."
    return run_agent(
        client,
        INSTRUCTIONS_TEXT,
        task,
        tools,
        final_schema(),
        lambda final, steps: check_final(final, steps, p),
        max_steps=options.max_steps,
        max_tokens=options.max_tokens,
    )


def to_view(example: WorkedExample) -> ExampleView:
    """What a reviewer sees of a finished example: no provider, no model (packets stay blind)."""
    if example.status != "finished" or example.final is None:
        raise ValueError("only a finished worked example can go in a packet")
    f = example.final
    return ExampleView(
        item_id=example.item_id,
        approach=f["approach"],
        steps=[
            ExampleStep(
                number=s.number,
                reason=s.reason,
                tool=s.tool,
                argument=s.argument,
                saw=(s.observation or "")[:OBSERVATION_SHOWN] + (" ...(cut here)" if len(s.observation or "") > OBSERVATION_SHOWN else ""),
            )
            for s in example.steps
            if s.tool != FINISH
        ],
        criteria=[ExampleFinding(criterion=_internal(r["criterion"]), finding=r["finding"], why=r["why"], quotes=[str(q) for q in r.get("quotes", [])]) for r in f["criteria"]],
        judgment=f["judgment"],
        categories=list(f.get("categories", [])),
        note=f.get("note") or None,
        filling_the_form=[ExampleFormField(field=r["field"], value=r["value"], why=r["why"]) for r in f["filling_the_form"]],
    )


def render_example_text(example: WorkedExample) -> str:
    """The example as its requester checks it before sending."""
    lines = [
        f"worked example of {example.item_id} (run {example.number}, {example.options.label()}): {example.status}"
        + (f"; rerun because: {example.rerun_reason}" if example.rerun_reason else ""),
    ]
    if example.finding:
        lines.append(f"  failed: {example.finding}")
    for s in example.steps:
        lines.append(f"  {s.number}. {s.reason}")
        if s.tool != FINISH:
            lines.append(f"     [{s.tool}{' ' + s.argument if s.argument else ''}]")
        elif s.observation:
            lines.append(f"     [refused: {s.observation}]")
    if example.final:
        f = example.final
        lines.append(f"  approach: {f['approach']}")
        for r in f["criteria"]:
            lines.append(f"  {criterion_label(_internal(r['criterion']))}: {r['finding']}. {r['why']}")
            lines.extend(f'    "{q}"' for q in r.get("quotes", []))
        lines.append(f"  judgment: {f['judgment']}" + (f"; categories {f['categories']}" if f.get("categories") else "") + (f"; note: {f['note']}" if f.get("note") else ""))
        lines.extend(f"  form, {r['field']}: {r['value'] or '(left empty)'}. {r['why']}" for r in f["filling_the_form"])
    return "\n".join(lines)
