"""The Gate 1 reading card: a plain-language view of a reading plan (design D9).

Decisions first, detail collapsed (the keep-review-flow-simple guidance):

1. what the assistant says it did, and (collapsed) the dataset context it was told, with its
   own sentence on what relied on it;
2. the five big choices: what an episode is (with records per episode), time model and unit,
   evidence or origin, split, documents;
3. what is read, from where: one row per rule, each with one real example and its real file
   location;
4. things to confirm: the unit, constants, label meanings, role maps, public context fields,
   a ``cite`` override;
5. flags (one episode only, mixed value types, and the one-click merge suggestion, Q4), and
   warnings for fields that differ between records of one trace (they likely belong to each
   record's question, such as an answer key, not to the trace: see ``per_record``);
6. not read, grouped, with reasons where given;
7. findings.

The card is data (``ReadingCard``) rendered as text or as a script-free HTML page.
"""

from __future__ import annotations

import html
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from traceforge.ingest.loader import LoadedBundle
from traceforge.ingest.per_record import PerRecordField, describe, per_record_fields
from traceforge.ingest.plan import FACT_KINDS, ReadingPlan, Ref
from traceforge.ingest.plan_reader import PlanError, execute, group_sizes, unread_fields
from traceforge.ingest.profile import MergeSuggestion, Profile, kind_of, merge_suggestion, profile_bundle
from traceforge.review.packet import where_in_files
from traceforge.trace.model import Finding, Severity, TraceDataset

_SINGULAR = {"entities": "entity", "steps": "step", "observations": "observation", "events": "event", "relations": "relation", "outcomes": "outcome"}


@dataclass
class RuleRow:
    kind: str
    number: int
    reads: str  # plain words: for each item of X, field = where
    example: str | None = None
    location: str | None = None
    facts: int = 0


@dataclass
class ReadingCard:
    dataset: str
    proposed_by: str | None  # e.g. "the assistant (openai gpt-5.6-sol, shapes tier)"; None for a hand-written plan
    status: str | None  # finished / failed (best draft shown)
    summary: str | None
    context: str | None
    context_use: str | None
    choices: list[tuple[str, str]]  # (choice, what the plan says)
    rules: list[RuleRow]
    confirm: list[str]
    flags: list[str]
    merge: MergeSuggestion | None
    not_read: list[tuple[str, str]]  # (field group, reason or "")
    findings: list[tuple[str, str, int, str]]  # (severity, code, count, first message)
    edits: int = 0  # plan elements changed at Gate 1 so far
    per_record: list[PerRecordField] = field(default_factory=list)  # fact rules that differ between records of one trace
    extra: dict[str, Any] = field(default_factory=dict)


def describe_ref(ref: Ref | None) -> str:
    return "-" if ref is None else ref.describe()


def _rule_text(kind: str, rule: Any) -> str:
    parts = []
    for name, value in rule:
        if name in ("each", "meaning", "parameters", "table", "on") or value is None or value == [] or value is False or value == "":
            continue
        if isinstance(value, Ref):
            parts.append(f"{name} = {describe_ref(value)}")
        elif isinstance(value, list) and value and isinstance(value[0], Ref):
            parts.append(f"{name} = " + " and ".join(describe_ref(v) for v in value))
        elif value is True:
            parts.append(name)
        elif isinstance(value, str):
            parts.append(f"{name} = {json.dumps(value)}")
    for p in getattr(rule, "parameters", []) or []:
        parts.append(f"parameters from `{p.each}`: {p.name.describe()} = {p.value.describe()}")
    where = f"each item of `{rule.each}`" if rule.each else "each record"
    if rule.table:  # a rule that reads its own table: every row sharing the record's key
        rows = f"each row of {rule.table} whose `{rule.on}` is the record's"
        where = f"{rows}, each item of `{rule.each}` in it" if rule.each else rows
    return f"for {where}: " + "; ".join(parts)


def _constants(plan: ReadingPlan) -> list[str]:
    out = []
    E = plan.episodes
    for name, ref in [("episode key", E.key), ("split", E.split), ("document", E.document), *((f"context {k}", v) for k, v in E.context.items())]:
        if ref is not None and ref.path is None:
            out.append(f"{name} is {json.dumps(ref.const)}")
    for kind in FACT_KINDS:
        for n, rule in enumerate(getattr(plan, kind), 1):
            for name, value in rule:
                refs = value if isinstance(value, list) else [value]
                for v in refs:
                    if isinstance(v, Ref) and v.path is None:
                        out.append(f"{kind} rule {n}: {name} is {json.dumps(v.const)}")
    return out


def _example(bundle: LoadedBundle, plan: ReadingPlan, kind: str, n: int) -> tuple[str | None, str | None, int]:
    """One real fact read by rule ``n`` of ``kind`` alone, with where it is in the files."""
    only = plan.model_copy(update={k: (getattr(plan, k)[n : n + 1] if k == kind else []) for k in FACT_KINDS})
    try:
        ds = execute(bundle, only, max_episodes=3)
    except PlanError:
        return None, None, 0
    facts = [f for e in ds.episodes for f in getattr(e, kind)]
    if not facts:
        return None, None, 0
    fact = facts[0]
    shown = fact.model_dump(mode="json", exclude={"origin", "evidence", "parameters"}, exclude_defaults=True)
    text = json.dumps(shown, default=str, ensure_ascii=False)
    text = text if len(text) <= 200 else text[:200] + "..."
    pointer = getattr(fact, "origin", None) or (fact.evidence[0] if getattr(fact, "evidence", None) else None)
    location = where_in_files(pointer, ds.sources.get(pointer.source_id)) if pointer is not None else None
    return text, location, len(facts)


def build_card(
    bundle: LoadedBundle,
    plan: ReadingPlan,
    dataset: TraceDataset,
    findings: list[Finding],
    proposal: Any = None,
    profile: Profile | None = None,
    edits: int = 0,
) -> ReadingCard:
    """``dataset`` and ``findings`` are the current reading (plan plus mapping edits); ``proposal``
    is the agent's ``ReadingProposal``, if the plan came from one."""
    profile = profile or profile_bundle(bundle)
    eps = dataset.episodes
    E = plan.episodes
    sizes = group_sizes(bundle, plan)
    counts = sorted(sizes.values())
    spread = dict(sorted(Counter(counts).items()))
    per_episode = (f"records per episode {{count: episodes}}: {spread}" if len(spread) <= 6 else
                   f"{counts[0]} to {counts[-1]} records per episode, median {counts[len(counts) // 2]}") if counts else "no records"
    choices = [
        ("What an episode is",
         (f"all records with the same {describe_ref(E.key)}" if E.key else "one record")
         + f": {len(eps)} episodes from {sum(sizes.values())} records ({per_episode})"),
        ("Time", E.time_model.value + (f", unit {E.time_unit!r}" if E.time_unit else ", no unit")),
        ("Values are", "the material itself (checkable evidence)" if plan.effective_cite == "evidence"
         else "labels written about the documents (origin only, not evidence)"),
    ]
    if E.split:
        choices.append(("Split", f"from {describe_ref(E.split)}: {dict(sorted(Counter(str(e.split) for e in eps).items()))}"))
    else:
        choices.append(("Split", "none"))
    choices.append(("Documents", f"the document whose id is {describe_ref(E.document)}" if E.document else "none"))

    rules = []
    for kind in FACT_KINDS:
        for n, rule in enumerate(getattr(plan, kind)):
            example, location, count = _example(bundle, plan, kind, n)
            rules.append(RuleRow(kind, n + 1, _rule_text(kind, rule), example, location, count))
    for name, ref in E.context.items():
        rules.append(RuleRow("context", 0, f"public text `{name}` = {describe_ref(ref)}"))

    confirm = []
    if E.time_unit:
        confirm.append(f"the time unit {E.time_unit!r} (not written in the data: the plan asserts it)")
    confirm += [f"a constant, set by the plan and not read from the data: {c}" for c in _constants(plan)]
    for n, rule in enumerate(plan.relations, 1):
        confirm.append(f"relations rule {n}, label meanings: " + ", ".join(f"{k} -> {v.value}" for k, v in rule.meaning.items()))
    for n, rule in enumerate(plan.events, 1):
        if rule.role is not None and rule.role.map:
            confirm.append(f"events rule {n}, roles: {rule.role.describe()}")
    for name in E.context:
        confirm.append(f"the public context `{name}` is shown with every episode: check it holds no answers")
    if plan.cite_overridden:
        confirm.append(f"`cite` is set to {plan.cite!r} against TraceForge's rule (documents attached -> origin); this decides whether "
                       "answers count as checkable against the source")

    flags = []
    if len(eps) == 1:
        flags.append("the plan reads one episode only")
    kinds_by_quantity: dict[str, set[str]] = defaultdict(set)
    for e in eps:
        for o in e.observations:
            kinds_by_quantity[o.quantity].add(kind_of(o.value))
    mixed = sorted(q for q, k in kinds_by_quantity.items() if len(k) > 1)
    if mixed:
        flags.append(f"quantities with values of different types: {', '.join(mixed[:6])}")
    merge = merge_suggestion(bundle, plan, profile, len(eps))
    if merge is not None:
        flags.append("one record per episode, while some records look like the same trace (see the suggestion)")
    per_record = per_record_fields(bundle, plan, merge.plan if merge is not None else None)

    unread = unread_fields(bundle, plan)
    groups = Counter("/".join(p.split("/")[:3]) for p in unread)
    not_read = [(f"{p}", reason) for p, reason in plan.ignored.items()]
    not_read += [(f"{h} ({n} field{'s' if n > 1 else ''})", "") for h, n in groups.most_common()]

    by: dict[tuple[str, str], list[Finding]] = defaultdict(list)
    for f in findings:
        by[(f.severity.value, f.code)].append(f)
    order = {s.value: i for i, s in enumerate((Severity.ERROR, Severity.WARNING, Severity.INFO))}
    grouped = [(sev, code, len(fs), fs[0].message) for (sev, code), fs in sorted(by.items(), key=lambda x: (order[x[0][0]], x[0][1]))]

    proposed_by = status = summary = context = context_use = None
    if proposal is not None:
        proposed_by = f"the assistant ({proposal.options.label()}, {proposal.tier} tier)"
        status = "finished" if proposal.status == "finished" else f"failed ({proposal.finding}); this is the best plan it tried"
        summary, context_use = proposal.summary, proposal.context_use
        context = proposal.context.text if proposal.context else None
    return ReadingCard(
        dataset=bundle.manifest.dataset_id, proposed_by=proposed_by, status=status, summary=summary, context=context,
        context_use=context_use, choices=choices, rules=rules, confirm=confirm, flags=flags, merge=merge,
        not_read=not_read, findings=grouped, edits=edits, per_record=per_record,
    )


def warnings(card: ReadingCard) -> list[str]:
    """The card's warnings, one plain sentence each."""
    return [describe(f, card.merge.key if card.merge else None) for f in card.per_record]


# ----------------------------------------------------------------------------- rendering

def render_card_text(card: ReadingCard) -> str:
    out = [f"READING PLAN for {card.dataset}" + (f", proposed by {card.proposed_by}" if card.proposed_by else ""), ""]
    if card.status:
        out.append(f"The run {card.status}.")
    if card.summary:
        out += ["What the assistant says it did:", card.summary, ""]
    if card.context:
        out += ["What the assistant was told (the uploader's dataset context, word for word):", card.context, ""]
        out += [f"What relied on it, in the assistant's words: {card.context_use or '(it did not say)'}", ""]
    out.append("The big choices:")
    out += [f"  {i}. {name}: {value}" for i, (name, value) in enumerate(card.choices, 1)]
    out += ["", "What is read, from where:"]
    for r in card.rules:
        label = f"{r.kind} rule {r.number}" if r.number else r.kind
        out.append(f"- {label}: {r.reads}")
        if r.example:
            out.append(f"    e.g. {r.example}" + (f"  [from {r.location}]" if r.location else ""))
        elif r.kind != "context":
            out.append("    (reads nothing in a sample of episodes)")
    if card.confirm:
        out += ["", "Please confirm:"] + [f"  - {c}" for c in card.confirm]
    if card.flags:
        out += ["", "Flags:"] + [f"  - {f}" for f in card.flags]
    if card.merge:
        m = card.merge
        out += ["", f"Suggestion: group by `{m.key}`: {m.records} records -> {m.episodes_after} episodes ({m.evidence})"
                + (f"; the grouped reading has {m.errors_after} errors" if m.errors_after else "") + ". Apply it as a plan edit."]
    if card.per_record:
        out += [""] + [f"WARNING: {w}" for w in warnings(card)]
    if card.not_read:
        out += ["", f"Not read ({len(card.not_read)}):"] + [f"  - {p}" + (f": {why}" if why else "") for p, why in card.not_read]
    if card.findings:
        out += ["", "Findings:"] + [f"  {sev:7} {code} x{n}: {msg[:200]}" for sev, code, n, msg in card.findings]
    if card.edits:
        out += ["", f"Plan elements changed at Gate 1 so far: {card.edits}"]
    return "\n".join(out)


_STYLE = """body{font:15px/1.5 system-ui,sans-serif;max-width:980px;margin:2em auto;padding:0 16px;color:#1d2433;background:#fff}
h1{font-size:1.4em}h2{font-size:1.1em;margin-top:1.6em;border-bottom:1px solid #dde2ea}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #dde2ea;padding:4px 8px;vertical-align:top;text-align:left}
.confirm li{margin:.2em 0}.flag{background:#fff6df;padding:6px 10px;border-radius:6px}.err{color:#a3261d}.small{color:#5b6475;font-size:.9em}
details{margin:.4em 0}summary{cursor:pointer}code{background:#f2f4f8;padding:0 3px;border-radius:3px}
@media (prefers-color-scheme: dark){body{background:#14171d;color:#e3e7ee}td,th,h2{border-color:#363c48}code{background:#252a33}.flag{background:#3a3220}.small{color:#9aa3b4}}"""


def _code(escaped: str) -> str:
    """`x` -> <code>x</code> in already-escaped text."""
    parts = escaped.split("`")
    return "".join(f"<code>{p}</code>" if i % 2 else p for i, p in enumerate(parts)) if len(parts) % 2 else escaped


def render_card_html(card: ReadingCard) -> str:
    e = html.escape
    parts = [f"<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>Reading plan</title><style>{_STYLE}</style><body>",
             f"<h1>Reading plan for {e(card.dataset)}</h1>"]
    if card.proposed_by:
        parts.append(f"<p class='small'>Proposed by {e(card.proposed_by)}. {e(card.status or '')}</p>")
    if card.summary:
        parts.append(f"<h2>What the assistant says it did</h2><p>{e(card.summary)}</p>")
    if card.context:
        parts.append(f"<details><summary>What the assistant was told (the uploader's dataset context)</summary><pre style='white-space:pre-wrap'>{e(card.context)}</pre>"
                     f"<p>What relied on it, in the assistant's words: {e(card.context_use or '(it did not say)')}</p></details>")
    parts.append("<h2>The big choices</h2><table>" + "".join(f"<tr><th>{e(k)}</th><td>{e(v)}</td></tr>" for k, v in card.choices) + "</table>")
    if card.confirm:
        parts.append("<h2>Please confirm</h2><ul class='confirm'>" + "".join(f"<li>{e(c)}</li>" for c in card.confirm) + "</ul>")
    if card.flags or card.merge or card.per_record:
        parts.append("<h2>Flags</h2>" + "".join(f"<p class='flag'>{e(f)}</p>" for f in card.flags))
        if card.merge:
            m = card.merge
            parts.append(f"<p class='flag'><b>Suggestion:</b> group by <code>{e(m.key)}</code>: {m.records} records &rarr; {m.episodes_after} episodes. "
                         f"{e(m.evidence)}." + (f" The grouped reading has {m.errors_after} errors." if m.errors_after else "") + " Apply it as a plan edit.</p>")
        parts += [f"<p class='flag'><b>Warning:</b> {_code(e(w))}</p>" for w in warnings(card)]
    rows = "".join(
        f"<tr><td>{e(r.kind)}{' ' + str(r.number) if r.number else ''}</td><td>{e(r.reads)}</td>"
        f"<td>{e(r.example or '')}<div class='small'>{e(r.location or '')}</div></td></tr>"
        for r in card.rules
    )
    parts.append(f"<details open><summary><b>What is read, from where</b> ({len(card.rules)} rules)</summary>"
                 f"<table><tr><th>Rule</th><th>Reads</th><th>One real example</th></tr>{rows}</table></details>")
    if card.not_read:
        parts.append(f"<details><summary><b>Not read</b> ({len(card.not_read)})</summary><ul>"
                     + "".join(f"<li><code>{e(p)}</code>{': ' + e(w) if w else ''}</li>" for p, w in card.not_read) + "</ul></details>")
    if card.findings:
        errors = sum(n for s, _, n, _ in card.findings if s == "error")
        parts.append(f"<details{' open' if errors else ''}><summary><b>Findings</b>{f' ({errors} errors)' if errors else ''}</summary><ul>"
                     + "".join(f"<li class='{'err' if s == 'error' else ''}'>{e(s)} {e(c)} &times;{n}: {e(m[:300])}</li>" for s, c, n, m in card.findings)
                     + "</ul></details>")
    if card.edits:
        parts.append(f"<p class='small'>Plan elements changed at Gate 1 so far: {card.edits}</p>")
    parts.append("</body>")
    return "".join(parts)
