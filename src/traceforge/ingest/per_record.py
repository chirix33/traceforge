"""Fields that belong to each record, not to the trace (a Gate 1 warning).

Some sources hold several records per trace: one record per question asked about the same
run, say. A field can then hold something about the record's own question (its answer key,
for example) rather than about the trace. Read as a trace fact, it leaks the answers into
the trace, and the grouped reading has merge conflicts.

The check knows no domain and looks at no field names. For each fact rule of the plan it
reads every record of a multi-record trace on its own and compares the facts the rule gives,
matched the way the reader merges them: by fact id. Relations are a set to the reader (two ends
and a meaning; a second record can add one but never contradict one), so they are never
reported, only counted as shared facts when other rules are checked. A rule is
reported for a trace when its facts differ between records that otherwise agree: the facts
the other rules read from them match (at least half of those both records have, or the other
rules share none). A trace whose records disagree everywhere is more likely a wrong grouping,
which the reader's own ``merge-conflict`` findings already report.

Grouping: the plan's own, when it puts several records in one trace; otherwise the card's
merge suggestion, if there is one; otherwise there is nothing to check.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass
from typing import Any

from traceforge.ingest.loader import LoadedBundle
from traceforge.ingest.plan import FACT_KINDS, ReadingPlan
from traceforge.ingest.plan_reader import PlanError, execute, group_members, plan_paths

MAX_GROUPS = 50  # multi-record traces compared (an evenly spread sample of larger datasets)
AGREE = 0.5  # share of the other rules' shared facts that must match for records to "otherwise agree"


@dataclass
class PerRecordField:
    kind: str  # the fact kind, e.g. "outcomes"
    number: int  # the rule's number within its kind, from 1
    rule: str  # how the card names the rule: "outcomes", or "outcomes rule 2" when the kind has several
    field: str  # the rule's list (``each``) or, for a record rule, the fields it reads
    differing: int  # traces whose records give this rule different facts while otherwise agreeing
    groups: int  # multi-record traces where at least two records give this rule facts
    sampled: bool  # the traces compared are a sample
    suggested: bool  # the grouping is the merge suggestion's, not the plan's own


def _rule_field(plan: ReadingPlan, kind: str, n: int) -> str:
    rule = getattr(plan, kind)[n]
    if rule.each:
        return rule.each
    none = {k: [] for k in FACT_KINDS}
    bare = plan.model_copy(update={**none, "ignored": {}, "episodes": plan.episodes.model_copy(update={"key": None, "split": None, "document": None, "context": {}})})
    only = bare.model_copy(update={kind: [rule]})
    paths = sorted(plan_paths(only) - plan_paths(bare))
    return ", ".join(paths) if paths else "the record itself"


def _key(kind: str, fact: Any) -> str:
    return f"{fact.source_id}->{fact.target_id}:{fact.relation.value}" if kind == "relations" else str(fact.id)


def _content(kind: str, rule: Any, fact: Any) -> str:
    if kind == "relations":
        return _key(kind, fact)  # the reader keeps the first of a repeated relation, whatever its label
    data = fact.model_dump(mode="json", exclude={"origin", "evidence"})
    if kind == "steps" and rule.index is None:
        data.pop("index", None)  # numbered by time order within each record: not read from the data
    return json.dumps(data, sort_keys=True, default=str)


def per_record_fields(bundle: LoadedBundle, plan: ReadingPlan, merged: ReadingPlan | None = None) -> list[PerRecordField]:
    """Fact rules whose facts differ between records of one trace that otherwise agree.

    ``merged`` is the merge suggestion's plan (used only when the plan itself does not group)."""
    try:
        groups = group_members(bundle, plan)
        suggested = False
        if not groups or max(len(m) for m in groups.values()) < 2:
            if merged is None:
                return []
            groups, suggested = group_members(bundle, merged), True
            grouping = merged
        else:
            grouping = plan
    except PlanError:
        return []
    multi = [m for m in groups.values() if len(m) > 1]
    if not multi:
        return []
    sampled = len(multi) > MAX_GROUPS
    if sampled:
        step = len(multi) / MAX_GROUPS
        multi = [multi[int(i * step)] for i in range(MAX_GROUPS)]

    # a copy of the bundle holding only the sampled records, read one record per episode
    rows = bundle.tables[plan.records.table]
    keep = sorted({row for m in multi for _, row in m})
    sub = dataclasses.replace(bundle, tables={**bundle.tables, plan.records.table: [rows[i] for i in keep]})
    sub_grouping = grouping.model_copy(update={"variants": None})
    try:
        sub_groups = [m for m in group_members(sub, sub_grouping).values() if len(m) > 1]
    except PlanError:
        return []

    single = plan.model_copy(update={"variants": None, "episodes": plan.episodes.model_copy(update={"key": None})})
    none = {k: [] for k in FACT_KINDS}
    rules = [(kind, n) for kind in FACT_KINDS for n in range(len(getattr(plan, kind)))]
    # (kind, n) -> record id -> fact key -> content
    facts: dict[tuple[str, int], dict[str, dict[str, str]]] = {}
    for kind, n in rules:
        rule = getattr(plan, kind)[n]
        try:
            ds = execute(sub, single.model_copy(update={**none, kind: [rule]}))
        except PlanError:
            return []
        facts[(kind, n)] = {ep.id: {_key(kind, f): _content(kind, rule, f) for f in getattr(ep, kind)} for ep in ds.episodes}

    def conflicts(r: tuple[str, int], ids: list[str]) -> tuple[int, int]:
        """(fact keys two or more records give with different content, fact keys two or more give)."""
        by_key: dict[str, set[str]] = {}
        for i in ids:
            for k, c in facts[r].get(i, {}).items():
                by_key.setdefault(k, set()).add(c)
        seen = {k for k in by_key if sum(k in facts[r].get(i, {}) for i in ids) > 1}
        return sum(len(by_key[k]) > 1 for k in seen), len(seen)

    out = []
    for kind, n in rules:
        differing = considered = 0
        for members in sub_groups:
            ids = [i for i, _ in members]
            if sum(bool(facts[(kind, n)].get(i)) for i in ids) < 2:
                continue
            considered += 1
            bad, _ = conflicts((kind, n), ids)
            if not bad:
                continue
            other_bad = other_shared = 0
            for r in rules:
                if r != (kind, n):
                    b, s = conflicts(r, ids)
                    other_bad, other_shared = other_bad + b, other_shared + s
            if other_shared == 0 or (other_shared - other_bad) / other_shared >= AGREE:
                differing += 1
        if differing:
            name = kind if len(getattr(plan, kind)) == 1 else f"{kind} rule {n + 1}"
            out.append(PerRecordField(kind, n + 1, name, _rule_field(plan, kind, n), differing, considered, sampled, suggested))
    return out


def describe(f: PerRecordField, key: str | None = None) -> str:
    """The card's one-line warning, in plain words."""
    grouped = f" (grouped by `{key}` as suggested)" if f.suggested and key else (" (grouped as suggested)" if f.suggested else "")
    of = f"{f.differing} of {f.groups} {'sampled ' if f.sampled else ''}group{'s' if f.groups != 1 else ''}"
    return (f"`{f.field}` ({f.rule}) differs between records of the same trace{grouped} in {of}. It likely belongs to each "
            "record's question (such as an answer key) rather than to the trace. Consider moving it to `ignored`.")
