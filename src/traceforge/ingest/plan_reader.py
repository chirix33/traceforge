"""The generic reader: executes a reading plan on a loaded bundle.

It is deterministic and knows no domain. It reads every value itself, stamps each fact with
a pointer to where it was read, and never invents a value: a plan can only say where things
are. Problems become findings (an unmapped relation label is an ERROR, which Gate 1 blocks
on), never silent guesses.

Two source layouts, chosen by the records table's file format:

* JSON / JSONL records: one source per record (``record:<id>``) holding the record (with any
  joined rows merged in), cited by JSON pointer, with the file rows it came from.
* CSV / XLSX tables: the whole table is one source (``table:<id>``), cited by row and column,
  exactly as the hand-written table adapters do. A value from a joined table is cited in that
  table, by its own row.

A rule that names its own ``table`` (with an ``on`` key) reads every row of that table whose
``on`` column equals the record's ``on`` field: a record can own many rows (a run's events in an
events table). Those facts cite the other table (``table:<id>``) by row and column; inside the
reader their item paths start with ``@<table>/<row>``, which no JSON pointer can.

CSV stores every cell as text, so a CSV cell that is a plain decimal number is read as a number
when it is a value (an observation's, an outcome's, a parameter's) or a time; ids and labels are
kept as written. Readings of the record (or row) itself are named by what they are, entity,
quantity and step, so several value columns of one row, or one reading per line, never collide.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Callable, Iterator

from traceforge.ingest.loader import LoadedBundle
from traceforge.ingest.plan import FACT_KINDS, ParamRule, ReadingPlan, Ref
from traceforge.trace.model import (
    Entity,
    Episode,
    Event,
    EventRole,
    Finding,
    Observation,
    Outcome,
    Pointer,
    Quantity,
    Relation,
    Severity,
    Source,
    Step,
    TraceDataset,
    VariantLink,
)

ADAPTER_NAME = "reading-plan"
# 1.1: rule tables (one-to-many), `@key`, readings named by entity, quantity and step when a rule reads the
# record itself, CSV numbers read as numbers, joined values cited in their own table, `join-many` and
# `duplicate-reading` findings
READER_VERSION = "traceforge-plan-reader/1.1"
ROW_ITEM = "@"  # item paths of a rule table's rows start "@<table>/<row>"; a JSON pointer never does
_NUMBER_CELL = re.compile(r"[-+]?(?:(?:0|[1-9]\d*)(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?")
_INTEGER_CELL = re.compile(r"[-+]?\d+")


class PlanError(ValueError):
    """The plan cannot be executed at all (a table it names does not exist)."""


_MISSING = object()
_NOMATCH = object()  # the value did not match the reference's pattern

Chain = list[tuple[str, Any]]  # (pointer path, node) from the record down to the current item


def _unesc(key: str) -> str:
    return key.replace("~1", "/").replace("~0", "~")


def _esc(key: Any) -> str:
    return str(key).replace("~", "~0").replace("/", "~1")


def _get(node: Any, key: str) -> Any:
    if isinstance(node, dict):
        return node.get(key, _MISSING)
    if isinstance(node, list) and key.isdigit() and int(key) < len(node):
        return node[int(key)]
    return _MISSING


def _parts(path: str) -> list[str]:
    return [_unesc(p) for p in path.strip("/").split("/") if p and p != "."]


def iterate(record: Any, each: str) -> Iterator[tuple[str, Chain]]:
    """Every item ``each`` selects, as (pointer path, chain). The chain holds the record and
    each wildcard item: the levels ``../`` climbs. ``each`` = "" selects the record itself."""
    parts = _parts(each) if each else []

    def walk(node: Any, i: int, path: str, chain: Chain) -> Iterator[tuple[str, Chain]]:
        if i == len(parts):
            if chain[-1][0] != path:
                chain = chain + [(path, node)]
            yield path, chain
            return
        part = parts[i]
        if part == "*":
            items = enumerate(node) if isinstance(node, list) else (node.items() if isinstance(node, dict) else [])
            for k, v in items:
                here = f"{path}/{_esc(k)}"
                yield from walk(v, i + 1, here, chain + [(here, v)])
        else:
            v = _get(node, part)
            if v is not _MISSING:
                yield from walk(v, i + 1, f"{path}/{_esc(part)}", chain)

    yield from walk(record, 0, "", [("", record)])


@dataclass(frozen=True)
class Resolved:
    value: Any
    pointer: str | None  # the JSON pointer path read; None for a constant


def resolve(ref: Ref | None, chain: Chain, record: Any) -> Resolved | None:
    """The value a reference names and where it was read. None when it is absent or null."""
    if ref is None:
        return None
    if ref.path is None:
        return Resolved(ref.const, None)
    p = ref.path.strip()
    if p.startswith("/"):
        base, node, rest = "", record, _parts(p)
    else:
        level = len(chain) - 1
        while p.startswith("../"):
            p, level = p[3:], level - 1
        if level < 0:
            return None
        base, node = chain[level]
        rest = _parts(p)
    if rest == ["@key"]:  # the key under which the current '*' item is held
        if not base or (base.startswith(ROW_ITEM) and base.count("/") < 2):
            return None
        return _finish(ref, Resolved(_unesc(base.rsplit("/", 1)[-1]), base))
    path = base
    for part in rest:
        node = _get(node, part)
        if node is _MISSING:
            return None
        path += "/" + _esc(part)
    return _finish(ref, Resolved(node, path))


def _finish(ref: Ref, res: Resolved) -> Resolved | None:
    """A read value after the reference's pattern and value map."""
    value, path = res.value, res.pointer
    if value is None:
        return None
    if ref.pattern is not None:
        try:
            match = re.search(ref.pattern, str(value))
        except re.error:
            match = None
        if match is None:
            return Resolved(_NOMATCH, path)
        try:
            value = match.group(ref.group)
        except IndexError:
            return Resolved(_NOMATCH, path)
        if value is None:
            return None
        value = value.strip()
    if ref.map is not None:
        key = str(value).strip()
        if key in ref.map:
            value = ref.map[key]
        elif ref.default is not None:
            value = ref.default
    return Resolved(value, path)


def _scalar(r: Resolved | None) -> Any:
    return None if r is None or r.value is _NOMATCH else r.value


def _text(r: Resolved | None) -> str | None:
    v = _scalar(r)
    return None if v is None else str(v)


def _num(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(str(v))
    except ValueError:
        return None


def _cell_number(v: Any) -> Any:
    """A CSV cell that is a plain decimal number, as a number; anything else unchanged."""
    if isinstance(v, str) and _NUMBER_CELL.fullmatch(v.strip()):
        t = v.strip()
        return int(t) if _INTEGER_CELL.fullmatch(t) else float(t)
    return v


def _ts(v: Any) -> datetime | None:
    if v is None or isinstance(v, datetime):
        return v
    try:
        return datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except ValueError:
        return None


def _time_key(step: Step) -> tuple[float, float]:
    """Order of steps without an index: numeric time, then the date-time (naive ones read as UTC,
    so aware and naive date-times never meet in a comparison)."""
    ts = step.timestamp
    when = (ts if ts.tzinfo else ts.replace(tzinfo=UTC)).timestamp() if ts is not None else -math.inf
    return (step.t if step.t is not None else 0.0, when)


def _index(v: Any) -> int | None:
    n = _num(v)
    return int(n) if n is not None and math.isfinite(n) else None


def _valid_value(v: Any) -> bool:
    """Observation values the trace model holds: scalars and flat numeric lists."""
    if isinstance(v, dict):
        return False
    if isinstance(v, list):
        return all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v)
    return True


@dataclass
class _Record:
    id: str
    data: dict[str, Any]
    row: int  # index in the records table
    joined: list[tuple[str, int, list[str]]] = field(default_factory=list)  # (table, row, keys merged in)
    own: frozenset[str] = frozenset()  # the record row's own fields (the rest came from joins)


class _Context:
    """Shared state for one execution: the bundle, the plan, sources and findings."""

    def __init__(self, bundle: LoadedBundle, plan: ReadingPlan) -> None:
        self.bundle, self.plan = bundle, plan
        self.findings: list[Finding] = []
        self.counts: Counter[str] = Counter()
        self.sources: dict[str, Source] = {}
        self.mismatched: set[tuple[str | None, str]] = set()
        spec = next((t for t in bundle.manifest.tables if t.id == plan.records.table), None)
        if spec is None or plan.records.table not in bundle.tables:
            raise PlanError(f"there is no table {plan.records.table!r}; the tables are {sorted(bundle.tables)}")
        self.per_record = spec.resolved_format() not in ("csv", "xlsx")
        self.table_source_id = f"table:{plan.records.table}"
        if not self.per_record:
            self.sources[self.table_source_id] = bundle.table_source(plan.records.table)
        self.csv = {t.id for t in bundle.manifest.tables if t.resolved_format() == "csv"}
        self._rows: dict[tuple[str, str], dict[str, list[int]]] = {}
        self.row_episodes: dict[str, dict[int, set[str]]] = defaultdict(lambda: defaultdict(set))  # rule table -> row -> episodes
        for kind in FACT_KINDS:
            for n, rule in enumerate(getattr(plan, kind)):
                if rule.table is not None and rule.table not in bundle.tables:
                    raise PlanError(f"{kind}[{n}]: there is no table {rule.table!r}; the tables are {sorted(bundle.tables)}")

    def rows_for(self, table: str, on: str, record: dict[str, Any]) -> list[int]:
        """Rows of ``table`` whose ``on`` column equals the record's ``on`` field (compared as text)."""
        index = self._rows.get((table, on))
        if index is None:
            index = defaultdict(list)
            for i, row in enumerate(self.bundle.tables[table]):
                k = row.get(on)
                if k is not None:
                    index[str(k).strip()].append(i)
            self._rows[(table, on)] = index
        k = record.get(on)
        return index.get(str(k).strip(), []) if k is not None else []

    def table_source(self, table: str) -> str:
        sid = f"table:{table}"
        if sid not in self.sources:
            self.sources[sid] = self.bundle.table_source(table)
        return sid

    def number(self, value: Any, path: str | None, rec: _Record) -> Any:
        """A value read from a CSV table, as a number when it is one (CSV stores every cell as text)."""
        if not isinstance(value, str) or path is None:
            return value
        if self.table_of(path, rec) in self.csv:
            converted = _cell_number(value)
            if converted is not value:
                self.counts["csv-number-cells"] += 1
            return converted
        return value

    def table_of(self, path: str, rec: _Record) -> str | None:
        """The table a value at ``path`` was read from: a rule's own table, a joined table or the records table."""
        if path.startswith(ROW_ITEM):
            return path[1:].split("/", 1)[0]
        parts = _parts(path)
        column = parts[0] if parts else None
        if column is not None and column not in rec.own:
            for table, _, keys in rec.joined:
                if column in keys:
                    return table
        return self.plan.records.table

    def finding(self, severity: Severity, code: str, message: str, episode: str | None = None) -> None:
        self.findings.append(Finding(severity=severity, code=code, message=message, episode_id=episode))

    def mismatch(self, pointer: str | None, record: str, episode: str) -> None:
        """A value that does not match its reference's pattern: an error (the plan and the data
        disagree), reported once per field and record, so no fact is dropped silently."""
        if (pointer, record) not in self.mismatched:
            self.mismatched.add((pointer, record))
            self.finding(Severity.ERROR, "pattern-mismatch", f"{pointer} of record {record!r} does not match the plan's pattern", episode)

    def source_for(self, rec: _Record) -> str:
        if not self.per_record:
            return self.table_source_id
        sid = f"record:{rec.id}"
        if sid not in self.sources:
            origins = [self.bundle.row_origin(self.plan.records.table, rec.row)]
            origins += [self.bundle.row_origin(t, i, keys) for t, i, keys in rec.joined]
            self.sources[sid] = Source(
                id=sid, media_type="application/json", data=rec.data, license=self.bundle.manifest.license, origins=origins
            )
        return sid

    def pointer(self, source_id: str, path: str | None, rec: _Record) -> Pointer | None:
        if path is None:
            return None
        if path.startswith(ROW_ITEM):  # a row of a rule's own table, cited in that table
            table, _, rest = path[1:].partition("/")
            row, _, inner = rest.partition("/")
            parts = _parts(inner)
            return Pointer(source_id=self.table_source(table), kind="table_cell", row=int(row), column=parts[0] if parts else None)
        if self.per_record:
            return Pointer(source_id=source_id, kind="json_pointer", path=path or "/")
        column = _parts(path)[0] if _parts(path) else None
        if column is not None and column not in rec.own:  # a joined table's column: cite that table's row
            for table, row, keys in rec.joined:
                if column in keys:
                    return Pointer(source_id=self.table_source(table), kind="table_cell", row=row, column=column)
        return Pointer(source_id=source_id, kind="table_cell", row=rec.row, column=column)


def _records(ctx: _Context) -> list[_Record]:
    plan, tables = ctx.plan, ctx.bundle.tables
    by_key: dict[str, dict[Any, tuple[int, dict]]] = {}
    for j in plan.records.join:
        if j.table not in tables:
            raise PlanError(f"join: there is no table {j.table!r}; the tables are {sorted(tables)}")
        index: dict[Any, tuple[int, dict]] = {}
        many: dict[Any, int] = defaultdict(int)
        for i, row in enumerate(tables[j.table]):
            k = row.get(j.on)
            if k in index:
                if {f: v for f, v in row.items() if f != j.on} != {f: v for f, v in index[k][1].items() if f != j.on}:
                    many[k] += 1
            else:
                index[k] = (i, row)
        by_key[j.table] = index
        if many:
            example = next(iter(many))
            ctx.finding(
                Severity.ERROR,
                "join-many",
                f"the join adds one row of {j.table} to each record, but {len(many)} {j.on} values have several different rows "
                f"there (e.g. {j.on} = {example!r} has {many[example] + 1}); the others would be lost. To read every row, let the "
                f'rules that read {j.table} name it themselves ("table": {json.dumps(j.table)}, "on": {json.dumps(j.on)}) instead of joining it',
            )
    out: list[_Record] = []
    seen: set[str] = set()
    id_ref = Ref(path=plan.records.id) if plan.records.id.strip() else None
    rows = tables[plan.records.table]
    unread_ids = 0
    for i, row in enumerate(rows):
        raw = _scalar(resolve(id_ref, [("", row)], row)) if id_ref is not None else None
        if id_ref is not None and raw is None:
            unread_ids += 1
        rid = str(raw) if raw is not None else f"row-{i}"
        if rid in seen:
            ctx.finding(Severity.ERROR, "duplicate-record", f"record id {rid!r} appears twice; the later one was not read")
            continue
        seen.add(rid)
        rec = _Record(rid, dict(row), i, own=frozenset(row))
        for j in plan.records.join:
            hit = by_key[j.table].get(row.get(j.on))
            if hit is None:
                ctx.finding(Severity.ERROR, "join-missing", f"no {j.table} row has {j.on} = {row.get(j.on)!r} (record {rid!r})")
                continue
            keys = [k for k in hit[1] if k != j.on]
            for k in keys:
                rec.data.setdefault(k, hit[1][k])
            rec.joined.append((j.table, hit[0], keys))
        out.append(rec)
    if unread_ids:
        severity = Severity.ERROR if unread_ids == len(rows) else Severity.WARNING
        ctx.finding(severity, "record-id-unread", f"the record id `{plan.records.id}` is missing in {unread_ids} of {len(rows)} rows; "
                    "those records are numbered by row instead")
    return out


def execute(
    bundle: LoadedBundle, plan: ReadingPlan, dataset_id: str | None = None, max_episodes: int | None = None
) -> TraceDataset:
    """Read the bundle as the plan says. Raises PlanError only when a named table is missing.

    ``max_episodes`` reads an evenly spread sample of whole episodes (for quick dry runs while
    exploring); the final check always reads everything."""
    ctx = _Context(bundle, plan)
    records = _records(ctx)

    variant_of = _variants(ctx)
    groups = _groups(plan, records, variant_of)

    episodes: list[Episode] = []
    episode_of: dict[str, str] = {m.id: key for key, members in groups.items() for m in members}
    chosen = list(groups.items())
    if max_episodes is not None and len(chosen) > max_episodes:
        step = len(chosen) / max_episodes
        picked = {int(i * step) for i in range(max_episodes)}
        keep = {k for i, (k, _) in enumerate(chosen) if i in picked}
        # a sampled variant keeps its base episode, so the link can be checked
        keep |= {episode_of[variant_of[k][0]] for k in list(keep) if k in variant_of and variant_of[k][0] in episode_of}
        chosen = [(k, m) for k, m in chosen if k in keep]
        ctx.finding(Severity.INFO, "sampled", f"read {len(chosen)} of {len(groups)} episodes (a dry run)")
    for key, members in chosen:
        if ctx.per_record:  # the fullest record first: its pointers are kept when facts repeat
            members.sort(key=lambda m: -len(json.dumps(m.data, default=str)))
        episodes.append(_episode(ctx, key, members))
    for ep in episodes:
        if ep.id in variant_of:
            base, omitted = variant_of[ep.id]
            if base in episode_of:
                ep.variant_of = VariantLink(of_episode_id=episode_of[base], omitted_intervention_id=omitted)
            else:
                ctx.finding(Severity.ERROR, "bad-variant", f"the base record {base!r} of variant {ep.id!r} was not read", ep.id)

    used = {s for ep in episodes for s in ep.source_ids}
    if plan.episodes.document is not None:
        for doc in bundle.documents.values():
            if doc.id in used:
                ctx.sources[doc.id] = bundle.document_source(doc)
        for doc_id in sorted(set(bundle.documents) - used) if len(chosen) == len(groups) else []:
            ctx.finding(Severity.WARNING, "unused-document", f"document {doc_id!r} belongs to no episode")
    if len(chosen) == len(groups):
        _rule_table_coverage(ctx)
    _observed_whole(ctx, episodes)
    for code, n in sorted(ctx.counts.items()):
        ctx.finding(Severity.INFO, code, f"{n} time(s)")
    return TraceDataset(
        dataset_id=dataset_id or bundle.manifest.dataset_id,
        domain=bundle.manifest.domain,
        adapter=ADAPTER_NAME,
        vocabulary={},
        sources=ctx.sources,
        episodes=episodes,
        findings=ctx.findings,
    )


def _observed_whole(ctx: _Context, episodes: list[Episode]) -> None:
    """Steps marked ``observed`` make their last step the declared cutoff. When that is the last step
    of every episode, nothing lies after it: no question about what comes next can be asked."""
    if not any(r.observed for r in ctx.plan.steps):
        return
    cut = [e for e in episodes if e.declared_cutoff_step_id is not None]
    whole = [e for e in cut if e.steps and e.declared_cutoff_step_id == e.steps[-1].id]
    if cut and len(whole) == len(cut):
        ctx.finding(
            Severity.WARNING,
            "observed-whole-record",
            f"the plan marks steps as observed, and in all {len(whole)} episodes with such steps the last observed step is the "
            "episode's last step, so nothing lies after the cutoff and no predictive or counterfactual question is possible. "
            "Mark steps observed only when the source itself sets an input window apart from later steps",
        )


def _rule_table_coverage(ctx: _Context) -> None:
    """A rule table's rows that no record owns would be dropped without a word; rows two episodes
    share would be read into both. Both are said."""
    for table in sorted({r.table for kind in FACT_KINDS for r in getattr(ctx.plan, kind) if r.table}):
        rows = ctx.bundle.tables[table]
        owners = ctx.row_episodes.get(table, {})
        unowned = [i for i in range(len(rows)) if i not in owners]
        if unowned:
            ctx.finding(
                Severity.WARNING,
                "unmatched-rows",
                f"{len(unowned)} of {len(rows)} rows of {table} share no `on` value with any record, so they are not read "
                f"(e.g. row {unowned[0] + 1})",
            )
        shared = [i for i, eps in owners.items() if len(eps) > 1]
        if shared:
            ctx.finding(
                Severity.WARNING,
                "shared-rows",
                f"{len(shared)} rows of {table} belong to more than one episode and were read into each (e.g. row {shared[0] + 1})",
            )


def _variants(ctx: _Context) -> dict[str, tuple[str, str]]:
    """Alternative record id -> (base record id, omitted event id), from the plan's variants table."""
    plan, bundle = ctx.plan, ctx.bundle
    out: dict[str, tuple[str, str]] = {}
    if plan.variants:
        table = bundle.tables.get(plan.variants.table)
        if table is None:
            raise PlanError(f"variants: there is no table {plan.variants.table!r}; the tables are {sorted(bundle.tables)}")
        v = plan.variants
        for row in table:
            alt, base, omitted = row.get(v.alternative), row.get(v.of), row.get(v.omitted)
            if alt is not None and base is not None and omitted is not None:
                out[str(alt)] = (str(base), v.omitted_prefix + str(omitted))
            else:
                ctx.finding(Severity.WARNING, "bad-variant-row", f"a {v.table} row lacks {v.alternative}, {v.of} or {v.omitted}")
    return out


def _groups(plan: ReadingPlan, records: list[_Record], variant_of: dict[str, tuple[str, str]]) -> dict[str, list[_Record]]:
    """Episode key -> its records: records sharing the plan's key; an alternative is its own episode."""
    groups: dict[str, list[_Record]] = defaultdict(list)
    for rec in records:
        key = rec.id
        if plan.episodes.key is not None and rec.id not in variant_of:
            k = _scalar(resolve(plan.episodes.key, [("", rec.data)], rec.data))
            key = str(k) if k is not None else rec.id
        groups[key].append(rec)
    return groups


def group_members(bundle: LoadedBundle, plan: ReadingPlan) -> dict[str, list[tuple[str, int]]]:
    """Episode key -> its records as (record id, row in the records table), grouped exactly as
    ``execute`` groups them (no facts are read)."""
    ctx = _Context(bundle, plan)
    groups = _groups(plan, _records(ctx), _variants(ctx))
    return {k: [(r.id, r.row) for r in v] for k, v in groups.items()}


def group_sizes(bundle: LoadedBundle, plan: ReadingPlan) -> dict[str, int]:
    """Records per episode, grouped exactly as ``execute`` groups them (no facts are read)."""
    return {k: len(v) for k, v in group_members(bundle, plan).items()}


def _content(fact: Any) -> dict:
    return fact.model_dump(exclude={"origin", "evidence"})


def _episode(ctx: _Context, key: str, members: list[_Record]) -> Episode:
    plan, E = ctx.plan, ctx.plan.episodes
    cite = plan.effective_cite
    facts: dict[str, dict[str, Any]] = {k: {} for k in FACT_KINDS if k != "relations"}
    relations: dict[tuple[str, str, str], Relation] = {}
    source_ids: list[str] = []
    splits: set[str] = set()
    observed: list[str] = []
    documents: list[str] = []
    context: dict[str, str] = {}

    first_from: dict[tuple[str, str], str] = {}  # (kind, fact id) -> the record it was first read from

    def put(kind: str, obj: Any) -> None:
        prev = facts[kind].get(obj.id)
        if prev is None:
            facts[kind][obj.id] = obj
            first_from[(kind, obj.id)] = rec.id
        elif _content(prev) != _content(obj) and first_from[(kind, obj.id)] == rec.id:
            # one record, read twice with different content: two rules (or two lists) disagree
            ctx.finding(
                Severity.ERROR,
                "duplicate-fact",
                f"{kind[:-1]} {obj.id!r} is read twice from record {rec.id!r} with different content: two {kind} rules "
                "(or two lists one rule reads) give the same id. Read it once, or make the rules agree.",
                key,
            )
        elif _content(prev) != _content(obj):
            ctx.finding(
                Severity.ERROR,
                "merge-conflict",
                f"{kind[:-1]} {obj.id!r} differs between records {first_from[(kind, obj.id)]!r} and {rec.id!r}, which the "
                "grouping key puts in one episode. If one of them is a re-run of the other, declare it under `variants`; "
                "if they are different traces, group by another key or not at all.",
                key,
            )
        else:
            ctx.counts[f"merged-repeat-{kind}"] += 1

    rows_read: set[tuple[int, str, int]] = set()  # (rule, table, row): a row several records share is read once

    for rec in members:
        sid = ctx.source_for(rec)
        if sid not in source_ids:
            source_ids.append(sid)
        data = rec.data
        root: Chain = [("", data)]

        def cited(r: Resolved | None, path: str | None = None) -> dict:
            p = ctx.pointer(sid, path if path is not None else (r.pointer if r else None), rec)
            if p is None:
                return {}
            if p.source_id not in source_ids:  # a joined table or a rule's own table
                source_ids.append(p.source_id)
            return {"evidence": [p]} if cite == "evidence" else {"origin": p}

        def num(r: Resolved | None) -> Any:
            """The value read, as a number when it is a CSV cell holding one."""
            v = _scalar(r)
            return ctx.number(v, r.pointer, rec) if r is not None else v

        def items(rule: Any) -> Iterator[tuple[str, Chain, Callable[[Ref | None], Resolved | None]]]:
            if rule.table is None:
                for path, chain in iterate(data, rule.each):
                    yield path, chain, (lambda ref, c=chain: _checked(resolve(ref, c, data)))
                return
            rows = ctx.bundle.tables[rule.table]
            for i in ctx.rows_for(rule.table, rule.on, data):
                if (id(rule), rule.table, i) in rows_read:
                    continue
                rows_read.add((id(rule), rule.table, i))
                ctx.row_episodes[rule.table][i].add(key)
                prefix = f"{ROW_ITEM}{rule.table}/{i}"
                for path, chain in iterate(rows[i], rule.each):
                    # '../' from the row reaches the record; a path from the root ('/a') is the record's
                    c = root + [(prefix + p, n) for p, n in chain]
                    yield prefix + path, c, (lambda ref, c=c: _checked(resolve(ref, c, data)))

        def _checked(res: Resolved | None) -> Resolved | None:
            if res is not None and res.value is _NOMATCH:
                ctx.mismatch(res.pointer, rec.id, key)
            return res

        if E.split is not None and (s := _scalar(_checked(resolve(E.split, root, data)))) is not None:
            splits.add(str(s))
        if E.document is not None and (d := _scalar(_checked(resolve(E.document, root, data)))) is not None:
            documents.append(str(d))
        for name, ref in E.context.items():
            v = _scalar(_checked(resolve(ref, root, data)))
            if isinstance(v, str) and v.strip():
                context.setdefault(name, v)

        for rule in plan.entities:
            for _, _, r in items(rule):
                eid, kind = _text(r(rule.id)), _text(r(rule.kind))
                if eid is None or kind is None:
                    ctx.counts["entity-missing-field"] += 1
                    continue
                put("entities", Entity(id=eid, kind=kind, name=_text(r(rule.name))))

        for rule in plan.steps:
            for _, _, r in items(rule):
                sid_ = _text(r(rule.id))
                if sid_ is None:
                    ctx.counts["step-missing-id"] += 1
                    continue
                idx = _index(_scalar(r(rule.index)))
                ts = _ts(_scalar(r(rule.timestamp)))
                if rule.timestamp is not None and ts is None and _scalar(r(rule.timestamp)) is not None:
                    ctx.counts["step-unreadable-timestamp"] += 1
                step = Step(id=sid_, index=idx if idx is not None else -1, t=_num(_scalar(r(rule.t))), timestamp=ts)
                put("steps", step)
                if rule.observed:
                    observed.append(step.id)

        for rule in plan.observations:
            whole = rule.each == ""  # the rule reads the record (or a row) itself, not its list items
            for path, _, r in items(rule):
                ent, qty, val = _text(r(rule.entity)), _text(r(rule.quantity)), r(rule.value)
                if ent is None or qty is None or _scalar(val) is None:
                    ctx.counts["observation-missing-field"] += 1
                    continue
                value = num(val)
                if not _valid_value(value):
                    ctx.counts["observation-unsupported-value"] += 1
                    continue
                step = _text(r(rule.step))
                if whole:  # named by what it is, so value columns of one row, or one reading per line, never collide
                    oid = f"{ent}|{qty}" + (f"|{step}" if step is not None else "")
                else:
                    oid = path if (ctx.per_record or path.startswith(ROW_ITEM)) else f"row-{rec.row}{path}"
                put("observations", Observation(
                    id=oid, entity_id=ent, quantity=qty, value=value,
                    unit=_text(r(rule.unit)), frame=_text(r(rule.frame)), step_id=step,
                    **cited(val),
                ))

        for rule in plan.events:
            for path, chain, r in items(rule):
                ty = r(rule.type)
                if ty is not None and ty.value is _NOMATCH:
                    continue  # reported as a pattern mismatch
                if _scalar(ty) is None:
                    ctx.counts["event-missing-type"] += 1
                    continue
                eid = _text(r(rule.id)) if rule.id is not None else (path if (rule.each or rule.table) else str(ty.value))
                if eid is None:
                    ctx.counts["event-missing-id"] += 1
                    continue
                role_value = _text(r(rule.role)) if rule.role is not None else EventRole.OCCURRENCE.value
                try:
                    role = EventRole(role_value)
                except ValueError:
                    role = EventRole.OCCURRENCE
                    ctx.counts["event-unknown-role"] += 1
                params = _parameters(rule.parameters, chain, data, lambda v, ptr: ctx.number(v, ptr, rec))
                ents = sorted({x for x in (_text(r(ref)) for ref in rule.entities) if x is not None})
                if not ents:
                    ents = sorted({p.entity_id for p in params if p.entity_id})
                # where the event was read: its list item, else the field that gave its type, id or label
                # (a constant type is scaffolding, so the id's cell is the event's source)
                read_at = [x.pointer for x in (ty, r(rule.id), r(rule.label)) if x is not None and x.pointer is not None]
                at = path if (rule.each and ctx.per_record and not rule.table) else (read_at[0] if read_at else (path or None))
                put("events", Event(
                    id=rule.id_prefix + eid, type=str(ty.value), label=_text(r(rule.label)), role=role, entity_ids=ents,
                    step_id=_text(r(rule.step)), end_step_id=_text(r(rule.end_step)),
                    t_start=_num(_scalar(r(rule.t_start))), t_end=_num(_scalar(r(rule.t_end))),  # _num reads a CSV cell's text
                    parameters=params, scheduled=rule.scheduled,
                    **cited(None, at),
                ))

        for rule in plan.relations:
            meanings = {k.strip().casefold(): v for k, v in rule.meaning.items()}
            for path, _, r in items(rule):
                a, b, lab = r(rule.source), r(rule.target), r(rule.label)
                if _scalar(a) is None or _scalar(b) is None:
                    ctx.counts["relation-missing-end"] += 1
                    continue
                if _scalar(lab) is None:
                    ctx.finding(Severity.WARNING, "unlabeled-pair", f"{lab.pointer if lab else path or 'a record'}: the pair has no label", key)
                    continue
                label = str(lab.value).strip()
                meaning = meanings.get(label.casefold())
                if meaning is None:
                    ctx.finding(Severity.ERROR, "unknown-relation", f"the label {label!r} has no meaning in the plan; say what it means at Gate 1", key)
                    continue
                k3 = (rule.id_prefix + str(a.value), rule.id_prefix + str(b.value), meaning.value)
                if k3 in relations:
                    ctx.counts["merged-repeat-relations"] += 1
                    continue
                relations[k3] = Relation(source_id=k3[0], target_id=k3[1], relation=meaning, label=label, **cited(lab))

        for rule in plan.outcomes:
            for path, _, r in items(rule):
                name, value = _text(r(rule.name)), r(rule.value)
                if name is None or _scalar(value) is None:
                    ctx.counts["outcome-missing-field"] += 1
                    continue
                put("outcomes", Outcome(id=path or name, name=name, value=num(value), step_id=_text(r(rule.step)), **cited(value)))

    if len(splits) > 1:
        ctx.finding(Severity.ERROR, "mixed-split", f"the records of this episode disagree on the split: {sorted(splits)}", key)
    _duplicate_readings(ctx, key, list(facts["observations"].values()))
    for d in dict.fromkeys(documents):
        if d in ctx.bundle.documents:
            source_ids.append(d)
        else:
            ctx.finding(Severity.ERROR, "missing-document", f"there is no document {d!r}", key)
    steps = sorted(facts["steps"].values(), key=lambda s: (s.index, s.t if s.t is not None else 0.0))
    if any(s.index < 0 for s in steps):  # no index given: time order
        steps = sorted(steps, key=_time_key)
        steps = [s.model_copy(update={"index": i}) for i, s in enumerate(steps)]
    cutoff = None
    if observed:
        last = [s.id for s in steps if s.id in set(observed)]
        cutoff = last[-1] if last else None
    return Episode(
        id=key,
        time_model=E.time_model,
        time_unit=E.time_unit,
        split=next(iter(splits)) if len(splits) == 1 else None,
        source_ids=source_ids,
        entities=list(facts["entities"].values()),
        steps=steps,
        observations=list(facts["observations"].values()),
        events=list(facts["events"].values()),
        relations=list(relations.values()),
        outcomes=list(facts["outcomes"].values()),
        declared_cutoff_step_id=cutoff,
        metadata={"context": context} if context else {},
    )


def _duplicate_readings(ctx: _Context, key: str, observations: list[Observation]) -> None:
    """Two readings of one series (entity, quantity) at one step with different values: a question
    about that series cannot tell them apart, so it is flagged (and the item builders skip it)."""
    values: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for o in observations:
        if o.step_id is not None:
            values[(o.step_id, o.entity_id, o.quantity)].add(json.dumps(o.value, sort_keys=True, default=str))
    clashes = [k for k, v in values.items() if len(v) > 1]
    if clashes:
        step, entity, quantity = clashes[0]
        ctx.finding(
            Severity.WARNING,
            "duplicate-reading",
            f"{len(clashes)} steps hold two or more different readings of one series (e.g. {entity} {quantity} at step {step}), "
            "so questions skip them. If they belong to different things (two sensors kept under their names), give each its "
            "own entity, for example with an `@key` reference; if they are different quantities, name them apart",
            key,
        )


def _parameters(rules: list[ParamRule], chain: Chain, record: Any, number: Callable[[Any, str | None], Any] = lambda v, p: v) -> list[Quantity]:
    out: list[Quantity] = []
    item = chain[-1][1]
    for pr in rules:
        sub = "" if pr.each.strip() in (".", "") else pr.each
        for _, sub_chain in iterate(item, sub):
            # the parameter's chain continues the event's: '../' from a parameter reaches the event item
            c = chain + [(chain[-1][0] + p, n) for p, n in sub_chain[1:]]
            read = resolve(pr.value, c, record)
            name, value = _text(resolve(pr.name, c, record)), _scalar(read)
            value = number(value, read.pointer if read is not None else None)
            if name is None or value is None or not _valid_value(value):
                continue
            out.append(Quantity(
                name=name, value=value, unit=_text(resolve(pr.unit, c, record)),
                frame=_text(resolve(pr.frame, c, record)), entity_id=_text(resolve(pr.entity, c, record)),
            ))
    return out


# ----------------------------------------------------------------------------- what the plan leaves unread

def _climb(base: list[str]) -> list[str]:
    """``../`` from an item: the enclosing wildcard item."""
    base = list(base)
    while base and base[-1] != "*":
        base.pop()
    if base:
        base.pop()
    while base and base[-1] != "*":
        base.pop()
    return base


def plan_paths(plan: ReadingPlan) -> set[str]:
    """Absolute field paths (``*`` for list items) the plan reads in the records (and joined tables)."""
    return _paths(plan)[""]


def table_paths(plan: ReadingPlan) -> dict[str, set[str]]:
    """Field paths the plan reads in each table a rule names itself (``table`` + ``on``), by table."""
    return {t: v for t, v in _paths(plan).items() if t}


def _paths(plan: ReadingPlan) -> dict[str, set[str]]:
    """Paths read, by table: "" for the records (and joined tables), else a rule's own table."""
    tables: dict[str, set[str]] = defaultdict(set)
    out = tables[""]

    def add(each: str, ref: Ref | None, table: str | None = None) -> None:
        if ref is None or ref.path is None:
            return
        p = ref.path.strip()
        if p.startswith("/"):  # from the record root
            out.add("/" + "/".join(_parts(p)))
            return
        base = _parts(each)
        climbs = 0
        while p.startswith("../"):
            p, base, climbs = p[3:], _climb(base), climbs + 1
        parts = _parts(p)
        if parts and parts[-1] == "@key":  # names a key, reads no field
            return
        if table is not None and climbs > each.count("*"):  # climbed out of the row: the record's field
            out.add("/" + "/".join(parts))
            return
        (tables[table] if table is not None else out).add("/" + "/".join(base + parts))

    E = plan.episodes
    for ref in (E.key, E.split, E.document, *E.context.values()):
        add("", ref)
    for kind in FACT_KINDS:
        for rule in getattr(plan, kind):
            t = rule.table
            for _, value in rule:
                if isinstance(value, Ref):
                    add(rule.each, value, t)
                elif isinstance(value, list):
                    for v in value:
                        if isinstance(v, Ref):
                            add(rule.each, v, t)
                        elif isinstance(v, ParamRule):
                            sub = rule.each.rstrip("/") + ("" if v.each.strip() in (".", "") else "/" + v.each.strip("/"))
                            for _, pv in v:
                                if isinstance(pv, Ref):
                                    add(sub, pv, t)
            if rule.each:
                (tables[t] if t else out).add("/" + "/".join(_parts(rule.each)))
            if t:  # the key both tables share is read on both sides
                tables[t].add("/" + rule.on)
                out.add("/" + rule.on)
    if plan.records.id:
        out.add("/" + plan.records.id.strip().lstrip("/"))
    for j in plan.records.join:
        out.add("/" + j.on)
    for path in plan.ignored:
        table, sep, rest = path.partition(":")
        if sep and table in tables and table:  # "TABLE:/path" ignores a field of a rule's own table
            tables[table].add("/" + "/".join(_parts(rest)))
        else:
            out.add("/" + "/".join(_parts(path)))
    return tables


def leaf_paths(value: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    """(path with ``*`` for list positions, value) for every leaf of a record."""
    if isinstance(value, dict) and value:
        for k, v in value.items():
            yield from leaf_paths(v, f"{path}/{_esc(k)}")
    elif isinstance(value, list) and value and not all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value):
        for v in value:
            yield from leaf_paths(v, f"{path}/*")
    else:
        yield path or "/", value


def _record_rows(bundle: LoadedBundle, plan: ReadingPlan, sample: int) -> list[dict]:
    tables = [plan.records.table, *(j.table for j in plan.records.join)]
    return [r for t in tables for r in bundle.tables.get(t, [])[:sample]]


def unread_fields(bundle: LoadedBundle, plan: ReadingPlan, sample: int = 200) -> list[str]:
    """Field paths of the records (and joined tables) that the plan neither reads nor ignores,
    shortened to the shortest unread prefix; then those of each table a rule names itself, as
    ``TABLE:/path`` (which is also how ``ignored`` names them)."""
    read = plan_paths(plan)
    if plan.variants:
        read |= {"/" + plan.variants.alternative, "/" + plan.variants.of, "/" + plan.variants.omitted}
    out = _unread(_record_rows(bundle, plan, sample), read)
    for table, paths in sorted(table_paths(plan).items()):
        out += [f"{table}:{p}" for p in _unread(bundle.tables.get(table, [])[:sample], paths)]
    return out


def _unread(rows: list[dict], read: set[str]) -> list[str]:
    def covered(p: str) -> bool:
        return any(p == q or p.startswith(q + "/") or q.startswith(p + "/") for q in read)

    leaves = sorted({p for r in rows for p, v in leaf_paths(r) if v is not None and p != "/"})
    out: list[str] = []
    for p in leaves:
        if covered(p):
            continue
        parts = p.strip("/").split("/")
        # report the highest prefix no plan path touches
        for n in range(1, len(parts) + 1):
            prefix = "/" + "/".join(parts[:n])
            if not any(q == prefix or q.startswith(prefix + "/") for q in read):
                p = prefix
                break
        if p not in out:
            out.append(p)
    return out


def joined_rows(bundle: LoadedBundle, plan: ReadingPlan, sample: int | None = None) -> list[dict]:
    """The records table's rows with the plan's joined tables merged in, as the reader sees them."""
    data = []
    by_key: dict[str, dict] = {}
    for j in plan.records.join:
        index: dict = {}
        for r in bundle.tables.get(j.table, []):
            index.setdefault(r.get(j.on), r)
        by_key[j.table] = index
    for row in bundle.tables.get(plan.records.table, [])[:sample]:
        rec = dict(row)
        for j in plan.records.join:
            for k, v in (by_key[j.table].get(row.get(j.on)) or {}).items():
                rec.setdefault(k, v)
        data.append(rec)
    return data


def dead_paths(bundle: LoadedBundle, plan: ReadingPlan, sample: int = 200) -> list[str]:
    """Rules whose ``each`` selects nothing in the first ``sample`` records (joined fields included)."""
    data = joined_rows(bundle, plan, sample)
    out = []
    for kind in FACT_KINDS:
        for n, rule in enumerate(getattr(plan, kind)):
            if rule.table:
                rows = bundle.tables.get(rule.table, [])
                keys = {str(r.get(rule.on)).strip() for r in data if r.get(rule.on) is not None}
                owned = [r for r in rows if r.get(rule.on) is not None and str(r.get(rule.on)).strip() in keys]
                if not owned:
                    out.append(f"{kind}[{n}]: no row of {rule.table} has an `{rule.on}` value the records have")
                elif rule.each and not any(True for r in owned[:sample] for _ in iterate(r, rule.each)):
                    out.append(f"{kind}[{n}]: each {rule.each!r} selects nothing in the rows of {rule.table}")
            elif rule.each and not any(True for r in data for _ in iterate(r, rule.each)):
                out.append(f"{kind}[{n}]: each {rule.each!r} selects nothing")
    return out


def summarize(dataset: TraceDataset) -> dict[str, int]:
    """Fact counts, for the agent's try_plan report and the Gate 1 card."""
    eps = dataset.episodes
    return {
        "episodes": len(eps),
        **{k: sum(len(getattr(e, k)) for e in eps) for k in FACT_KINDS},
        "variants": sum(1 for e in eps if e.variant_of),
        "with_cutoff": sum(1 for e in eps if e.declared_cutoff_step_id),
    }
