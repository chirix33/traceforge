"""The deterministic profile of a bundle: structure hints for the ingestion agent (design D4).

No LLM. Everything here is a candidate, never a decision:

* record-id candidates: fields unique per row;
* grouping candidates: fields that split rows into groups, with how many leaf fields two
  records sharing a value agree on, and whether they repeat identical list items ("in
  ``/input/states``, 100% of the shorter record's items appear unchanged in the other": a
  sign that both hold the same trace, seen to different lengths);
* time candidates: numbers that never decrease within each list, and ISO date-times;
* links between tables (a column whose values are another table's record ids: a join key or
  a variants table) and to documents.

Two things later stages use: ``flagged_lists`` (lists that look like a time series or like
items with ids; checker rule 6 refuses a plan that neither reads nor ignores one) and
``merge_suggestion`` (Gate 1's one-click "group same-trace records", Q4).
"""

from __future__ import annotations

import json
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterator

from traceforge.ingest.loader import LoadedBundle
from traceforge.ingest.plan import ReadingPlan, Ref
from traceforge.ingest.plan_reader import PlanError, execute, group_sizes, joined_rows, plan_paths, table_paths
from traceforge.trace.model import Severity

PROFILE_ROWS = 200  # rows profiled per table for field statistics
LIST_ITEMS = 50  # items per list looked at
SAME_TRACE = 0.5  # share of identical list items that marks two records as one trace


def kind_of(v: Any) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "bool"
    if isinstance(v, (int, float)):
        return "number"
    if isinstance(v, datetime):
        return "datetime"
    if isinstance(v, str):
        return "string"
    if isinstance(v, list):
        return "list"
    return "object"


def is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def looks_numeric(s: Any) -> bool:
    try:
        float(str(s))
        return True
    except ValueError:
        return False


def looks_iso(v: Any) -> bool:
    if isinstance(v, datetime):
        return True
    if not isinstance(v, str) or len(v) < 8 or looks_numeric(v):
        return False
    try:
        datetime.fromisoformat(v.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def _esc(k: Any) -> str:
    return str(k).replace("~", "~0").replace("/", "~1")


def flatten(node: Any, path: str = "") -> Iterator[tuple[str, Any]]:
    """(path with ``*`` for list items, value) for every leaf and container."""
    yield path or "/", node
    if isinstance(node, dict):
        for k, v in node.items():
            yield from flatten(v, f"{path}/{_esc(k)}")
    elif isinstance(node, list):
        for v in node[:LIST_ITEMS]:
            yield from flatten(v, f"{path}/*")


def with_parent(node: Any, path: str = "", parent: str = "", concrete: str = "") -> Iterator[tuple[tuple[str, str], Any]]:
    """((path with ``*``, concrete path of the innermost enclosing list), value) for every leaf."""
    if isinstance(node, dict):
        for k, v in node.items():
            yield from with_parent(v, f"{path}/{_esc(k)}", parent, f"{concrete}/{_esc(k)}")
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from with_parent(v, f"{path}/*", concrete, f"{concrete}/{i}")
    else:
        yield (path, parent), node


@dataclass
class FieldStats:
    types: Counter = field(default_factory=Counter)
    present: int = 0  # rows that have it
    values: Counter = field(default_factory=Counter)  # str(value) -> count, up to 200 distinct
    lengths: list[int] = field(default_factory=list)  # list lengths, for lists


@dataclass
class Grouping:
    path: str
    distinct: int
    sizes: dict[int, int]  # group size -> number of groups
    agreement: float | None  # mean share of leaf fields two records sharing the value agree on
    shared: float | None  # mean share of identical list items between such records
    shared_list: str | None  # the list that share was measured on
    few_values: bool  # so few values it is more likely a category or split
    value_length: float  # mean length of its values: ids are short, free text is long
    numeric: bool  # every value is a number (settings and measurements more often than keys)
    partition: frozenset = frozenset()  # the groups it makes, as sets of row positions (to find equivalent keys)

    @property
    def same_trace(self) -> bool:
        return self.shared is not None and self.shared >= SAME_TRACE


@dataclass
class TableProfile:
    id: str
    rows: int
    fields: dict[str, FieldStats]  # over the first PROFILE_ROWS rows
    id_candidates: list[str]
    groupings: list[Grouping]
    time_numeric: list[str]  # list item fields whose numbers never decrease within each list
    time_iso: list[str]
    id_values: dict[str, set[str]]  # id candidate -> its values (for link detection)


@dataclass
class Link:
    table: str
    column: str
    target: str  # a table id, or "documents"
    target_field: str | None
    hits: int
    distinct: int


@dataclass
class Profile:
    tables: dict[str, TableProfile]
    links: list[Link]
    document_links: list[Link]
    flagged: dict[str, dict[str, str]]  # table -> {list path: why it is flagged}


def _field_stats(rows: list[dict]) -> dict[str, FieldStats]:
    stats: dict[str, FieldStats] = defaultdict(FieldStats)
    for r in rows:
        seen: set[str] = set()
        for p, v in flatten(r):
            st = stats[p]
            st.types[kind_of(v)] += 1
            if p not in seen:
                st.present += 1
                seen.add(p)
            if isinstance(v, list):
                st.lengths.append(len(v))
            elif not isinstance(v, dict) and v is not None and len(st.values) <= 200:
                st.values[str(v)] += 1
    return dict(stats)


def shared_items(a: dict, b: dict) -> tuple[float, str] | None:
    """(share of the shorter list's items found unchanged in the other, list path) for the
    largest list of objects two records both have; None if they have none."""
    la = {p: v for p, v in flatten(a) if isinstance(v, list) and v and isinstance(v[0], dict) and "*" not in p}
    lb = {p: v for p, v in flatten(b) if isinstance(v, list) and v and isinstance(v[0], dict) and "*" not in p}
    common = [p for p in la if p in lb]
    if not common:
        return None
    p = max(common, key=lambda q: (min(len(la[q]), len(lb[q])), q))
    A = {json.dumps(x, sort_keys=True, default=str) for x in la[p]}
    B = {json.dumps(x, sort_keys=True, default=str) for x in lb[p]}
    return len(A & B) / min(len(A), len(B)), p


def _groupings(rows: list[dict], scalars: dict[str, list[str]]) -> list[Grouping]:
    out = []
    n = len(rows)
    for p, vs in scalars.items():
        d = len(set(vs))
        if not (1 < d < n and len(vs) == n):
            continue
        by: dict[str, list[dict]] = defaultdict(list)
        positions: dict[str, list[int]] = defaultdict(list)
        for i, (r, v) in enumerate(zip(rows, vs)):
            by[v].append(r)
            positions[v].append(i)
        agree, shared = [], []
        for rs in list(by.values())[:20]:
            if len(rs) < 2:
                continue
            a, b = dict(flatten(rs[0])), dict(flatten(rs[1]))
            leaves = [k for k in a if not isinstance(a[k], (dict, list))]
            if leaves:
                agree.append(sum(1 for k in leaves if b.get(k) == a[k]) / len(leaves))
            for i in range(1, min(len(rs), 6)):  # several pairs per group, not only the first two
                s = shared_items(rs[0], rs[i])
                if s is not None:
                    shared.append(s)
        out.append(Grouping(
            path=p,
            distinct=d,
            sizes=dict(sorted(Counter(Counter(vs).values()).items())),
            agreement=round(statistics.mean(agree), 2) if agree else None,
            shared=round(statistics.mean(x[0] for x in shared), 2) if shared else None,
            shared_list=shared[0][1] if shared else None,
            few_values=d <= max(3, int(n**0.5 / 2)),
            value_length=round(statistics.mean(len(v) for v in vs), 1),
            numeric=all(looks_numeric(v) for v in vs),
            partition=frozenset(frozenset(ix) for ix in positions.values()),
        ))
    out.sort(key=lambda g: (-(g.shared or 0), not (g.agreement or 0) >= 0.8, -g.distinct, g.numeric, g.value_length, g.path))
    return out


def _time_candidates(rows: list[dict]) -> list[str]:
    seqs: dict[str, dict[tuple, list[float]]] = defaultdict(lambda: defaultdict(list))
    for ri, r in enumerate(rows):
        for (p, parent), v in with_parent(r):
            if is_number(v) and "*" in p:
                seqs[p][(ri, parent)].append(float(v))
    out = []
    for p, lists in seqs.items():
        multi = [q for q in lists.values() if len(q) > 2]
        if multi and all(all(b >= a for a, b in zip(q, q[1:])) for q in multi) and any(q[-1] > q[0] for q in multi):
            out.append(p)
    return sorted(out)


def _scalars(rows: list[dict]) -> dict[str, list[str]]:
    scalars: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        for p, v in flatten(r):
            if "*" not in p and p != "/" and not isinstance(v, (dict, list)) and v is not None:
                scalars[p].append(str(v))
    return scalars


def profile_table(table_id: str, rows: list[dict]) -> TableProfile:
    scalars = _scalars(rows)
    unique = [p for p, vs in scalars.items() if len(vs) == len(rows) and len(set(vs)) == len(rows)]
    head = rows[:PROFILE_ROWS]
    return TableProfile(
        id=table_id,
        rows=len(rows),
        fields=_field_stats(head),
        id_candidates=unique,
        groupings=_groupings(rows, scalars),
        time_numeric=_time_candidates(head),
        time_iso=[p for p, vs in scalars.items() if vs and looks_iso(vs[0])],
        id_values={p: set(scalars[p]) for p in unique},
    )


def _flagged(tp: TableProfile, rows: list[dict]) -> dict[str, str]:
    """Lists that hold a time series (an item field is a time candidate) or items with ids (an
    item field present in every item, not numeric, and different for every item of each list)."""
    out: dict[str, str] = {}
    for t in tp.time_numeric:
        lst = t.rsplit("/*", 1)[0]
        if lst:
            out.setdefault(lst, f"a time series: `{t}` never decreases within each list")
    per_list: dict[str, dict[str, list[list[str]]]] = defaultdict(lambda: defaultdict(list))
    for r in rows[:PROFILE_ROWS]:
        for p, v in flatten(r):
            if isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                for k in {k for x in v for k in x}:
                    vals = [x.get(k) for x in v]
                    if all(x is not None and not isinstance(x, (dict, list)) and not is_number(x) for x in vals):
                        per_list[p][k].append([str(x) for x in vals])
    for lst, by_key in per_list.items():
        if lst in out:
            continue
        for k, lists in sorted(by_key.items()):
            multi = [q for q in lists if len(q) > 1]
            if multi and all(len(set(q)) == len(q) for q in multi) and not any(looks_numeric(x) for q in multi for x in q[:3]):
                out[lst] = f"items with ids: `{lst}/*/{k}` differs for every item"
                break
    return dict(sorted(out.items()))


def profile_bundle(bundle: LoadedBundle) -> Profile:
    tables = {t: profile_table(t, rows) for t, rows in bundle.tables.items()}
    links: list[Link] = []
    for t, rows in bundle.tables.items():
        for c in rows[0].keys() if rows else []:
            vals = {str(r.get(c)) for r in rows if r.get(c) is not None and not isinstance(r.get(c), (dict, list))}
            for t2, tp in tables.items():
                if t2 == t or not vals:
                    continue
                for p, ids in tp.id_values.items():
                    hit = len(vals & ids)
                    if hit and hit >= 0.8 * len(vals):
                        links.append(Link(t, c, t2, p, hit, len(vals)))
    doc_links: list[Link] = []
    if bundle.documents:
        docs = set(bundle.documents)
        for t, rows in bundle.tables.items():
            for c in rows[0].keys() if rows else []:
                vals = {str(r.get(c)).strip() for r in rows if r.get(c) is not None and not isinstance(r.get(c), (dict, list))}
                hit = len(vals & docs)
                if hit and hit >= 0.5 * len(docs):
                    doc_links.append(Link(t, c, "documents", None, hit, len(docs)))
    flagged = {t: _flagged(tp, bundle.tables[t]) for t, tp in tables.items()}
    return Profile(tables, links, doc_links, flagged)


# ----------------------------------------------------------------------------- checker rule 6 and Gate 1's suggestion

def uncovered_lists(profile: Profile, plan: ReadingPlan) -> dict[str, str]:
    """Flagged lists of the records table (and joined tables) that the plan neither reads nor
    ignores: {list path: why it was flagged}. Checker rule 6 refuses a plan that leaves any."""
    read = plan_paths(plan)
    out: dict[str, str] = {}
    for t in [plan.records.table, *(j.table for j in plan.records.join)]:
        for lst, why in profile.flagged.get(t, {}).items():
            if not any(q == lst or q.startswith(lst + "/") or lst.startswith(q + "/") for q in read):
                out[lst] = why
    for t, paths in table_paths(plan).items():  # a table a rule reads itself
        for lst, why in profile.flagged.get(t, {}).items():
            if not any(q == lst or q.startswith(lst + "/") or lst.startswith(q + "/") for q in paths):
                out[f"{t}:{lst}"] = why
    return out


@dataclass
class MergeSuggestion:
    key: str  # the grouping field, as a root path
    records: int
    episodes_now: int
    episodes_after: int
    errors_after: int  # ERROR findings the grouped reading leaves (re-validated when applied)
    evidence: str  # the same-trace measurement, in words
    plan: ReadingPlan  # the plan with the key set


def merge_suggestion(bundle: LoadedBundle, plan: ReadingPlan, profile: Profile, episodes_now: int) -> MergeSuggestion | None:
    """Q4: when the plan keeps one record per episode but the profiler sees records that hold
    the same trace, suggest grouping by that key. The person decides; applying it is a plan edit."""
    tp = profile.tables.get(plan.records.table)
    if tp is None:
        return None
    # "does not group": every episode holds one record, whether the key is empty or names a
    # field unique per record (the agents usually write the record id there)
    try:
        sizes = group_sizes(bundle, plan)
    except PlanError:
        return None
    if not sizes or max(sizes.values()) > 1:
        return None
    rows = joined_rows(bundle, plan) if plan.records.join else bundle.tables[plan.records.table]
    groupings = _groupings(rows, _scalars(rows)) if plan.records.join else tp.groupings
    candidate = next((g for g in groupings if g.same_trace and not g.few_values), None)
    if candidate is None:
        return None
    grouped = plan.model_copy(update={"episodes": plan.episodes.model_copy(update={"key": Ref(path=candidate.path)})})
    try:
        ds = execute(bundle, grouped)
    except PlanError:
        return None
    if len(ds.episodes) >= episodes_now:
        return None
    errors = sum(f.severity is Severity.ERROR for f in ds.findings)
    same = [g.path for g in groupings if g is not candidate and g.partition == candidate.partition]
    evidence = (
        f"records sharing `{candidate.path}` repeat {int((candidate.shared or 0) * 100)}% of their items in "
        f"`{candidate.shared_list}` unchanged: a sign they hold the same trace"
        + (f" ({', '.join(f'`{p}`' for p in same[:4])} make the same groups)" if same else "")
    )
    return MergeSuggestion(candidate.path, tp.rows, episodes_now, len(ds.episodes), errors, evidence, grouped)
