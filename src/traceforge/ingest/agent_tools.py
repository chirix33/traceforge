"""Read-only tools for the ingestion agent, with egress tiers (design D4, D5).

Every tool returns a bounded string, and every call is logged with the characters it returned,
so what left the machine can be counted. The tier decides what raw data may appear:

* ``shapes`` (the default for outside LLMs): field paths, types, counts, list lengths, names of
  small category sets (25 values or fewer, 40 characters each, never numbers, and each value
  shown only if it occurs at least twice, so a column of names or emails stays masked), format
  masks (``T1566: Phishing`` -> ``A9999: Aaa+``), the reader's counts and findings (with any data
  value they quote masked), and the time axis (first and last time per list, typical gap) of the
  profiler's time candidates: when things were recorded, not what was measured. Numbers that
  decrease within a list are not a time axis, so ``time`` shows no range for them. A list of
  numbers that never decreases (a cumulative count, say) cannot be told from a clock by its values
  alone; ``time`` says so when it shows one. No measured values, no free text, no document text.
* ``samples``: adds examples cut to 60 characters, top values cut to 50, and the first 700
  characters of documents a tool opens.
* ``local``: the samples view, for an LLM on this machine (nothing leaves it).

The tools never show the manifest's dataset name or description: the dataset context reaches
the agent only through the fenced block in its task (D14), so the blind condition stays blind.
"""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import ValidationError

from traceforge.agent import Tool
from traceforge.ingest.loader import LoadedBundle
from traceforge.ingest.plan import ReadingPlan
from traceforge.ingest.plan_reader import PlanError, dead_paths, execute, summarize, unread_fields
from traceforge.ingest.profile import (
    PROFILE_ROWS,
    Profile,
    flatten,
    is_number,
    kind_of,
    looks_iso,
    looks_numeric,
    profile_bundle,
    uncovered_lists,
    with_parent,
)
from traceforge.trace import validate_dataset
from traceforge.trace.model import EventRole, TemporalRelation, TimeModel, TraceDataset

# 1.1: in the shapes tier `time` shows ranges and gaps only for a time axis (never decreasing within a list)
# 1.2: shapes tier: a category's values are shown only when they repeat (a field whose values are each seen once,
#      such as names or emails in a small table, is masked); try_plan masks ids and data values it echoes,
#      including those quoted in findings; `time` shows ranges only for the profiler's time candidates
TOOLS_VERSION = "stage1-tools/1.2"
Tier = Literal["local", "shapes", "samples"]
TIERS: tuple[Tier, ...] = ("shapes", "samples", "local")

OUT_CHARS = 2500  # the default cap per tool call
CAPS = {"fields": 5000, "structure": 3500, "sample": 3500, "try_plan": 3000}
CAT_MAX, CAT_LEN = 25, 40  # a small category set: shown by name in every tier
REPEATS = 2  # ...when its values repeat: the shapes tier names a value only if it occurs at least this often
EXAMPLE_LEN, TOP_LEN, DOC_LEN = 60, 50, 700
CITE_REFUSAL = ("the plan sets `cite`. Whether values are the material itself or labels about documents is decided by "
                "TraceForge's rule, and only a person may override it at Gate 1: leave `cite` out")
READER_FAILURES = (ValueError, TypeError, ArithmeticError, KeyError, IndexError)
DRY_RUN_RECORDS = 1000  # above this, try_plan reads an evenly spread sample of episodes
DRY_RUN_EPISODES = 200
# fields of a fact shown as they are in the shapes tier: ids, names, kinds and the time axis
# ...of which these are shown as they are: TraceForge's own vocabulary and the time axis; the others (ids, types,
# names) only when they are a repeating category value or one of the plan's constants
_OPEN_KEYS = {"relation", "role", "step_id", "t", "index", "t_start", "t_end", "timestamp", "scheduled"}
_QUOTED = re.compile(r"""(['"])(.*?)\1""")
_SHAPE_KEYS = {"id", "type", "relation", "role", "entity_id", "quantity", "kind", "step_id", "unit", "source_id",
               "target_id", "scheduled", "t", "index", "t_start", "t_end", "timestamp"}


# TraceForge's own words, which findings quote: never data, so always shown
_VOCABULARY = {*(m.value for m in TemporalRelation), *(m.value for m in EventRole), *(m.value for m in TimeModel)}


def _labels(ds: TraceDataset) -> set[str]:
    """Names read from the data that recur in two or more episodes (event types, technique codes,
    quantities, shared entity names): labels of the dataset, not one record's identity, so the
    shapes tier may show them, as it shows a column's repeating values. A value found in one
    episode only (a person's name in a table of people) stays masked."""
    seen: Counter = Counter()
    for e in ds.episodes:
        names: set[str] = set()
        for kind in ("entities", "steps", "observations", "events", "outcomes"):
            for f in getattr(e, kind):
                for attr in ("id", "type", "quantity", "kind", "unit", "entity_id", "name"):
                    v = getattr(f, attr, None)
                    if isinstance(v, str):
                        names.add(v)
                names.update(x for x in getattr(f, "entity_ids", []) or [] if isinstance(x, str))
        for r in e.relations:
            names.update((r.source_id, r.target_id))
        seen.update(names)
    return {v for v, n in seen.items() if n >= REPEATS} | _VOCABULARY


# what each tool does, as the agent is told (part of the prompt's identity, ``agent.prompt_sha256``)
TOOL_DESCRIPTIONS = {
    "overview": "No argument. Lists the bundle's tables (file, format, row count, top-level fields) and documents.",
    "structure": "No argument. TraceForge's deterministic hints: record-id candidates, grouping-key candidates (and whether records "
                 "sharing a key look like the same trace), time-field candidates, lists a plan must cover, and links between tables and to documents.",
    "fields": "Argument: 'TABLE [PATH]'. The field paths in the table's records ('*' marks list items), their types, how many rows "
              "have them, list lengths, distinct counts, and examples. Deep subtrees are summarised; pass a PATH to expand one.",
    "sample": "Argument: 'TABLE [ROW]'. One record, with lists cut to two items and long text cut.",
    "values": "Argument: 'TABLE PATH' (a path as `fields` prints it). The distinct values at that path and their counts.",
    "time": "Argument: 'TABLE PATH'. Whether the values parse as numbers or ISO date-times, whether numbers never decrease within "
            "each list, the typical gap, and where each list starts and ends.",
    "document": "Argument: a document id. The document's length and its opening.",
    "try_plan": "Put a complete reading plan in `plan`. TraceForge executes it and reports counts, what is not read, problems "
                "(findings) and an example episode. Use it to test and fix your plan before finishing.",
}


def cut(s: str, n: int = OUT_CHARS) -> str:
    return s if len(s) <= n else s[:n] + f" ...(cut, {len(s) - n} more chars)"


def fmt_mask(s: str, n: int = 40) -> str:
    """The shape of a string without its content: digits -> 9, letters -> A / a, runs of letters cut to 3."""
    out: list[str] = []
    run = 0
    for ch in s[:200]:
        m = "9" if ch.isdigit() else ("A" if ch.isupper() else "a" if ch.isalpha() else ch)
        run = run + 1 if (m in "Aa" and out and out[-1] in "Aa+") else 0
        if run < 3:
            out.append(m)
        elif run == 3:
            out.append("+")
    r = "".join(out)
    return r[:n] + ("..." if len(r) > n else "")


def _norm(path: str) -> str:
    """Paths with or without the leading slash mean the same (Qwen lost six steps to this)."""
    p = path.strip()
    return "/" + p.strip("/") if p.strip("/") else ""


@dataclass
class ToolCall:
    tool: str
    arg_chars: int
    out_chars: int


@dataclass
class BundleTools:
    bundle: LoadedBundle
    tier: Tier = "shapes"
    profile: Profile | None = None
    log: list[ToolCall] = field(default_factory=list)
    drafts: list[tuple[ReadingPlan, int]] = field(default_factory=list)  # every plan tried, with its error count

    def __post_init__(self) -> None:
        if self.tier not in TIERS:
            raise ValueError(f"unknown tier {self.tier!r}; use one of {TIERS}")
        if self.profile is None:
            self.profile = profile_bundle(self.bundle)

    @property
    def shapes(self) -> bool:
        return self.tier == "shapes"

    @property
    def chars_out(self) -> int:
        return sum(c.out_chars for c in self.log)

    # ------------------------------------------------------------------ helpers

    def _rows(self, table: str) -> list[dict]:
        if table not in self.bundle.tables:
            raise KeyError(f"there is no table {table!r}; the tables are {sorted(self.bundle.tables)}")
        return self.bundle.tables[table]

    def _split(self, arg: str | None, need_path: bool) -> tuple[str, str]:
        parts = (arg or "").strip().split(maxsplit=1)
        if not parts:
            raise KeyError("give a table" + (" and a path" if need_path else ""))
        table = parts[0]
        self._rows(table)
        path = _norm(parts[1]) if len(parts) > 1 else ""
        if need_path and not path:
            raise KeyError("give a table and a path, as `fields` prints it")
        return table, path

    def _is_category(self, values: Counter) -> bool:
        """A small set of short labels that repeat: shown by name. A field whose values are each seen
        about once (names, emails, ids of a small table) is not a category, however few they are."""
        return (len(values) <= CAT_MAX and all(len(x) <= CAT_LEN and not looks_numeric(x) for x in values)
                and sum(values.values()) >= REPEATS * len(values))

    def _shown(self, v: str, values: Counter) -> bool:
        """Whether the shapes tier may name this value: a category's value seen at least twice."""
        return self._is_category(values) and values.get(v, 0) >= REPEATS

    def _show(self, path: str, v: Any, values: Counter, quote: bool = True) -> str:
        """A value as this tier may show it; ``quote`` puts strings in JSON quotes (for text lines)."""
        s = str(v)
        q = json.dumps if quote else (lambda x: x)
        if self.shapes:
            if is_number(v) or looks_numeric(s):
                return "<number>"
            if isinstance(v, str) and self._shown(s, values):
                return q(s)
            return f"<format {json.dumps(fmt_mask(s))}>" if isinstance(v, str) else f"<{kind_of(v)}>"
        if isinstance(v, str):
            return q(s[:EXAMPLE_LEN] + ("..." if len(s) > EXAMPLE_LEN else ""))
        return s[:30]

    # ------------------------------------------------------------------ tools

    def overview(self, _arg: str | None) -> str:
        lines = ["Tables:"]
        for spec in self.bundle.manifest.tables:
            rows = self.bundle.tables[spec.id]
            keys = Counter(k for r in rows[:PROFILE_ROWS] for k in r)
            lines.append(
                f"- {spec.id}: file {spec.path} ({spec.resolved_format()}), {len(rows)} rows; top-level fields: "
                + ", ".join(k for k, _ in keys.most_common(40))
            )
        docs = list(self.bundle.documents.values())
        if docs:
            lens = [len(d.text) for d in docs]
            ids = [d.id for d in docs[:5]]
            shown = ids if not self.shapes else [fmt_mask(i) for i in ids]
            lines.append(f"Documents: {len(docs)} files ({docs[0].media_type}), ids like {shown}, length median {int(statistics.median(lens))} chars")
        else:
            lines.append("Documents: none")
        return "\n".join(lines)

    def structure(self, _arg: str | None) -> str:
        """Deterministic hints about how the bundle is organised. Candidates only: the agent decides."""
        assert self.profile is not None
        lines = ["Structure hints computed by TraceForge (candidates, not decisions):"]
        for t, tp in self.profile.tables.items():
            lines.append(f"- {t} ({tp.rows} rows): fields unique per row (record id candidates): {tp.id_candidates[:6] or 'none'}")
            for g in tp.groupings[:6]:
                line = f"    grouping candidate {g.path}: {g.distinct} distinct values; group sizes {{size: count}} {g.sizes}"
                if g.agreement is not None:
                    line += f"; two records sharing a value agree on {int(g.agreement * 100)}% of their leaf fields"
                if g.shared is not None and g.same_trace:
                    line += (f"; and they repeat identical list items: in {g.shared_list}, {int(g.shared * 100)}% of the shorter "
                             "record's items appear unchanged in the other (a sign that they hold the same trace, e.g. seen to different lengths)")
                elif g.shared is not None:
                    line += f"; their lists share few identical items ({int(g.shared * 100)}% in {g.shared_list})"
                if g.few_values:
                    line += "; very few values, so maybe a category or split rather than an episode key"
                lines.append(line)
            if tp.time_numeric or tp.time_iso:
                lines.append(f"    time candidates: numbers that never decrease within each list: {tp.time_numeric[:8]}; ISO date-time fields: {tp.time_iso[:5]}")
            flagged = self.profile.flagged.get(t, {})
            if flagged:
                lines.append("    lists a plan must read or list under `ignored` (time series, or items with ids): " + ", ".join(flagged))
        for link in self.profile.links:
            lines.append(f"- {link.table}.{link.column} -> {link.target}{link.target_field}: {link.hits}/{link.distinct} of its values are "
                         f"{link.target} record ids (a join key, or a table that refers to records)")
        for link in self.profile.document_links:
            lines.append(f"- {link.table}.{link.column}: {link.hits} of its values are document ids ({len(self.bundle.documents)} documents)")
        return "\n".join(lines)

    def fields(self, arg: str | None) -> str:
        assert self.profile is not None
        table, prefix = self._split(arg, need_path=False)
        tp = self.profile.tables[table]
        n = min(tp.rows, PROFILE_ROWS)
        paths = [p for p in tp.fields if p != "/" and (not prefix or p == prefix or p.startswith(prefix + "/"))]
        if not paths:
            return f"no field under {prefix!r} in {table}"
        depth0 = prefix.count("/")
        shown, hidden = [], Counter()
        for p in paths:
            if p.count("/") - depth0 <= 2 or len(paths) <= 60:
                shown.append(p)
            else:
                hidden["/".join(p.split("/")[: depth0 + 3])] += 1
        out = [f"{table}: field paths{' under ' + prefix if prefix else ''} over the first {n} rows ('*' = every item of a list). presence = rows that have it."]
        if hidden:
            out.append("Deeper fields are summarised as '(+N deeper fields)'; call fields TABLE PATH to expand one.")
        for p in shown:
            st = tp.fields[p]
            line = f"{p}  [{'/'.join(f'{k}:{c}' for k, c in st.types.most_common())}] presence {st.present}/{n}"
            if st.lengths:
                line += f" len {min(st.lengths)}..{max(st.lengths)}"
            if st.values:
                distinct = len(st.values)
                line += f" distinct {'>200' if distinct > 200 else distinct}"
                line += " e.g. " + ", ".join(self._show(p, v, st.values) for v, _ in st.values.most_common(2))
            if p in hidden:
                line += f"  (+{hidden[p]} deeper fields)"
            out.append(line)
        return "\n".join(out)

    def sample(self, arg: str | None) -> str:
        assert self.profile is not None
        parts = (arg or "").split()
        table = parts[0] if parts else ""
        rows = self._rows(table)
        try:
            i = int(parts[1]) if len(parts) > 1 else 0
        except ValueError:
            raise KeyError("ROW must be a number") from None
        values = self.profile.tables[table].fields
        rec = rows[max(0, min(i, len(rows) - 1))]

        def shrink(node: Any, path: str = "") -> Any:
            if isinstance(node, dict):
                return {k: shrink(v, f"{path}/{k}") for k, v in node.items()}
            if isinstance(node, list):
                head = [shrink(v, f"{path}/*") for v in node[:2]]
                return head + ([f"...{len(node) - 2} more items"] if len(node) > 2 else [])
            if node is None or isinstance(node, bool):
                return node
            st = values.get(path)
            if self.shapes or isinstance(node, str):
                return self._show(path, node, st.values if st else Counter(), quote=False)
            return node

        return json.dumps(shrink(rec), ensure_ascii=False, default=str)

    def values(self, arg: str | None) -> str:
        table, path = self._split(arg, need_path=True)
        rows = self._rows(table)
        c: Counter = Counter()
        for r in rows:
            for p, v in flatten(r):
                if p == path and not isinstance(v, (dict, list)) and v is not None:
                    c[str(v)] += 1
        if not c:
            return f"no values at {path!r} (use a path exactly as `fields` prints it)"
        if self.shapes and not self._is_category(c):
            masks = Counter(fmt_mask(v) for v in c.elements())
            shown = ", ".join(f"{json.dumps(m)}: {n}" for m, n in masks.most_common(8))
            return (f"{path}: {len(c)} distinct values (not a small set of repeating labels; only their formats are shown in this "
                    f"tier: 9 digit, A upper, a lower): {shown}")
        if self.shapes:  # a category: its repeating values by name, any value seen once only as a format
            named = [(v, n) for v, n in c.most_common(25) if n >= REPEATS]
            once = Counter(fmt_mask(v) for v, n in c.items() if n < REPEATS)
            shown = ", ".join(f"{json.dumps(v[:TOP_LEN])}: {n}" for v, n in named)
            if once:
                shown += ("; " if shown else "") + "seen once (formats only): " + ", ".join(f"{json.dumps(m)}: {n}" for m, n in once.most_common(8))
            return f"{path}: {len(c)} distinct over all {len(rows)} rows. Most common: {shown}"
        shown = ", ".join(f"{json.dumps(v[:TOP_LEN])}: {n}" for v, n in c.most_common(25))
        return f"{path}: {len(c)} distinct over all {len(rows)} rows. Most common: {shown}"

    def time(self, arg: str | None) -> str:
        table, path = self._split(arg, need_path=True)
        rows = self._rows(table)
        seqs: dict[tuple, list[float]] = defaultdict(list)
        total = num = iso = 0
        for ri, r in enumerate(rows):
            for (p, parent), v in with_parent(r):
                if p != path:
                    continue
                total += 1
                if is_number(v):
                    num += 1
                    seqs[(ri, parent)].append(float(v))
                elif looks_iso(v):
                    iso += 1
        if not total:
            return f"no values at {path!r}"
        lines = [f"{path}: {total} values; numeric {num}, ISO date-times {iso}, other {total - num - iso}."]
        multi = [s for s in seqs.values() if len(s) > 1]
        if multi:
            mono = sum(all(b >= a for a, b in zip(s, s[1:])) for s in multi)
            lines.append(f"Within each list (siblings in one record), numeric values never decrease in {mono}/{len(multi)} lists.")
            gaps = [b - a for s in multi for a, b in zip(s, s[1:]) if b > a]
            assert self.profile is not None
            candidate = path in self.profile.tables[table].time_numeric
            if gaps and self.shapes and mono < len(multi):
                # not a time axis (it decreases somewhere): its values are measurements, which this tier never shows
                lines.append("These values decrease within some lists, so they are not a time axis; "
                             "this tier shows no values, ranges or gaps for them.")
            elif gaps and self.shapes and not candidate:
                lines.append("The profiler does not take this field for a time axis (it looks for list fields whose numbers never "
                             "decrease and do increase, in lists of three or more); this tier shows no values, ranges or gaps for it.")
            elif gaps:  # the time axis is shown in every tier: where things sit in time, not what was measured
                if self.shapes:
                    lines.append("Its values never decrease, so it is taken for a time axis; a count that only grows would look the same.")
                firsts, lasts = [s[0] for s in seqs.values()], [s[-1] for s in seqs.values()]
                lines.append(f"Typical gap between successive values: {statistics.median(gaps):.6g}.")
                lines.append(f"Each list starts between {min(firsts):.6g} and {max(firsts):.6g} and ends between {min(lasts):.6g} and {max(lasts):.6g}.")
        else:
            lines.append("One value per row: order across rows is not checked here.")
        return "\n".join(lines)

    def document(self, arg: str | None) -> str:
        d = self.bundle.documents.get((arg or "").strip())
        if d is None:
            ids = list(self.bundle.documents)[:5]
            return f"no document {arg!r}; ids like {ids if not self.shapes else [fmt_mask(i) for i in ids]}"
        if self.shapes:
            return f"{d.id}: {len(d.text)} chars, {d.text.count(chr(10)) + 1} lines (text not shown in this tier)"
        return f"{d.id} ({len(d.text)} chars), opening:\n" + d.text[:DOC_LEN]

    def _open_values(self, plan: ReadingPlan | None = None) -> set[str]:
        """Strings the shapes tier may echo: repeating category values anywhere in the bundle, and the
        plan's own constants (the agent's text, not the data's)."""
        assert self.profile is not None
        out = {v for tp in self.profile.tables.values() for st in tp.fields.values() if st.values
               for v in st.values if self._shown(v, st.values)}
        if plan is not None:
            def walk(node):
                if isinstance(node, dict):
                    if node.get("const") is not None and isinstance(node["const"], str):
                        out.add(node["const"])
                    for v in node.values():
                        walk(v)
                elif isinstance(node, list):
                    for v in node:
                        walk(v)
            walk(plan.model_dump(mode="json"))
        return out

    def _masked(self, text: str, allowed: set[str]) -> str:  # noqa: D401
        """A finding's message with every quoted value the tier may not show replaced by its format."""
        if not self.shapes:
            return text
        return _QUOTED.sub(lambda m: m.group(0) if m.group(2) in allowed else f"{m.group(1)}{fmt_mask(m.group(2))}{m.group(1)}", text)

    def try_plan(self, arg: str | None) -> str:
        try:
            raw = json.loads(arg or "")
        except ValueError as exc:
            return cut(f"the plan is not JSON: {exc}", 1500)
        if isinstance(raw, dict) and raw.get("cite") is not None:
            return CITE_REFUSAL
        try:
            plan = ReadingPlan.model_validate(raw)
        except ValidationError as exc:
            return cut(f"the plan is not valid: {exc}", 1500)
        return self.report(plan, sample=True)

    # ------------------------------------------------------------------ the dry run, also used by the checker

    def read(self, plan: ReadingPlan, sample: bool = False) -> TraceDataset:
        big = len(self.bundle.tables.get(plan.records.table, [])) > DRY_RUN_RECORDS
        return execute(self.bundle, plan, max_episodes=DRY_RUN_EPISODES if (sample and big) else None)

    def report(self, plan: ReadingPlan, sample: bool = False) -> str:
        try:
            ds = self.read(plan, sample)
        except PlanError as exc:
            return f"the plan cannot be executed: {exc}"
        except READER_FAILURES as exc:  # a reader bug or odd data: shown, never fatal to the run
            return f"the plan failed while reading: {type(exc).__name__}: {str(exc)[:300]}"
        findings = [*ds.findings, *validate_dataset(ds)]
        errors = sum(f.severity.value == "error" for f in findings)
        self.drafts.append((plan, errors))
        counts = summarize(ds)
        lines = [f"Read {counts['episodes']} episodes: {counts['steps']} steps, {counts['observations']} observations, {counts['events']} events, "
                 f"{counts['relations']} relations, {counts['outcomes']} outcomes, {counts['entities']} entities."]
        lines += ["dead path: " + d for d in dead_paths(self.bundle, plan)]
        assert self.profile is not None
        for lst, why in uncovered_lists(self.profile, plan).items():
            lines.append(f"NOT COVERED {lst} ({why}): read it, or list it under `ignored` with a reason")
        unread = unread_fields(self.bundle, plan)
        if unread:
            heads = Counter("/".join(p.split("/")[:3]) for p in unread)
            lines.append("Not read by this plan (field groups, with their number of fields): "
                         + ", ".join(f"{h} ({k})" for h, k in heads.most_common(12))
                         + ". Leaving things out is right when they are not trace facts (questions, answer keys, run metadata); "
                         "check that no states, events or relations are among them.")
        by: dict[tuple[str, str], list] = defaultdict(list)
        for f in findings:
            by[(f.severity.value, f.code)].append(f)
        order = ("error", "warning", "info")
        allowed = self._open_values(plan) | _labels(ds)
        for (sev, code), group in sorted(by.items(), key=lambda x: order.index(x[0][0])):
            first = group[0]
            message = self._masked(first.message, allowed)[:200]
            lines.append(f"{sev.upper()} {code} x{len(group)}: {message}" + (f" (episode {self._id(first.episode_id)})" if first.episode_id else ""))
        if ds.episodes:
            e = max(ds.episodes, key=lambda e: len(e.steps) + len(e.events) + len(e.relations))
            lines.append(f"Example episode {self._id(e.id)}: time_model {e.time_model.value}, unit {e.time_unit}, split {e.split}, "
                         f"cutoff {e.declared_cutoff_step_id}, variant_of {self._id(e.variant_of.of_episode_id) if e.variant_of else None}, "
                         f"sources {[self._id(s) for s in e.source_ids[:3]]}")
            for attr in ("steps", "observations", "events", "relations", "entities"):
                items = getattr(e, attr)[:2]
                if items:
                    lines.append(f"  {attr}: " + "; ".join(self._fact(o.model_dump(mode='json', exclude_defaults=True), allowed) for o in items))
        return "\n".join(lines)

    def _id(self, value: str) -> str:
        return json.dumps(value if not self.shapes else fmt_mask(value))

    def _fact(self, d: dict, allowed: set[str] = frozenset()) -> str:
        if self.shapes:
            def shape(k, v):
                if k not in _SHAPE_KEYS:
                    return f"<{kind_of(v)}>"
                if k in _OPEN_KEYS or not isinstance(v, str) or v in allowed:
                    return v
                return f"<format {fmt_mask(v)}>"  # an id, type or name read from the data, as its format
            d = {k: shape(k, v) for k, v in d.items()}
        return json.dumps(d, default=str)[:300]

    # ------------------------------------------------------------------ as agent tools

    def tools(self) -> list[Tool]:
        def logged(name: str, fn, cap: int):
            def run(arg: str | None) -> str:
                try:
                    out = fn(arg)
                except (KeyError, ValueError, IndexError) as exc:  # reported to the model
                    out = f"{name} could not run with argument {arg!r}: {str(exc).strip(chr(39))}"
                out = cut(out, cap)
                self.log.append(ToolCall(name, len(arg or ""), len(out)))
                return out

            return run

        def tool(name: str, description: str, fn) -> Tool:
            return Tool(name, description, logged(name, fn, CAPS.get(name, OUT_CHARS)))

        return [tool(name, TOOL_DESCRIPTIONS[name], getattr(self, name)) for name in TOOL_DESCRIPTIONS]
