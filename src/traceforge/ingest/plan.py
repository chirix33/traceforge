"""The reading plan: a declarative description of WHERE each kind of fact lives in a bundle.

Stage 1 lets TraceForge read a dataset nobody has written an adapter for. An agent (or a
person) writes a reading plan; the generic reader (``plan_reader``) executes it, reads every
value itself, and stamps each fact with its pointer and file location. The plan never
contains values from the data, apart from short category labels in value maps, and the
language cannot compute anything: no arithmetic, no thresholds, no unit conversion, no
inference across records. What it cannot express shows up as "not read" at Gate 1.

Shape (``REFERENCE`` below is the same, field by field)::

    records   which table holds one record, its id field, tables joined to it by a key
    episodes  grouping key (records sharing it form one episode), time model and unit,
              split, the document an episode belongs to, public context text
    entities / steps / observations / events / relations / outcomes
              rules: ``each`` selects items from the record root ("" = the record itself,
              "/a/*/b/*" = nested lists); fields are references relative to the item. A rule
              may instead read another table (``table`` + ``on``): every row of it whose ``on``
              column equals the record's ``on`` field is an item, so one record can own many
              rows (a run's events, kept in their own table)
    variants  a table saying "record A is a re-run of record B with event E left out"
    ignored   field groups deliberately not read, each with a reason
    cite      evidence (the values are the material) or origin (labels written about
              documents). Not the agent's choice: the rule decides (documents attached
              -> origin), and only a person may set it otherwise.

A reference is ``"field"`` (of the current item), ``"../field"`` (of the enclosing list
item), ``"/a/b"`` (from the record root), ``"@key"`` (the key of the current ``*`` item: the
name under which an object holds it, or a list position), or an object adding a regex ``pattern`` (its
``group`` is taken), a value ``map`` with a ``default``, or a fixed ``const``. Constants are
scaffolding only (an implied actor, a fixed role) and Gate 1 lists every one.

The agent writes the "wire" form, which OpenAI's strict JSON mode accepts: maps, meanings,
context and ignored fields as lists of pairs, every field present and null when unused. The
model accepts both forms.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from traceforge.trace.model import TemporalRelation, TimeModel

# 1.1: rules may read their own table (``table`` + ``on``); ``@key`` names the key of a ``*`` item
PLAN_VERSION = "traceforge-reading-plan/1.1"
PLAN_VERSIONS = ("traceforge-reading-plan/1.0", PLAN_VERSION)  # a 1.0 plan is a 1.1 plan without the new fields
FACT_KINDS = ("entities", "steps", "observations", "events", "relations", "outcomes")
Cite = Literal["evidence", "origin"]


def _drop_nulls(value: Any) -> Any:
    """Wire form sends every field, null when unused; null means "not given"."""
    return {k: v for k, v in value.items() if v is not None} if isinstance(value, dict) else value


def _pairs(value: Any, key: str, val: str) -> Any:
    """[{key: k, val: v}, ...] (wire form) -> {k: v}; a dict passes through."""
    if isinstance(value, list):
        return {str(p.get(key)): p.get(val) for p in value if isinstance(p, dict)}
    return value


class _Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="before")
    @classmethod
    def _wire(cls, value: Any) -> Any:
        return _drop_nulls(value)


class Ref(_Plan):
    """Where one value comes from, relative to the current item."""

    path: str | None = None
    const: Any = None
    pattern: str | None = None  # a regex; its group ``group`` of the first match is taken
    group: int = 1
    map: dict[str, Any] | None = None  # value -> value, applied after the pattern
    default: Any = None  # used for values the map does not list (otherwise they pass through)

    @model_validator(mode="before")
    @classmethod
    def _shorthand(cls, value: Any) -> Any:
        if isinstance(value, str):
            return {"path": value}
        value = _drop_nulls(value)
        if isinstance(value, dict) and "map" in value:
            value = {**value, "map": _pairs(value["map"], "from", "to")}
        return value

    @model_validator(mode="after")
    def _one_source(self) -> Ref:
        if (self.path is None) == (self.const is None):
            raise ValueError("a reference needs exactly one of path or const")
        return self

    def describe(self) -> str:
        """Plain words for Gate 1."""
        if self.path is None:
            return f"the fixed value {json.dumps(self.const)} (set by the plan, not read from the data)"
        out = f"`{self.path}`"
        if self.pattern:
            out += f" (the part matching {self.pattern})"
        if self.map:
            out += " translated " + ", ".join(f"{k} -> {v}" for k, v in self.map.items())
            if self.default is not None:
                out += f", otherwise {self.default}"
        return out


def _iter_path(value: Any) -> Any:
    """``each`` is always taken from the record root: "a/*" and "/a/*" mean the same."""
    if isinstance(value, str) and value.strip() and not value.startswith("/"):
        return "/" + value.strip()
    return value.strip() if isinstance(value, str) else value


def _field_name(value: Any) -> Any:
    """A top-level field named with or without the leading slash (Qwen lost steps to this)."""
    return value.strip().lstrip("/") if isinstance(value, str) else value


class Join(_Plan):
    table: str
    on: str  # the key column, present in both tables

    _on = field_validator("on", mode="before")(lambda cls, v: _field_name(v))


class Records(_Plan):
    table: str
    id: str = ""  # the field giving each record's id (a path from the record root); "" = the row number
    join: list[Join] = Field(default_factory=list)  # merged into the record by top-level keys


class Episodes(_Plan):
    key: Ref | None = None  # records with the same key form one episode; None = one record each
    time_model: TimeModel
    time_unit: str | None = None
    split: Ref | None = None
    document: Ref | None = None  # the id of the document the episode belongs to
    context: dict[str, Ref] = Field(default_factory=dict)  # public text explaining the setting

    @model_validator(mode="before")
    @classmethod
    def _context(cls, value: Any) -> Any:
        value = _drop_nulls(value)
        if isinstance(value, dict) and "context" in value:
            value = {**value, "context": _pairs(value["context"], "name", "ref")}
        return value


class _Rule(_Plan):
    each: str = ""  # "" = the record itself; "/a/*/b/*" = every item of nested lists
    # read another table instead of the record: each row whose `on` column equals the record's
    # `on` field is an item (``each`` then selects within the row, "" = the row itself)
    table: str | None = None
    on: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _each(cls, value: Any) -> Any:
        value = _drop_nulls(value)
        if isinstance(value, dict) and "each" in value:
            value = {**value, "each": _iter_path(value["each"])}
        if isinstance(value, dict) and isinstance(value.get("on"), str):
            value = {**value, "on": _field_name(value["on"])}
        return value

    @model_validator(mode="after")
    def _table_and_key(self) -> _Rule:
        if (self.table is None) != (self.on is None):
            raise ValueError("a rule that reads another table needs both `table` and `on` (the key column the two tables share)")
        return self


class EntityRule(_Rule):
    id: Ref
    kind: Ref
    name: Ref | None = None


class StepRule(_Rule):
    id: Ref
    index: Ref | None = None
    t: Ref | None = None  # numeric time
    timestamp: Ref | None = None  # a date-time
    # the source itself marks these steps as the part shown or given as input, with later steps held for
    # evaluation (its last is the declared cutoff); ordinary measurements are not "observed"
    observed: bool = False


class ObservationRule(_Rule):
    entity: Ref
    quantity: Ref
    value: Ref
    unit: Ref | None = None
    frame: Ref | None = None
    step: Ref | None = None  # a step id; none for a fixed property


class ParamRule(_Plan):
    each: str = "."  # relative to the event item; "." = the item itself
    name: Ref
    value: Ref
    unit: Ref | None = None
    frame: Ref | None = None
    entity: Ref | None = None


class EventRule(_Rule):
    id: Ref | None = None  # default: the type for a record rule, the item's position for a list rule
    id_prefix: str = ""
    type: Ref
    label: Ref | None = None
    role: Ref | None = None  # occurrence / intervention / control; default occurrence
    entities: list[Ref] = Field(default_factory=list)
    step: Ref | None = None
    end_step: Ref | None = None
    t_start: Ref | None = None
    t_end: Ref | None = None
    scheduled: bool = False  # declared ahead of time, not necessarily realised
    parameters: list[ParamRule] = Field(default_factory=list)


class RelationRule(_Rule):
    source: Ref  # an event id
    target: Ref
    label: Ref  # the dataset's own label, kept verbatim
    meaning: dict[str, TemporalRelation]  # label -> meaning; an unmapped label is an error
    id_prefix: str = ""  # added to both ends, as the event rule they name prefixes its ids

    @model_validator(mode="before")
    @classmethod
    def _meaning(cls, value: Any) -> Any:
        value = _drop_nulls(value)
        if isinstance(value, dict) and "meaning" in value:
            value = {**value, "meaning": _pairs(value["meaning"], "label", "meaning")}
        return value


class OutcomeRule(_Rule):
    name: Ref
    value: Ref
    step: Ref | None = None


class Variants(_Plan):
    table: str
    alternative: str  # column: the alternative record's id
    of: str  # column: the base record's id
    omitted: str  # column: the omitted event's id
    omitted_prefix: str = ""  # added to the omitted id, as the event rule prefixes it

    _columns = field_validator("alternative", "of", "omitted", mode="before")(lambda cls, v: _field_name(v))


class ReadingPlan(_Plan):
    plan_version: Literal["traceforge-reading-plan/1.0", "traceforge-reading-plan/1.1"] = PLAN_VERSION
    records: Records
    cite: Cite | None = None  # None: the rule decides (see ``effective_cite``)
    episodes: Episodes
    entities: list[EntityRule] = Field(default_factory=list)
    steps: list[StepRule] = Field(default_factory=list)
    observations: list[ObservationRule] = Field(default_factory=list)
    events: list[EventRule] = Field(default_factory=list)
    relations: list[RelationRule] = Field(default_factory=list)
    outcomes: list[OutcomeRule] = Field(default_factory=list)
    variants: Variants | None = None
    ignored: dict[str, str] = Field(default_factory=dict)  # field path -> why it is not read

    @model_validator(mode="before")
    @classmethod
    def _ignored(cls, value: Any) -> Any:
        value = _drop_nulls(value)
        if isinstance(value, dict) and "ignored" in value:
            value = {**value, "ignored": _pairs(value["ignored"], "path", "reason")}
        return value

    @property
    def effective_cite(self) -> Cite:
        """Q3's rule: values linked to documents are labels written about them (origin);
        otherwise they are the material itself (evidence). Only a person overrides it."""
        if self.cite is not None:
            return self.cite
        return "origin" if self.episodes.document is not None else "evidence"

    @property
    def cite_overridden(self) -> bool:
        rule = "origin" if self.episodes.document is not None else "evidence"
        return self.cite is not None and self.cite != rule

    def digest(self) -> str:
        """The plan's identity. A rule's ``table`` and ``on`` count only when set, so a plan written
        before rules could name their own table keeps the digest it was approved under."""
        data = self.model_dump(mode="json")
        for kind in FACT_KINDS:
            for rule in data[kind]:
                for k in ("table", "on"):
                    if rule.get(k) is None:
                        rule.pop(k, None)
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def element_paths(plan: ReadingPlan) -> dict[str, str]:
    """Every leaf of the plan as {path: canonical value}: what a person edits, one element each."""
    out: dict[str, str] = {}

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{path}/{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{path}/{i}")
        elif node is not None:
            out[path] = json.dumps(node, sort_keys=True)

    walk(plan.model_dump(mode="json", exclude_defaults=True), "")
    return out


def edited_elements(before: ReadingPlan, after: ReadingPlan) -> int:
    """How many plan elements differ: the Gate 1 effort measure (added, removed or changed leaves)."""
    a, b = element_paths(before), element_paths(after)
    return sum(1 for k in a.keys() | b.keys() if a.get(k) != b.get(k))


# ----------------------------------------------------------------------------- the agent's schema

_SCALAR = {"anyOf": [{"type": "string"}, {"type": "number"}, {"type": "boolean"}, {"type": "null"}]}


def _obj(**properties: Any) -> dict:
    """A strict-mode object: every property required (null when unused), nothing else allowed."""
    return {"type": "object", "additionalProperties": False, "required": list(properties), "properties": properties}


def _nullable(schema: dict) -> dict:
    return {"anyOf": [schema, {"type": "null"}]}


def wire_schema() -> dict:
    """The reading plan as the agent writes it: a JSON schema strict decoding can enforce.
    It has no ``cite`` (the rule decides) and lists instead of free-key maps. Shared parts are
    ``$defs`` (an embedding schema must keep them at its root, as ``agent/loop.py`` does)."""
    text = {"type": "string"}
    ref = {"$ref": "#/$defs/ref"}
    opt_ref = {"$ref": "#/$defs/optional_ref"}
    refs = {"type": "array", "items": ref}
    flag = {"type": "boolean"}
    param = {"$ref": "#/$defs/parameter"}
    ref_object = _obj(
        path=_nullable(text),
        const=_SCALAR,
        pattern=_nullable(text),
        group=_nullable({"type": "integer"}),
        map=_nullable({"type": "array", "items": _obj(**{"from": text, "to": _SCALAR})}),
        default=_SCALAR,
    )
    defs = {
        "ref_object": ref_object,
        "ref": {"anyOf": [text, {"$ref": "#/$defs/ref_object"}]},
        "optional_ref": {"anyOf": [text, {"$ref": "#/$defs/ref_object"}, {"type": "null"}]},
        "parameter": _obj(each=text, name=ref, value=ref, unit=opt_ref, frame=opt_ref, entity=opt_ref),
    }
    meanings = {"type": "array", "items": _obj(label=text, meaning={"type": "string", "enum": [m.value for m in TemporalRelation]})}

    def rules(**fields: Any) -> dict:
        return {"type": "array", "items": _obj(each=text, table=_nullable(text), on=_nullable(text), **fields)}

    schema = _obj(
        records=_obj(table=text, id=text, join={"type": "array", "items": _obj(table=text, on=text)}),
        episodes=_obj(
            key=opt_ref,
            time_model={"type": "string", "enum": [m.value for m in TimeModel]},
            time_unit=_nullable(text),
            split=opt_ref,
            document=opt_ref,
            context={"type": "array", "items": _obj(name=text, ref=ref)},
        ),
        entities=rules(id=ref, kind=ref, name=opt_ref),
        steps=rules(id=ref, index=opt_ref, t=opt_ref, timestamp=opt_ref, observed=flag),
        observations=rules(entity=ref, quantity=ref, value=ref, unit=opt_ref, frame=opt_ref, step=opt_ref),
        events=rules(
            id=opt_ref,
            id_prefix=text,
            type=ref,
            label=opt_ref,
            role=opt_ref,
            entities=refs,
            step=opt_ref,
            end_step=opt_ref,
            t_start=opt_ref,
            t_end=opt_ref,
            scheduled=flag,
            parameters={"type": "array", "items": param},
        ),
        relations=rules(source=ref, target=ref, label=ref, meaning=meanings, id_prefix=text),
        outcomes=rules(name=ref, value=ref, step=opt_ref),
        variants=_nullable(_obj(table=text, alternative=text, of=text, omitted=text, omitted_prefix=text)),
        ignored={"type": "array", "items": _obj(path=text, reason=text)},
    )
    return {**schema, "$defs": defs}


REFERENCE = """THE READING PLAN (JSON; every field is present, null or [] when unused):
{
  "records": {"table": T, "id": FIELD or "" (the row number), "join": [{"table": T2, "on": KEY}]},
     // what one record is; joined tables are merged into it by their top-level fields
  "episodes": {"key": REF or null (one record = one episode), "time_model": "continuous"|"timestamped"|"ordinal",
               "time_unit": "s" or null, "split": REF, "document": REF (a document id), "context": [{"name": N, "ref": REF}]},
  "entities":     [{"each": ITER, "id": REF, "kind": REF, "name": REF}],
  "steps":        [{"each": ITER, "id": REF, "index": REF, "t": REF (numeric time), "timestamp": REF (a date-time),
                    "observed": true ONLY if the source itself marks these steps as the part shown or given as input,
                    with the later steps kept apart (e.g. an "input" list beside a "future" list); its last step becomes
                    the cutoff. Ordinary measurements are not "observed": use false}],
  "observations": [{"each": ITER, "entity": REF, "quantity": REF, "value": REF, "unit": REF, "frame": REF, "step": REF (a step id)}],
  "events":       [{"each": ITER, "id": REF (default: the type for a record rule; the item's position for a list rule),
                    "id_prefix": "", "type": REF, "label": REF, "role": REF, "entities": [REF], "step": REF, "end_step": REF,
                    "t_start": REF, "t_end": REF, "scheduled": bool,
                    "parameters": [{"each": ".", "name": REF, "value": REF, "unit": REF, "frame": REF, "entity": REF}]}],
  "relations":    [{"each": ITER, "source": REF (an event id), "target": REF, "label": REF, "id_prefix": "" (the events' id_prefix),
                    "meaning": [{"label": "dataset label", "meaning": "before"|"overlap"|"concurrent"|"unrelated"}]}],
  "outcomes":     [{"each": ITER, "name": REF, "value": REF, "step": REF}],
  "variants":     null or {"table": T, "alternative": COLUMN, "of": COLUMN, "omitted": COLUMN, "omitted_prefix": ""},
     // a table declaring that one record is a re-run of another with one intervention left out
  "ignored":      [{"path": FIELD PATH, "reason": why it is deliberately not read}]
}
Every rule also has "table": null and "on": null. To read facts kept in ANOTHER table (one record, many rows: a run's
events in an events table), set "table": T2 and "on": KEY (a column both tables have); each T2 row whose KEY equals the
record's KEY is then an item, and ITER selects within that row ("" = the row itself). Use "join" only for a table with
one row per record.
ITER selects the items a rule reads, from the record root: "" = the record itself (a table row), "/a/b/*" = every
item of list b, "/a/*/c/*" = nested lists ('*' also takes every value of an object).
REF says where a value is, relative to the current item: "field", "sub/field", "../field" (the enclosing item one
'*' up), "/a/b" (from the record root), "@key" (the key under which the current '*' item is held: an object's
field name, such as a sensor's name in {"sensors": {"north": [...]}}, or a list position), "../@key" (that of the
item one '*' up). Or an object {"path": ..., "const": null, "pattern": REGEX or null (take group
"group" of the first match), "group": 1, "map": [{"from": "value", "to": "new value"}] or null, "default": the value
for unmapped values or null}; or {"path": null, "const": VALUE, ...} for a fixed value (use constants only as
scaffolding, such as one entity standing for an actor the table implies, or a role).
Facts with the same id in one episode are merged; if they differ, that is an error. A relation label with no
meaning is an error: give every label a meaning, and say which ones you were unsure of.
Whether the values are the material itself or labels about documents is not yours to decide: TraceForge's rule
does that (documents linked -> labels)."""
