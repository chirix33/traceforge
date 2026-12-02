"""The reading as a tree: what each kind of fact is, how many were read, where from, with one real example.

Built only from what the Gate 1 card already uses (the card, the read dataset and the plan), with no
code for one dataset. A kind with nothing read is still in the tree, marked absent, so absence shows.
Episodes are listed capped; one episode's facts come from a second call (``episode``).

Every node: {id, label, kind, count, absent, read_from: [{text, example, location, facts}],
example, location, note, children, more, episode (an id to load lazily)}.
"""

from __future__ import annotations

import json
import threading
from collections import Counter, defaultdict
from typing import Any

from traceforge.ingest.card import describe_ref
from traceforge.review.packet import where_in_files
from traceforge.trace.model import Episode, TraceDataset

TYPES = 60        # children of one kind (event types, quantities, ...)
EPISODES = 50     # episodes listed at a time
FACTS = 50        # facts of one episode, in time order
ENTITIES = 30     # entities of one episode
RELATIONS = 20    # relations of one episode
NOT_READ = 80     # skipped fields
EXAMPLE = 200     # characters of an example

KINDS = [  # (fact kind in the dataset, plain label, singular)
    ("entities", "Entities", "entity"),
    ("steps", "Time points", "time point"),
    ("events", "Events", "event"),
    ("observations", "Readings", "reading"),
    ("relations", "Relations", "relation"),
    ("outcomes", "Outcomes", "outcome"),
]

_lock = threading.Lock()
_cache: dict[str, dict[str, Any]] = {}


def _node(id: str, label: str, kind: str, count: int | None = None, **extra: Any) -> dict[str, Any]:
    n = {"id": id, "label": label, "kind": kind, "count": count, "absent": count == 0, "children": [], "more": 0}
    n.update({k: v for k, v in extra.items() if v not in (None, [], "")})
    return n


def _example(fact: Any, ds: TraceDataset) -> tuple[str, str | None]:
    shown = fact.model_dump(mode="json", exclude={"origin", "evidence"}, exclude_defaults=True)
    text = json.dumps(shown, default=str, ensure_ascii=False)
    text = text if len(text) <= EXAMPLE else text[:EXAMPLE] + "..."
    pointer = getattr(fact, "origin", None) or (fact.evidence[0] if getattr(fact, "evidence", None) else None)
    location = where_in_files(pointer, ds.sources.get(pointer.source_id)) if pointer is not None else None
    return text, location


def _with_example(node: dict[str, Any], fact: Any, ds: TraceDataset) -> dict[str, Any]:
    node["example"], loc = _example(fact, ds)
    if loc:
        node["location"] = loc
    return node


def _capped(parent: dict[str, Any], children: list[dict[str, Any]], cap: int) -> dict[str, Any]:
    parent["children"] = children[:cap]
    parent["more"] = max(0, len(children) - cap)
    return parent


def _name(ds: TraceDataset, term: str) -> str:
    readable = ds.vocabulary.get(term)
    return f"{term} ({readable})" if readable and readable != term else term


def _groups(ds: TraceDataset, kind: str, key) -> dict[str, list[Any]]:
    out: dict[str, list[Any]] = defaultdict(list)
    for e in ds.episodes:
        for f in getattr(e, kind):
            out[key(f)].append(f)
    return dict(sorted(out.items(), key=lambda kv: (-len(kv[1]), kv[0])))


def _events(ds: TraceDataset, parent: dict[str, Any]) -> list[dict[str, Any]]:
    kids = []
    for t, facts in _groups(ds, "events", lambda f: f.type).items():
        labels = Counter(f.label for f in facts if f.label)
        params = Counter((p.name, p.unit) for f in facts for p in f.parameters)
        roles = Counter(f.role.value for f in facts)
        node = _node(f"events/{t}", _name(ds, t), "type", len(facts))
        carries = [
            _node(f"events/{t}/label", "Label", "field", sum(labels.values()),
                  note=", ".join(f"{k!r}" for k, _ in labels.most_common(3)) or "none"),
            _node(f"events/{t}/start", "Start", "field", sum(1 for f in facts if f.t_start is not None or f.step_id)),
            _node(f"events/{t}/end", "End", "field", sum(1 for f in facts if f.t_end is not None or f.end_step_id)),
            _node(f"events/{t}/entities", "Entities involved", "field", sum(1 for f in facts if f.entity_ids)),
        ]
        for (name, unit), n in params.most_common(TYPES):
            carries.append(_node(f"events/{t}/param/{name}/{unit}", f"Parameter {name}" + (f" ({unit})" if unit else ""), "field", n))
        if not params:
            carries.append(_node(f"events/{t}/param", "Parameters", "field", 0))
        node["note"] = ", ".join(f"{k} {v}" for k, v in roles.items()) if len(roles) > 1 or "occurrence" not in roles else None
        kids.append(_with_example(_capped(node, carries, TYPES + 5), facts[0], ds))
    return kids


def _by(ds: TraceDataset, kind: str, key, label, prefix: str) -> list[dict[str, Any]]:
    return [_with_example(_node(f"{prefix}/{k}", label(k, facts), "type", len(facts)), facts[0], ds)
            for k, facts in _groups(ds, kind, key).items()]


def build(card: Any, ds: TraceDataset, plan: Any) -> dict[str, Any]:
    eps = ds.episodes
    E = plan.episodes
    rules = defaultdict(list)
    for r in card.rules:
        rules[r.kind].append({"text": f"Rule {r.number}: {r.reads}" if r.number else r.reads, "example": r.example, "location": r.location, "facts": r.facts,
                              "rule": {"kind": r.kind, "number": r.number} if r.number else None})
    root = _node("dataset", ds.dataset_id, "dataset", len(eps), note=f"domain {ds.domain}")

    # episodes
    choice = dict(card.choices)
    episodes = _node("episodes", "Episodes", "kind", len(eps), note=choice.get("What an episode is"))
    episodes["children"] = [
        _node("episodes/key", "What makes one episode", "field", len(eps), read_from=[{"text": f"all records with the same {describe_ref(E.key)}" if E.key else "one record each"}]),
        _node("episodes/time", "Time", "field", None, note=choice.get("Time")),
        _node("episodes/split", "Split", "field", sum(1 for e in eps if e.split) if E.split else 0,
              read_from=[{"text": describe_ref(E.split)}] if E.split else [], note=choice.get("Split") if E.split else None),
        _capped(_node("episodes/context", "Context fields", "field", len(E.context)),
                [_node(f"episodes/context/{k}", k, "field", None, read_from=[{"text": describe_ref(v)}]) for k, v in E.context.items()], TYPES),
        _capped(_node("episodes/list", "Episode list", "list", len(eps), note="Open one to see its facts in time order."),
                [episode_stub(e) for e in eps], EPISODES),
    ]
    root["children"].append(episodes)

    # the kinds of fact
    for kind, label, _ in KINDS:
        facts = sum(len(getattr(e, kind)) for e in eps)
        node = _node(kind, label, "kind", facts, read_from=rules.get(kind, []))
        if facts == 0:
            node["note"] = "none in this dataset"
        elif kind == "events":
            _capped(node, _events(ds, node), TYPES)
        elif kind == "entities":
            _capped(node, _by(ds, kind, lambda f: f.kind, lambda k, fs: _name(ds, k), kind), TYPES)
        elif kind == "observations":
            _capped(node, _by(ds, kind, lambda f: f"{f.quantity}\x1f{f.unit or ''}",
                              lambda k, fs: k.split("\x1f")[0] + (f" ({k.split(chr(31))[1]})" if k.split("\x1f")[1] else "")
                              + f", on {len({f.entity_id for f in fs})} entit{'y' if len({f.entity_id for f in fs}) == 1 else 'ies'}", kind), TYPES)
        elif kind == "relations":
            _capped(node, _by(ds, kind, lambda f: f"{f.relation.value}\x1f{f.label}",
                              lambda k, fs: f"{k.split(chr(31))[1]} (means {k.split(chr(31))[0]})", kind), TYPES)
        elif kind == "outcomes":
            _capped(node, _by(ds, kind, lambda f: f.name, lambda k, fs: k, kind), TYPES)
        elif kind == "steps":
            node["note"] = f"{ds.episodes[0].time_model.value}" + (f", unit {eps[0].time_unit}" if eps and eps[0].time_unit else "")
        root["children"].append(node)

    # re-runs
    variants = [e for e in eps if e.variant_of]
    rerun = _node("variants", "Re-runs", "kind", len(variants),
                  read_from=[{"text": f"table {plan.variants.table}: the re-run's id in `{plan.variants.alternative}`, the original's in "
                                      f"`{plan.variants.of}`, the left-out event in `{plan.variants.omitted}`"}] if plan.variants else [])
    if not variants:
        rerun["note"] = "none in this dataset"
    else:
        _capped(rerun, [_node(f"variants/{e.id}", f"{e.id} leaves out {e.variant_of.omitted_intervention_id}", "item", None,
                              note=f"a re-run of {e.variant_of.of_episode_id}") for e in variants], EPISODES)
    root["children"].append(rerun)

    # not read
    ignored = card.extra.get("ignored", {})
    skipped = []
    for field, reason in card.not_read:
        d = ignored.get(field)
        counts = None
        if d:
            counts = f"empty on {d['rows'] - d['filled']:,} of {d['rows']:,} rows, a value on {d['filled']:,}"
            if d["values"]:
                counts += "; values: " + ", ".join(f"{v} ({n})" for v, n in d["values"])
        skipped.append(_node(f"not_read/{field}", field, "skipped", None, reason=reason or None, note=counts,
                             doubtful=bool(d and d.get("contradicted")) or None))
    root["children"].append(_capped(_node("not_read", "Not read", "kind", len(card.not_read),
                                          note=None if card.not_read else "every field is read"), skipped, NOT_READ))
    return root


def episode_stub(e: Episode) -> dict[str, Any]:
    n = sum(len(getattr(e, k)) for k, _, _ in KINDS if k != "steps")
    return _node(f"episode/{e.id}", e.id, "episode", n, episode=e.id, note="a re-run" if e.variant_of else None)


def _when(e: Episode):
    steps = {s.id: s for s in e.steps}

    def at(step_id: str | None, t: float | None = None) -> tuple[float, str]:
        if t is not None:
            return t, f"t {t:g}"
        s = steps.get(step_id) if step_id else None
        if s is None:
            return float("inf"), ""
        if s.t is not None:
            return s.t, f"t {s.t:g}"
        if s.timestamp is not None:
            return s.timestamp.timestamp(), s.timestamp.isoformat()
        return float(s.index), f"step {s.index}"
    return at


def _round(v: Any) -> Any:
    if isinstance(v, float):
        return float(f"{v:.6g}")
    return [_round(x) for x in v] if isinstance(v, list) else v


def _short(v: Any) -> str:
    """A value for a label: floats to 6 significant digits (the example keeps the full value)."""
    v = _round(v)
    s = json.dumps(v, default=str, ensure_ascii=False) if not isinstance(v, str) else v
    return s if len(s) <= 60 else s[:57] + "..."


def episode(ds: TraceDataset, episode_id: str) -> dict[str, Any]:
    e = next((x for x in ds.episodes if x.id == episode_id), None)
    if e is None:
        raise KeyError(episode_id)
    at = _when(e)
    node = episode_stub(e)
    node["note"] = "; ".join(x for x in [f"split {e.split}" if e.split else "", f"a re-run of {e.variant_of.of_episode_id}, leaving out {e.variant_of.omitted_intervention_id}" if e.variant_of else ""] if x) or None
    ents = [_node(f"{node['id']}/entity/{x.id}", f"{x.id}: {_name(ds, x.kind)}" + (f" ({x.name})" if x.name and x.name != x.id else ""), "item", None) for x in e.entities]
    timed = []
    for f in e.events:
        key, when = at(f.step_id, f.t_start)
        named = _name(ds, f.type)
        timed.append((key, f, f"event {named}" + (f", {_short(f.label)}" if f.label and f.label not in (f.type, named) else ""), when))
    for f in e.observations:
        key, when = at(f.step_id)
        timed.append((key, f, f"{f.quantity} of {f.entity_id} = {_short(f.value)}" + (f" {f.unit}" if f.unit else ""), when))
    for f in e.outcomes:
        key, when = at(f.step_id)
        timed.append((key, f, f"outcome {f.name} = {_short(f.value)}", when))
    timed.sort(key=lambda x: x[0])  # stable: facts with no time stay in the order they were read, after the timed ones
    facts = [_with_example(_node(f"{node['id']}/fact/{i}", f"{when}: {label}" if when else label, "fact", None), f, ds)
             for i, (_, f, label, when) in enumerate(timed)]
    untimed = sum(1 for x in timed if not x[3])
    rels = [_with_example(_node(f"{node['id']}/relation/{i}", f"{r.source_id} {r.label} {r.target_id} (means {r.relation.value})", "fact", None), r, ds)
            for i, r in enumerate(e.relations)]
    node["children"] = [
        _capped(_node(f"{node['id']}/entities", "Entities", "kind", len(e.entities)), ents, ENTITIES),
        _capped(_node(f"{node['id']}/facts", "Facts in time order", "kind", len(timed),
                      note=(f"{untimed} of them have no time and are listed in the order they were read" if untimed else None)), facts, FACTS),
        _capped(_node(f"{node['id']}/relations", "Relations", "kind", len(e.relations)), rels, RELATIONS),
    ]
    for c in node["children"]:
        if c["count"] == 0:
            c["note"] = "none in this episode"
    return node


def find(ds: TraceDataset, text: str) -> dict[str, Any]:
    """Episodes whose id holds ``text``, capped."""
    hits = [e for e in ds.episodes if text.lower() in e.id.lower()]
    return {"total": len(hits), "episodes": [episode_stub(e) for e in hits[:EPISODES]]}


def cached(key: str, make) -> dict[str, Any]:
    with _lock:
        hit = _cache.get(key)
    if hit is not None:
        return hit
    out = make()
    with _lock:
        if len(_cache) > 60:
            _cache.clear()
        _cache[key] = out
    return out
