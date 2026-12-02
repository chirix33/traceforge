"""The reading plan and the generic reader (Stage 1, design D1-D2, D8)."""

import json
from pathlib import Path

import pytest

from traceforge.ingest import load_bundle
from traceforge.ingest.plan import ReadingPlan, Ref, edited_elements, wire_schema
from traceforge.ingest.plan_reader import (
    PlanError,
    dead_paths,
    execute,
    iterate,
    plan_paths,
    resolve,
    summarize,
    unread_fields,
)
from traceforge.trace import validate_dataset
from traceforge.trace.model import EventRole, Severity, TemporalRelation

from test_ingest import write_bundle

PLANS = Path(__file__).parent / "fixtures" / "plans"
BUNDLES = Path(__file__).resolve().parents[1] / "bundles"


def _bundle(tmp_path, tables, files, documents=None):
    m = {"manifest_version": "1", "dataset_id": "t", "domain": "other", "tables": tables}
    if documents:
        m["documents"] = documents
    return load_bundle(write_bundle(tmp_path / "b", m, files))


def _runs(n=2):
    """Nested JSONL records: two horizons of one rollout share a key; their shared steps agree."""
    def rec(sid, horizon):
        states = [{"state_id": f"s{i}", "step_index": i, "timestamp": i * 0.1,
                   "measurements": [{"entity_id": "cart", "name": "x", "value": float(i), "unit": "m"}]}
                  for i in range(horizon)]
        return {"sample_id": sid, "meta": {"run": "r1", "split": "test"},
                "input": {"states": states[:1], "events": [{"event_id": "push", "type": "push", "start_time": 0.0}]},
                "reference": {"states": states[1:]}}
    return [rec(f"q{i}", 2 + i) for i in range(n)]


def _jsonl(rows):
    return "\n".join(json.dumps(r) for r in rows) + "\n"


NESTED_PLAN = {
    "records": {"table": "recs", "id": "sample_id"},
    "episodes": {"key": "meta/run", "time_model": "continuous", "time_unit": "s", "split": "/meta/split"},
    "entities": [{"each": "input/states/*/measurements/*", "id": "entity_id", "kind": {"const": "object"}}],
    "steps": [
        {"each": "/input/states/*", "id": "state_id", "index": "step_index", "t": "timestamp", "observed": True},
        {"each": "/reference/states/*", "id": "state_id", "index": "step_index", "t": "timestamp"},
    ],
    "observations": [
        {"each": "/input/states/*/measurements/*", "entity": "entity_id", "quantity": "name", "value": "value",
         "unit": "unit", "step": "../state_id"},
        {"each": "/reference/states/*/measurements/*", "entity": "entity_id", "quantity": "name", "value": "value",
         "unit": "unit", "step": "../state_id"},
    ],
    "events": [{"each": "/input/events/*", "id": "event_id", "type": "type", "t_start": "start_time",
                "role": {"path": "type", "map": {"push": "intervention"}, "default": "occurrence"},
                "entities": [{"const": "cart"}]}],
}


# ----------------------------------------------------------------------------- references and iterators

def test_iterate_and_climb():
    rec = {"a": [{"id": 1, "b": [{"v": 10}, {"v": 11}]}, {"id": 2, "b": [{"v": 20}]}]}
    got = [(p, resolve(Ref(path="v"), c, rec).value, resolve(Ref(path="../id"), c, rec).value)
           for p, c in iterate(rec, "/a/*/b/*")]
    assert got == [("/a/0/b/0", 10, 1), ("/a/0/b/1", 11, 1), ("/a/1/b/0", 20, 2)]
    assert [p for p, _ in iterate(rec, "")] == [""]
    assert list(iterate(rec, "/missing/*")) == []
    root = resolve(Ref(path="/a/1/id"), [("", rec)], rec)
    assert (root.value, root.pointer) == (2, "/a/1/id")


def test_pattern_map_default_const():
    rec = {"t": "T1566.001: Spearphishing", "kind": "scheduled_intervention", "other": "x"}
    chain = [("", rec)]
    assert resolve(Ref(path="t", pattern=r"^(T\d{4}(?:\.\d{3})?)"), chain, rec).value == "T1566.001"
    m = Ref.model_validate({"path": "kind", "map": [{"from": "scheduled_intervention", "to": "intervention"}], "default": "occurrence"})
    assert resolve(m, chain, rec).value == "intervention"
    assert resolve(m.model_copy(update={"path": "other"}), chain, rec).value == "occurrence"
    assert resolve(Ref(path="other", map={"y": "z"}), chain, rec).value == "x"  # no default: passes through
    c = resolve(Ref(const="adversary"), chain, rec)
    assert (c.value, c.pointer) == ("adversary", None)
    with pytest.raises(ValueError, match="exactly one"):
        Ref(path="a", const=1)


def test_wire_form_is_accepted_and_tolerant():
    """Maps, meanings, context and ignored as pair lists, every field present (null when unused),
    and iterator paths with or without the leading slash."""
    wire = {
        "records": {"table": "rows", "id": "", "join": []},
        "episodes": {"key": None, "time_model": "ordinal", "time_unit": None, "split": None, "document": None,
                     "context": [{"name": "setting", "ref": "about"}]},
        "entities": [], "steps": [], "observations": [], "outcomes": [],
        "events": [{"each": "", "id": None, "id_prefix": "", "type": "a", "label": None, "role": None, "entities": [],
                    "step": None, "end_step": None, "t_start": None, "t_end": None, "scheduled": False, "parameters": []}],
        "relations": [{"each": "", "source": "a", "target": "b", "label": "rel",
                       "meaning": [{"label": "NEXT", "meaning": "before"}]}],
        "variants": None,
        "ignored": [{"path": "note", "reason": "free text"}],
    }
    plan = ReadingPlan.model_validate(wire)
    assert plan.relations[0].meaning == {"NEXT": TemporalRelation.BEFORE}
    assert plan.ignored == {"note": "free text"} and plan.episodes.context["setting"].path == "about"
    assert ReadingPlan.model_validate({**wire, "entities": [{"each": "x/*", "id": "i", "kind": "k", "name": None}]}).entities[0].each == "/x/*"
    schema = wire_schema()
    assert schema["additionalProperties"] is False and set(schema["required"]) == set(schema["properties"])
    assert "cite" not in schema["properties"]  # not the agent's choice (Q3)


def test_cite_follows_the_rule_unless_a_person_overrides():
    base = {"records": {"table": "r"}, "episodes": {"time_model": "ordinal"}}
    assert ReadingPlan.model_validate(base).effective_cite == "evidence"
    with_docs = {**base, "episodes": {"time_model": "ordinal", "document": "report"}}
    assert ReadingPlan.model_validate(with_docs).effective_cite == "origin"
    overridden = ReadingPlan.model_validate({**with_docs, "cite": "evidence"})
    assert overridden.effective_cite == "evidence" and overridden.cite_overridden


def test_edited_elements_counts_leaves():
    a = ReadingPlan.model_validate(NESTED_PLAN)
    b = ReadingPlan.model_validate({**NESTED_PLAN, "episodes": {**NESTED_PLAN["episodes"], "key": None, "time_unit": "ms"}})
    assert edited_elements(a, a) == 0
    assert edited_elements(a, b) == 2


# ----------------------------------------------------------------------------- reading nested records

def test_nested_records_group_merge_and_cite_by_json_pointer(tmp_path):
    b = _bundle(tmp_path, [{"id": "recs", "path": "recs.jsonl"}], {"recs.jsonl": _jsonl(_runs())})
    ds = execute(b, ReadingPlan.model_validate(NESTED_PLAN))
    assert [e.id for e in ds.episodes] == ["r1"]
    ep = ds.episodes[0]
    assert [s.id for s in ep.steps] == ["s0", "s1", "s2"] and ep.declared_cutoff_step_id == "s0"
    assert ep.split == "test" and ep.time_unit == "s"
    assert len(ep.observations) == 3 and ep.events[0].role is EventRole.INTERVENTION
    assert any(f.code == "merged-repeat-steps" for f in ds.findings)  # the shared steps agreed
    # facts are gold and cite where they were read; the fullest record's pointers win
    obs = next(o for o in ep.observations if o.step_id == "s2")
    assert obs.evidence[0].source_id == "record:q1" and obs.evidence[0].path == "/reference/states/1/measurements/0/value"
    assert obs.origin is None
    src = ds.sources["record:q1"]
    assert src.origins[0].path == "recs.jsonl" and src.origins[0].rows == [2]
    assert not [f for f in validate_dataset(ds) if f.severity is Severity.ERROR]
    assert summarize(ds)["observations"] == 3


def test_conflicting_merge_names_records_and_suggests_variants(tmp_path):
    rows = _runs()
    rows[1]["reference"]["states"][0]["timestamp"] = 9.9  # s1 disagrees between the two records
    b = _bundle(tmp_path, [{"id": "recs", "path": "recs.jsonl"}], {"recs.jsonl": _jsonl(rows)})
    ds = execute(b, ReadingPlan.model_validate(NESTED_PLAN))
    err = next(f for f in ds.findings if f.code == "merge-conflict")
    assert err.severity is Severity.ERROR and "'q1'" in err.message and "'q0'" in err.message and "variants" in err.message


def test_one_record_read_twice_differently_is_not_called_a_merge(tmp_path):
    # the failed Qwen robot-arm run: the same events listed twice, read by two rules with different roles
    b = _bundle(tmp_path, [{"id": "recs", "path": "recs.jsonl"}], {"recs.jsonl": _jsonl(_runs(1))})
    rule = NESTED_PLAN["events"][0]
    twice = {**NESTED_PLAN, "events": [rule, {**rule, "role": {"const": "occurrence"}}]}  # the first rule says intervention
    ds = execute(b, ReadingPlan.model_validate(twice))
    codes = {f.code for f in ds.findings if f.severity is Severity.ERROR}
    assert "duplicate-fact" in codes and "merge-conflict" not in codes
    err = next(f for f in ds.findings if f.code == "duplicate-fact")
    assert "read twice from record 'q0'" in err.message


def test_variants_link_alternatives_to_their_base(tmp_path):
    rows = _runs()
    files = {"recs.jsonl": _jsonl(rows), "pairs.csv": "alt,parent,omitted\nq1,q0,push\n"}
    b = _bundle(tmp_path, [{"id": "recs", "path": "recs.jsonl"}, {"id": "pairs", "path": "pairs.csv"}], files)
    plan = ReadingPlan.model_validate({**NESTED_PLAN, "variants": {"table": "pairs", "alternative": "alt", "of": "parent", "omitted": "omitted"}})
    ds = execute(b, plan)
    eps = {e.id: e for e in ds.episodes}
    assert set(eps) == {"r1", "q1"}  # the alternative is its own episode
    assert eps["q1"].variant_of.of_episode_id == "r1" and eps["q1"].variant_of.omitted_intervention_id == "push"


def test_join_merges_tables_and_records_every_origin(tmp_path):
    files = {"a.jsonl": _jsonl([{"sid": "x", "v": 1}, {"sid": "y", "v": 2}]), "b.jsonl": _jsonl([{"sid": "y", "w": 5}])}
    b = _bundle(tmp_path, [{"id": "a", "path": "a.jsonl"}, {"id": "b", "path": "b.jsonl"}], files)
    plan = ReadingPlan.model_validate({
        "records": {"table": "a", "id": "sid", "join": [{"table": "b", "on": "sid"}]},
        "episodes": {"time_model": "ordinal"},
        "outcomes": [{"name": {"const": "w"}, "value": "w"}],
    })
    ds = execute(b, plan)
    assert any(f.code == "join-missing" and f.severity is Severity.ERROR for f in ds.findings)
    y = ds.sources["record:y"]
    assert [o.path for o in y.origins] == ["a.jsonl", "b.jsonl"] and y.origins[1].keys == ["w"]
    assert next(e for e in ds.episodes if e.id == "y").outcomes[0].value == 5


def test_duplicate_record_ids_are_errors(tmp_path):
    b = _bundle(tmp_path, [{"id": "a", "path": "a.jsonl"}], {"a.jsonl": _jsonl([{"sid": "x"}, {"sid": "x"}])})
    ds = execute(b, ReadingPlan.model_validate({"records": {"table": "a", "id": "sid"}, "episodes": {"time_model": "ordinal"}}))
    assert [f.code for f in ds.findings if f.severity is Severity.ERROR] == ["duplicate-record"]


def test_missing_table_is_a_plan_error(tmp_path):
    b = _bundle(tmp_path, [{"id": "a", "path": "a.jsonl"}], {"a.jsonl": _jsonl([{"x": 1}])})
    with pytest.raises(PlanError, match="no table 'nope'"):
        execute(b, ReadingPlan.model_validate({"records": {"table": "nope"}, "episodes": {"time_model": "ordinal"}}))


# ----------------------------------------------------------------------------- reading flat tables

TABLE_PLAN = {
    "records": {"table": "rel", "id": ""},
    "episodes": {"key": "doc", "time_model": "ordinal", "document": "doc"},
    "events": [
        {"type": {"path": "a", "pattern": r"^(E\d+)"}, "label": {"path": "a", "pattern": r"^E\d+: (.*)$"}},
        {"type": {"path": "b", "pattern": r"^(E\d+)"}},
    ],
    "relations": [{"source": {"path": "a", "pattern": r"^(E\d+)"}, "target": {"path": "b", "pattern": r"^(E\d+)"},
                   "label": "rel", "meaning": {"NEXT": "before"}}],
}


def test_table_rows_cite_cells_and_label_documents(tmp_path):
    files = {"rel.csv": "doc,a,b,rel,comment\nd1,E1: open,E2,NEXT,\nd1,E2: run,E3,next,ok\nd2,E1: open,E2,LATER,\n",
             "docs/d1.md": "text one", "docs/d2.md": "text two", "docs/d3.md": "unused"}
    b = _bundle(tmp_path, [{"id": "rel", "path": "rel.csv"}], files, documents=[{"path": "docs", "pattern": "*.md"}])
    ds = execute(b, ReadingPlan.model_validate(TABLE_PLAN))
    eps = {e.id: e for e in ds.episodes}
    d1 = eps["d1"]
    assert d1.source_ids == ["table:rel", "d1"] and set(ds.sources) == {"table:rel", "d1", "d2"}
    assert [r.label for r in d1.relations] == ["NEXT", "next"]  # labels kept verbatim, matched without case
    e1 = next(e for e in d1.events if e.id == "E1")
    # documents attached -> the values are labels about them: origin, not evidence (Q3)
    assert e1.evidence == [] and (e1.origin.kind, e1.origin.row, e1.origin.column) == ("table_cell", 0, "a")
    assert e1.label == "open"
    codes = {f.code: f.severity for f in ds.findings}
    assert codes["unknown-relation"] is Severity.ERROR and codes["unused-document"] is Severity.WARNING
    assert unread_fields(b, ReadingPlan.model_validate(TABLE_PLAN)) == ["/comment"]
    ignoring = ReadingPlan.model_validate({**TABLE_PLAN, "ignored": {"comment": "reviewer notes"}})
    assert unread_fields(b, ignoring) == []


def test_an_event_with_a_constant_type_cites_the_cell_of_its_id(tmp_path):
    files = {"rel.csv": "doc,a,b,rel\nd1,E1,E2,NEXT\n", "docs/d1.md": "text"}
    b = _bundle(tmp_path, [{"id": "rel", "path": "rel.csv"}], files, documents=[{"path": "docs", "pattern": "*.md"}])
    plan = ReadingPlan.model_validate({**TABLE_PLAN, "events": [{"id": "a", "type": {"const": "mention"}}]})
    e = execute(b, plan).episodes[0].events[0]
    assert (e.id, e.type, e.origin.row, e.origin.column) == ("E1", "mention", 0, "a")


def test_pattern_mismatch_and_missing_document_are_errors(tmp_path):
    files = {"rel.csv": "doc,a,b,rel\nd9,oops,E2,NEXT\n"}
    b = _bundle(tmp_path, [{"id": "rel", "path": "rel.csv"}], files)
    ds = execute(b, ReadingPlan.model_validate(TABLE_PLAN))
    errors = {f.code for f in ds.findings if f.severity is Severity.ERROR}
    assert {"pattern-mismatch", "missing-document"} <= errors


def test_dead_paths_plan_paths_and_sampling(tmp_path):
    rows = [{**r, "meta": {"run": f"r{i}", "split": "test"}} for i, r in enumerate(_runs(6))]
    b = _bundle(tmp_path, [{"id": "recs", "path": "recs.jsonl"}], {"recs.jsonl": _jsonl(rows)})
    plan = ReadingPlan.model_validate({**NESTED_PLAN, "outcomes": [{"each": "/nothing/*", "name": "n", "value": "v"}]})
    assert dead_paths(b, plan) == ["outcomes[0]: each '/nothing/*' selects nothing"]
    paths = plan_paths(plan)
    assert "/input/states/*/state_id" in paths and "/meta/run" in paths and "/reference/states/*/measurements/*/value" in paths
    full = execute(b, plan)
    sample = execute(b, plan, max_episodes=2)
    assert len(full.episodes) == 6 and len(sample.episodes) == 2
    assert any(f.code == "sampled" for f in sample.findings)


# ----------------------------------------------------------------------------- golden: hand plans reproduce the adapters

@pytest.mark.parametrize(
    "name", ["chronocti-eval", "simphysqa-examples", "simphysqa-spq02-pairs", "simphysqa-robotic_arm-test_id", "simglucose-t1d",
             "h2-sim-events"]
)
def test_hand_plans_reproduce_the_adapters(name):
    if not (BUNDLES / name).exists():
        pytest.skip(f"bundle {name} not present")
    from traceforge.adapters import get_adapter
    from traceforge.ingest import MappingEdits
    from traceforge.ingest.plan_score import compare

    b = load_bundle(BUNDLES / name)
    gold = get_adapter(b.manifest.adapter).map(b, MappingEdits())
    plan = ReadingPlan.model_validate_json((PLANS / f"{name}.json").read_text(encoding="utf-8"))
    s = compare(gold, execute(b, plan))
    assert s["episodes"]["gold"] == s["episodes"]["pred"] == s["episodes"]["aligned"]
    assert set(s["episode_fields"].values()) == {f"{s['episodes']['gold']}/{s['episodes']['gold']}"}
    for kind in ("steps", "observations", "relations", "outcomes", "entities"):
        assert s["facts"][kind]["precision"] == s["facts"][kind]["recall"] == 1.0, kind
    assert s["facts"]["events_core"]["precision"] == 1.0  # SimPhysQA's law-derived events are the known gap (Q6)
    assert s["errors"] == 0 and s["verdicts_match"] == s["families"] == 5
    num, den = s["observation_pointers_same"].split("/")
    assert num == den
