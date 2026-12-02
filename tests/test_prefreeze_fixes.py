"""Regression tests for the pre-freeze audit's findings (docs/review/pre-freeze-audit.md).

Most use the made-up bundles in tests/fixtures/synth/, each read by its own reading plan
(manifest adapter "plan:reading_plan.json"). Each test names the finding it covers.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from traceforge.capability import Status
from traceforge.describe import DescribeOptions
from traceforge.ingest import ingest
from traceforge.items import ItemOptions
from traceforge.run import Action, FamilyApproval, Gate1Request, Gate2Request, Pipeline, RunStore, weaknesses
from traceforge.trace.model import Severity

SYNTH = Path(__file__).parent / "fixtures" / "synth"
BY = "tester"
TEMPLATE = DescribeOptions(provider="template", model="template-v1")


def codes(findings, severity=None):
    return {f.code for f in findings if severity is None or f.severity is severity}


def errors(findings):
    return [f for f in findings if f.severity is Severity.ERROR]


def copy(name: str, tmp_path: Path) -> Path:
    dst = tmp_path / name
    shutil.copytree(SYNTH / name, dst)
    return dst


def through_describe(bundle: Path, tmp_path: Path):
    """Ingest, approve every available family, freeze, build the language and template descriptions."""
    p = Pipeline(RunStore(tmp_path / "runs"))
    run = p.start(bundle, actor=BY)
    run = p.gate1(run.id, Gate1Request(action=Action.APPROVE, decided_by=BY, review_digest=run.review_digest))
    run, report, digest = p.build_report(run.id)
    approvals = [FamilyApproval(family=v.family, acknowledged_weaknesses=[w.id for w in weaknesses(v)], acknowledged_caveats=bool(v.caveats))
                 for v in report.families if v.status is not Status.UNSUPPORTED]
    run = p.gate2(run.id, Gate2Request(action=Action.APPROVE, decided_by=BY, report_digest=digest, families=approvals))
    run = p.freeze(run.id, actor=BY)
    p.language(run.id, actor=BY)
    run, described = p.describe(run.id, TEMPLATE, actor=BY)
    return p, run, report, described


def items_of(p, run, options=None):
    set_id = next(iter(p.descriptions(run.id)))
    return p.items(run.id, set_id, options or ItemOptions(max_per_episode=10), actor=BY)[1]


def write_series_bundle(root: Path, entity: str, values=None) -> Path:
    """A small JSONL bundle: one record per run, a list of readings, read by a bundled plan."""
    root.mkdir(parents=True)
    values = values or (lambda r, k: round(1.5 + 0.25 * k + r, 3))
    recs = [{"id": f"run{r}", "split": "train", "series": [{"t": k, "y": values(r, k)} for k in range(12)]} for r in range(3)]
    (root / "runs.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs), encoding="utf-8")
    plan = {
        "records": {"table": "runs", "id": "id"},
        "episodes": {"key": None, "time_model": "continuous", "time_unit": "s", "split": "split"},
        "entities": [{"each": "", "id": {"const": entity}, "kind": {"const": "patient"}}],
        "steps": [{"each": "/series/*", "id": "t", "t": "t"}],
        "observations": [{"each": "/series/*", "entity": {"const": entity}, "quantity": {"const": "glucose_2h"}, "value": "y",
                          "unit": {"const": "mg/dL"}, "step": "t"}],
    }
    (root / "reading_plan.json").write_text(json.dumps(plan), encoding="utf-8")
    manifest = {"manifest_version": "1", "dataset_id": "series", "domain": "other", "adapter": "plan:reading_plan.json",
                "tables": [{"id": "runs", "path": "runs.jsonl"}]}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


# ------------------------------------------------------------------ B6: digits inside names


def test_b6_digits_inside_names_are_not_read_as_numbers(tmp_path):
    # simglucose names patients "adolescent#001": the template was rejected on 30 of 30 episodes
    p, run, _, described = through_describe(write_series_bundle(tmp_path / "b", "adolescent#001"), tmp_path)
    assert {e.status for e in described.episodes.values()} == {"accepted"}


def test_b6_a_number_that_is_not_in_the_record_is_still_refused(tmp_path):
    from traceforge.describe.validate import _names_with_digits, _without_names

    assert _without_names("adolescent#001 is 2.5 at 3 s", ["adolescent#001"]).split() == ["is", "2.5", "at", "3", "s"]
    p, run, _, described = through_describe(write_series_bundle(tmp_path / "b", "adolescent#001"), tmp_path)
    projection = next(iter(described.episodes.values()))
    from traceforge.describe.validate import check

    attempt = projection.attempts[-1]
    tampered = attempt.response_text.replace("is 1.5 mg/dL", "is 9.75 mg/dL", 1)
    assert tampered != attempt.response_text
    from traceforge.describe.projection import build_projection

    _, views = p.frozen(run.id)
    view = next(iter(views.values()))
    proj = build_projection(view, {}, TEMPLATE)
    assert "adolescent#001" in _names_with_digits(proj)
    problems = check(proj, tampered)[1]
    assert any("number 9.75 is not in any bound fact" in x for x in problems)


# ------------------------------------------------------------------ S9: text readings in a numeric series


def test_s9_text_readings_in_a_numeric_series_do_not_crash_the_validator(tmp_path):
    # messy-aware holds "n/a" and "21,5" among the numbers: describe raised ValueError on float('n/a')
    p, run, _, described = through_describe(copy("messy-aware", tmp_path), tmp_path)
    assert {e.status for e in described.episodes.values()} == {"accepted"}


# ------------------------------------------------------------------ S2: naive and zoned times in one episode


def test_s2_naive_and_zoned_times_are_compared_as_utc_with_a_warning(tmp_path):
    res = ingest(copy("messy-mixed-tz", tmp_path))  # raised TypeError: can't compare offset-naive and offset-aware datetimes
    assert "naive-and-zoned-times" in codes(res.findings, Severity.WARNING)
    assert res.ok
    p, run, report, described = through_describe(copy("messy-mixed-tz", tmp_path / "again"), tmp_path / "again")
    assert run.state.value == "described"


def test_s2_naive_times_never_depend_on_this_computers_time_zone(monkeypatch):
    from datetime import datetime

    from traceforge.trace.timeline import as_utc

    assert as_utc(datetime(2026, 1, 1, 12, 0)).timestamp() == 1767268800.0


def write_plan_bundle(root: Path, files: dict[str, str], tables: list[dict], plan: dict) -> Path:
    root.mkdir(parents=True)
    for name, text in files.items():
        (root / name).write_text(text, encoding="utf-8")
    (root / "reading_plan.json").write_text(json.dumps(plan), encoding="utf-8")
    manifest = {"manifest_version": "1", "dataset_id": "x", "domain": "other", "adapter": "plan:reading_plan.json", "tables": tables}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


# ------------------------------------------------------------------ B3: CSV numbers


def test_b3_csv_numbers_are_read_as_numbers_and_questions_are_built(tmp_path):
    # tidy-csv read every value as text ("1.5"): the report said supported, then 0 items were built
    res = ingest(SYNTH / "tidy-csv")
    values = [o.value for e in res.dataset.episodes for o in e.observations]
    assert values and all(isinstance(v, float) for v in values)
    assert "csv-number-cells" in codes(res.findings, Severity.INFO)
    p, run, report, _ = through_describe(copy("tidy-csv", tmp_path), tmp_path)
    counts = {f: row["items"] for f, row in items_of(p, run).counts().items()}
    assert counts["direct"] > 0 and counts["predictive"] > 0


def test_b3_ids_and_labels_in_a_csv_keep_their_text(tmp_path):
    plan = {"records": {"table": "t", "id": ""}, "episodes": {"key": "run", "time_model": "continuous", "time_unit": "s"},
            "entities": [{"each": "", "id": "code", "kind": {"const": "x"}}], "steps": [{"each": "", "id": "t", "t": "t"}],
            "observations": [{"each": "", "entity": "code", "quantity": {"const": "v"}, "value": "v", "step": "t"}]}
    root = write_plan_bundle(tmp_path / "b", {"t.csv": "run,t,code,v\n007,0,1.50,2\n007,1,1.50,3.25\n"}, [{"id": "t", "path": "t.csv"}], plan)
    (ep,) = ingest(root).dataset.episodes
    assert ep.id == "007" and {e.id for e in ep.entities} == {"1.50"}  # ids and names stay as written
    assert sorted(o.value for o in ep.observations) == [2, 3.25]
    assert all(isinstance(o.value, (int, float)) for o in ep.observations)


def test_b3_a_record_whose_only_readings_are_text_is_not_reported_as_askable(tmp_path):
    from traceforge.capability import build_report

    recs = [{"id": f"r{k}", "log": [{"t": i, "state": ["on", "off"][i % 2]} for i in range(6)]} for k in range(2)]
    plan = {"records": {"table": "r", "id": "id"}, "episodes": {"time_model": "continuous", "time_unit": "s"},
            "entities": [{"id": {"const": "lamp"}, "kind": {"const": "lamp"}}], "steps": [{"each": "/log/*", "id": "t", "t": "t"}],
            "observations": [{"each": "/log/*", "entity": {"const": "lamp"}, "quantity": {"const": "state"}, "value": "state", "step": "t"}]}
    root = write_plan_bundle(tmp_path / "b", {"r.jsonl": "".join(json.dumps(r) + "\n" for r in recs)}, [{"id": "r", "path": "r.jsonl"}], plan)
    report = build_report(ingest(root).dataset)
    direct = next(v for v in report.families if v.family.value == "direct")
    assert direct.status is Status.UNSUPPORTED and "all text" in direct.requirements[0].example_failure


# ------------------------------------------------------------------ B4: readings of the record itself


def test_b4_a_wide_table_with_several_value_columns_reads_every_column():
    # wide-csv/wide-xlsx: two observation rules on one row gave the same id: duplicate-fact on every row
    for name in ("wide-csv", "wide-xlsx"):
        res = ingest(SYNTH / name)
        assert not errors(res.findings)
        ep = res.dataset.episodes[0]
        assert {o.quantity for o in ep.observations} == {"temperature", "pressure"}
        assert len(ep.observations) == 2 * len(ep.steps)
        assert all(o.id == f"{o.entity_id}|{o.quantity}|{o.step_id}" for o in ep.observations)


def test_b4_one_reading_per_line_is_read_whole():
    # tidy-long: every line's observation had the id "": merge-conflict, and 5 of 900 readings were left
    res = ingest(SYNTH / "tidy-long")
    assert not errors(res.findings)
    assert sum(len(e.observations) for e in res.dataset.episodes) == 900


def test_b4_two_lines_giving_one_series_two_values_at_one_step_are_a_conflict(tmp_path):
    root = copy("tidy-long", tmp_path)
    lines = (root / "tidy.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    lines.append(json.dumps({**first, "value": first["value"] + 1}))
    (root / "tidy.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    found = [f for f in ingest(root).findings if f.code == "merge-conflict"]
    assert len(found) == 1 and f"{first['entity']}|{first['quantity']}|{first['time']}" in found[0].message


def test_b4_a_list_rule_keeps_its_item_ids():
    ep = ingest(SYNTH / "no-events").dataset.episodes[0]
    assert all(o.id.startswith("/series/") for o in ep.observations)  # unchanged: only whole-record rules changed


# ------------------------------------------------------------------ S3: a rule reads its own table; joins


def test_s3_a_one_to_many_join_is_refused_and_says_how_to_read_every_row():
    res = ingest(SYNTH / "join-many-json")  # read 4 events of 12, with no finding
    (f,) = [f for f in res.findings if f.code == "join-many"]
    assert f.severity is Severity.ERROR and '"table": "events"' in f.message and not res.ok


def test_s3_a_rule_that_names_its_own_table_reads_every_matching_row():
    res = ingest(SYNTH / "join-many-json-fixed")
    assert res.ok
    eps = res.dataset.episodes
    assert all(len(e.events) == 3 for e in eps) and len(eps) == 4
    (ptr,) = eps[0].events[0].evidence
    assert ptr.source_id == "table:events" and ptr.kind == "table_cell"
    assert res.dataset.sources["table:events"].data[ptr.row]["run"] == eps[0].id
    assert "table:events" in eps[0].source_ids


def test_s3_xlsx_rule_table_values_cite_their_own_sheet():
    # xlsx-multi: a joined sheet's values pointed at a column the records sheet does not have (bad-pointer)
    res = ingest(SYNTH / "xlsx-multi")
    assert res.ok, [f.message for f in errors(res.findings)]
    assert sum(len(e.events) for e in res.dataset.episodes) == 12
    assert {p.source_id for e in res.dataset.episodes for f in e.events for p in f.evidence} == {"table:events"}


def test_s3_the_gate1_card_says_in_words_which_rows_a_rule_reads():
    from traceforge.ingest import load_bundle
    from traceforge.ingest.card import build_card, render_card_text

    res = ingest(SYNTH / "xlsx-multi")
    text = render_card_text(build_card(load_bundle(SYNTH / "xlsx-multi"), res.plan, res.dataset, res.findings))
    assert "events rule 1: for each row of events whose `run_id` is the record's: type = `event`" in text


def test_s3_a_joined_csv_column_is_cited_in_the_joined_table(tmp_path):
    plan = {"records": {"table": "readings", "id": "", "join": [{"table": "runs", "on": "run"}]},
            "episodes": {"key": "run", "time_model": "continuous", "time_unit": "s"},
            "entities": [{"id": {"const": "m"}, "kind": {"const": "m"}}], "steps": [{"id": "t", "t": "t"}],
            "observations": [{"entity": {"const": "m"}, "quantity": {"const": "v"}, "value": "v", "step": "t"},
                             {"entity": {"const": "m"}, "quantity": {"const": "gain"}, "value": "gain"}],
            "events": [{"table": "events", "on": "run", "type": "event", "step": "t"}]}
    files = {"readings.csv": "run,t,v\nA,0,1.5\nA,1,2.5\nB,0,3\n", "runs.csv": "run,gain\nA,10\nB,20\n",
             "events.csv": "run,t,event\nA,1,kick\nB,0,kick\nC,0,lost\n"}
    tables = [{"id": "readings", "path": "readings.csv"}, {"id": "runs", "path": "runs.csv"}, {"id": "events", "path": "events.csv"}]
    res = ingest(write_plan_bundle(tmp_path / "b", files, tables, plan))
    assert res.ok, [f.message for f in errors(res.findings)]
    a = next(e for e in res.dataset.episodes if e.id == "A")
    gain = next(o for o in a.observations if o.quantity == "gain")
    assert gain.value == 10 and (gain.evidence[0].source_id, gain.evidence[0].row) == ("table:runs", 0)
    assert [e.type for e in a.events] == ["kick"]
    (unmatched,) = [f for f in res.findings if f.code == "unmatched-rows"]
    assert "1 of 3 rows of events" in unmatched.message


def test_s3_unread_fields_of_a_rule_table_are_named_and_can_be_ignored(tmp_path):
    from traceforge.ingest import load_bundle
    from traceforge.ingest.plan import ReadingPlan
    from traceforge.ingest.plan_reader import unread_fields

    root = copy("join-many-json-fixed", tmp_path)
    rows = [json.loads(x) for x in (root / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    (root / "events.jsonl").write_text("".join(json.dumps({**r, "note": "x"}) + "\n" for r in rows), encoding="utf-8")
    plan = ReadingPlan.model_validate_json((root / "reading_plan.json").read_text(encoding="utf-8"))
    bundle = load_bundle(root)
    assert unread_fields(bundle, plan) == ["events:/note"]
    assert unread_fields(bundle, plan.model_copy(update={"ignored": {"events:/note": "a free comment"}})) == []


def test_s3_the_wire_schema_stays_strict_and_a_wire_plan_with_nulls_parses():
    from traceforge.ingest.plan import ReadingPlan, wire_schema

    def strict(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node.get("additionalProperties") is False and set(node["required"]) == set(node["properties"])
            for v in node.values():
                strict(v)
        elif isinstance(node, list):
            for v in node:
                strict(v)

    schema = wire_schema()
    strict(schema)
    assert {"table", "on"} <= set(schema["properties"]["events"]["items"]["properties"])
    wire = {"records": {"table": "t", "id": "", "join": []},
            "episodes": {"key": None, "time_model": "ordinal", "time_unit": None, "split": None, "document": None, "context": []},
            "events": [{"each": "", "table": None, "on": None, "id": None, "id_prefix": "", "type": "x", "label": None, "role": None,
                        "entities": [], "step": None, "end_step": None, "t_start": None, "t_end": None, "scheduled": False, "parameters": []}]}
    assert ReadingPlan.model_validate(wire).events[0].table is None
    with pytest.raises(ValueError, match="needs both"):
        ReadingPlan.model_validate({"records": {"table": "t"}, "episodes": {"time_model": "ordinal"}, "events": [{"type": "x", "table": "e"}]})
    old = ReadingPlan.model_validate({"plan_version": "traceforge-reading-plan/1.0", "records": {"table": "t"}, "episodes": {"time_model": "ordinal"}})
    assert old.plan_version.endswith("1.0")


# ------------------------------------------------------------------ S4: @key, duplicate readings


def test_s4_at_key_names_each_sensor_by_the_key_it_is_held_under():
    ep = ingest(SYNTH / "dict-keyed").dataset.episodes[0]
    assert {e.id for e in ep.entities} == {"north", "south"}
    assert {o.entity_id for o in ep.observations} == {"north", "south"}


def test_s4_two_readings_of_one_series_at_one_step_are_flagged_and_never_asked(tmp_path):
    res = ingest(SYNTH / "dict-keyed-merged")  # both sensors read as one entity: two values per step, silently
    found = [f for f in res.findings if f.code == "duplicate-reading"]
    assert found and found[0].severity is Severity.WARNING and "@key" in found[0].message
    p, run, _, _ = through_describe(copy("dict-keyed-merged", tmp_path), tmp_path)
    items = items_of(p, run)
    dataset = p._frozen(p.store.load(run.id))[0]
    episodes = {e.id: e for e in dataset.episodes}
    asked = [(f.episode_id, f.key.removeprefix("observation:")) for i in items.items if i.kind in ("observation-readout", "future-readout")
             for f in i.private.answer_facts if f.key.startswith("observation:")]
    for eid, oid in asked:  # only where the two readings happen to agree (the first step: both start at the same value)
        o = next(x for x in episodes[eid].observations if x.id == oid)
        same = {x.value for x in episodes[eid].observations if (x.step_id, x.entity_id, x.quantity) == (o.step_id, o.entity_id, o.quantity)}
        assert same == {o.value}
    assert len(asked) < len(episodes) * 2  # most series-steps are skipped


def test_s4_at_key_of_a_list_item_is_its_position():
    from traceforge.ingest.plan import Ref
    from traceforge.ingest.plan_reader import iterate, resolve

    record = {"a": [{"x": 1}, {"x": 2}], "b": {"k1": {"y": 1}}}
    assert [resolve(Ref(path="@key"), chain, record).value for _, chain in iterate(record, "/a/*")] == ["0", "1"]
    ((_, chain),) = list(iterate(record, "/b/*"))
    assert resolve(Ref(path="@key"), chain, record).value == "k1"
    assert resolve(Ref(path="@key"), [("", record)], record) is None  # the record itself has no key


# ------------------------------------------------------------------ S5: declared tolerances


def test_s5_a_tolerance_that_applies_to_no_series_says_why():
    found = [f for f in ingest(SYNTH / "tol-mismatch").findings if f.code == "tolerance-unused"]
    messages = " | ".join(f.message for f in found)
    assert len(found) == 2 and all(f.severity is Severity.WARNING for f in found)
    assert "in m, not mm" in messages and "did you mean 'position'" in messages


def test_s5_a_metric_that_cannot_compare_the_values_blocks_gate1():
    res = ingest(SYNTH / "vector-tol")
    (f,) = [f for f in res.findings if f.code == "tolerance-metric"]
    assert f.severity is Severity.ERROR and "euclidean" in f.message and not res.ok


# ------------------------------------------------------------------ L1, L2, L7


def test_l1_a_reading_with_no_facts_cannot_pass_gate1_and_free_text_needs_labels():
    res = ingest(SYNTH / "text-only")
    (f,) = [f for f in res.findings if f.code == "no-facts"]
    assert f.severity is Severity.ERROR and "table of labels" in f.message and not res.ok


def test_l2_a_shared_id_names_the_kinds_that_share_it():
    found = [f for f in ingest(SYNTH / "ordinal-only").findings if f.code == "duplicate-id"]
    assert found and "event and step" in found[0].message and "id_prefix" in found[0].message
    assert ingest(SYNTH / "ordinal-fixed").ok


def test_l7_a_repeated_column_name_is_an_error_and_unnamed_columns_are_not(tmp_path):
    plan = {"records": {"table": "t", "id": ""}, "episodes": {"key": "run", "time_model": "continuous", "time_unit": "s"},
            "entities": [{"id": {"const": "m"}, "kind": {"const": "m"}}], "steps": [{"id": "t", "t": "t"}],
            "observations": [{"entity": {"const": "m"}, "quantity": {"const": "v"}, "value": "v", "step": "t"}]}
    root = write_plan_bundle(tmp_path / "b", {"t.csv": "run,t,v,v,,\nA,0,1,2,,\n"}, [{"id": "t", "path": "t.csv"}], plan)
    found = [f for f in ingest(root).findings if f.code == "duplicate-column"]
    assert len(found) == 1 and "'v'" in found[0].message and found[0].severity is Severity.ERROR


# ------------------------------------------------------------------ S1: "observed" on every step


def test_s1_marking_every_step_observed_is_flagged_because_nothing_is_left_to_predict(tmp_path):
    # the agent set observed: true on all steps in 3 of 3 made-up datasets and on H2: predictive was lost silently
    root = copy("no-events", tmp_path)
    plan = json.loads((root / "reading_plan.json").read_text(encoding="utf-8"))
    plan["steps"][0]["observed"] = True
    (root / "reading_plan.json").write_text(json.dumps(plan), encoding="utf-8")
    (f,) = [f for f in ingest(root).findings if f.code == "observed-whole-record"]
    assert f.severity is Severity.WARNING and "no predictive" in f.message
    assert "observed-whole-record" not in codes(ingest(SYNTH / "no-events").findings)


def test_s1_the_agents_reference_says_what_observed_means():
    from traceforge.ingest.agent import INSTRUCTIONS, PROMPT_VERSION

    assert PROMPT_VERSION == "stage1-prompt/1.1"
    assert "ONLY if the source itself marks these steps" in INSTRUCTIONS and "Ordinary measurements are not" in INSTRUCTIONS


# ------------------------------------------------------------------ S6: what the shapes tier shows


NAMES = ["Alice Smith", "Bob Jones", "Carol White", "Dan Brown", "Eve Black", "Fay Green"]


def test_s6_the_shapes_tier_never_names_the_people_of_a_small_table():
    from traceforge.ingest import load_bundle
    from traceforge.ingest.agent import task_text
    from traceforge.ingest.agent_tools import BundleTools

    tools = BundleTools(load_bundle(SYNTH / "names"), "shapes")
    plan = {"records": {"table": "p", "id": "patient"}, "episodes": {"time_model": "continuous", "time_unit": "d"},
            "entities": [{"id": "patient", "kind": {"const": "person"}}], "steps": [{"each": "/visits/*", "id": "t", "t": "t"}],
            "observations": [{"each": "/visits/*", "entity": "/patient", "quantity": {"const": "temp"}, "value": "temp", "step": "t"}],
            "outcomes": [{"name": {"const": "diagnosis"}, "value": "diagnosis"}],
            "relations": [{"each": "", "source": "patient", "target": "email", "label": "patient", "meaning": {"x": "before"}}]}
    outputs = [task_text(tools, None), tools.fields("p"), tools.values("p /patient"), tools.values("p /email"), tools.values("p /diagnosis"),
               tools.sample("p 0"), tools.try_plan(json.dumps(plan))]
    text = "\n".join(outputs)
    for secret in [*NAMES, "alice@clinic.example", "Alice", "Smith"]:
        assert secret not in text, secret
    assert '"flu"' in tools.values("p /diagnosis")  # a label every second patient shares is still named
    assert "person" in outputs[-1] and "temp" in outputs[-1]  # the plan's own constants are echoed


def test_s6_a_category_value_seen_once_is_shown_only_as_its_format(tmp_path):
    from traceforge.ingest import load_bundle
    from traceforge.ingest.agent_tools import BundleTools

    rows = [{"id": k, "kind": "pump"} for k in range(5)] + [{"id": 9, "kind": "Zoe's pump"}]
    root = write_plan_bundle(tmp_path / "b", {"r.jsonl": "".join(json.dumps(r) + "\n" for r in rows)}, [{"id": "r", "path": "r.jsonl"}],
                             {"records": {"table": "r", "id": "id"}, "episodes": {"time_model": "ordinal"}})
    shapes = BundleTools(load_bundle(root), "shapes").values("r /kind")
    assert '"pump": 5' in shapes and "Zoe" not in shapes and "seen once" in shapes
    assert "Zoe's pump" in BundleTools(load_bundle(root), "samples").values("r /kind")  # the samples tier shows examples


def test_s6_labels_that_recur_across_episodes_and_traceforges_own_words_stay_visible():
    from traceforge.ingest import load_bundle
    from traceforge.ingest.agent_tools import BundleTools
    from traceforge.ingest.plan import ReadingPlan

    tools = BundleTools(load_bundle(SYNTH / "text-docs"), "shapes")
    plan = ReadingPlan.model_validate_json((SYNTH / "text-docs" / "reading_plan.json").read_text(encoding="utf-8"))
    out = tools.try_plan(plan.model_dump_json())
    assert '"type": "alarm"' in out  # an event type three incidents share is a label, not an identity
    assert tools._masked("'before' relations form a cycle around 'Alice Smith'", {"before"}) == "'before' relations form a cycle around 'Aaa+ Aaa+'"


# ------------------------------------------------------------------ L5: the shapes tier's time axis


def test_l5_time_ranges_are_shown_only_for_the_profilers_time_candidates(tmp_path):
    from traceforge.ingest import load_bundle
    from traceforge.ingest.agent_tools import BundleTools

    recs = [{"id": f"r{k}", "log": [{"t": i * 0.5, "v": 7.0 + k} for i in range(6)], "pair": [{"x": 3.1 + k}, {"x": 9.4 + k}]} for k in range(3)]
    root = write_plan_bundle(tmp_path / "b", {"r.jsonl": "".join(json.dumps(r) + "\n" for r in recs)}, [{"id": "r", "path": "r.jsonl"}],
                             {"records": {"table": "r", "id": "id"}, "episodes": {"time_model": "ordinal"}})
    tools = BundleTools(load_bundle(root), "shapes")
    axis = tools.time("r /log/*/t")  # a real time axis keeps its range and gap
    assert "Typical gap between successive values: 0.5" in axis and "Each list starts between 0 and 0" in axis
    pair = tools.time("r /pair/*/x")  # never decreasing, but in lists of two: not a candidate, so no values
    assert "3.1" not in pair and "9.4" not in pair and "does not take this field for a time axis" in pair
    assert "9.4" in BundleTools(load_bundle(root), "samples").time("r /pair/*/x")


# ------------------------------------------------------------------ S7: cost caps for describe, link and the worked example


class PricedTemplate:
    """The template writer, billed as gpt-5.6-sol at 100k input + 10k output tokens per request ($0.60)."""

    provider, model, leaves_machine = "openai", "gpt-5.6-sol", True

    def __init__(self):
        from traceforge.describe.llm import TemplateWriter

        self.inner, self.requests = TemplateWriter(), 0

    def complete(self, request):
        self.requests += 1
        r = self.inner.complete(request)
        r.usage = {"input_tokens": 100_000, "output_tokens": 10_000}
        return r


def frozen_series(tmp_path, runs=5):
    p, run, _, _ = through_describe(write_series_bundle(tmp_path / "b", "pump-2"), tmp_path)
    return p, run


def test_s7_describe_stops_at_its_cost_cap_and_records_the_spend(tmp_path):
    from traceforge.run import DescribeInterrupted

    p, run = frozen_series(tmp_path)
    opts = DescribeOptions(provider="openai", model="gpt-5.6-sol", cost_cap_usd=1.0)
    client = PricedTemplate()
    with pytest.raises(DescribeInterrupted, match="cost cap"):
        p.describe(run.id, opts, actor=BY, consent_by="tester", client=client)
    sid = opts.set_id(__import__("traceforge.describe", fromlist=["PROMPT_VERSION"]).PROMPT_VERSION)
    kept = p.descriptions(run.id)[sid]
    assert len(kept.episodes) == 2 and kept.usd == pytest.approx(1.2)  # $0.60 an episode; the second crossed $1
    assert client.requests == 2
    # the cap is not part of the set id: a higher cap continues the same set
    more = opts.model_copy(update={"cost_cap_usd": 5.0})
    assert more.set_id("x") == opts.set_id("x")
    run, described = p.describe(run.id, more, actor=BY, consent_by="tester", client=PricedTemplate())
    assert len(described.episodes) == 3 and described.usd == pytest.approx(1.8)


def test_s7_linking_stops_at_its_cost_cap(tmp_path):
    from traceforge.link import LinkOptions
    from traceforge.run import LinkInterrupted

    p = Pipeline(RunStore(tmp_path / "runs"))
    run = p.start(copy("text-docs", tmp_path), actor=BY)
    run = p.gate1(run.id, Gate1Request(action=Action.APPROVE, decided_by=BY, review_digest=run.review_digest))
    from traceforge.describe.llm import LLMResponse

    class Billed:  # a reply that holds no links, billed $0.60 each
        provider, model, leaves_machine = "openai", "gpt-5.6-sol", True
        requests = 0

        def complete(self, request):
            self.requests += 1
            return LLMResponse('{"links": []}', self.model, "completed", {"input_tokens": 100_000, "output_tokens": 10_000})

    client = Billed()
    with pytest.raises(LinkInterrupted, match="cost cap"):
        p.link(run.id, LinkOptions(provider="openai", model="gpt-5.6-sol", cost_cap_usd=1.0), actor=BY, consent_by="tester", client=client)
    assert client.requests == 2  # $0.60 each: the second crossed $1.00 and was the last sent


def test_s7_a_cap_on_a_model_with_no_recorded_price_is_refused(tmp_path):
    p, run = frozen_series(tmp_path)
    opts = DescribeOptions(provider="ollama", model="gemma4:31b-cloud", cost_cap_usd=1.0)
    client = PricedTemplate()
    client.provider, client.model = "ollama", "gemma4:31b-cloud"
    with pytest.raises(ValueError, match="no recorded price"):
        p.describe(run.id, opts, actor=BY, consent_by="tester", client=client)
    assert client.requests == 0


def test_s7_the_capped_client_stops_before_the_request_past_the_cap():
    from traceforge.describe.cost import CappedClient, CostCapReached
    from traceforge.describe.llm import LLMRequest, LLMResponse

    class Billed:
        provider, model, leaves_machine = "openai", "gpt-5.6-sol", True
        sent = 0

        def complete(self, request):
            self.sent += 1
            return LLMResponse("{}", self.model, "completed", {"input_tokens": 100_000, "output_tokens": 10_000})

    inner = Billed()
    c = CappedClient(inner, {"input": 4.0, "cached_input": 0.4, "output": 20.0}, 1.0)
    req = LLMRequest(system="", user="", schema={}, max_tokens=10)
    c.complete(req)
    c.complete(req)  # $0.60, then $1.20: this one crosses the cap and is the last sent
    assert c.spent == pytest.approx(1.2) and inner.sent == 2
    with pytest.raises(CostCapReached, match="1.00"):
        c.complete(req)
    assert inner.sent == 2


# ------------------------------------------------------------------ S8: evidence that thinking happened


def test_s8_the_reading_agents_receipt_adds_up_the_reasoning_it_was_sent():
    from traceforge.describe.llm import LLMRequest, LLMResponse
    from traceforge.ingest.agent import _Metered

    class Thinking:
        provider, model, leaves_machine = "ollama", "gemma4:31b-cloud", True

        def complete(self, request):
            return LLMResponse('{"x": 1}', "gemma4:31b-cloud", "stop", {"input_tokens": 5, "output_tokens": 9, "reasoning_chars": 120})

    m = _Metered(Thinking(), None, 3.0)
    for _ in range(2):
        m.complete(LLMRequest(system="", user="", schema={}, max_tokens=10))
    assert m.usage.reasoning_chars == 240 and m.usage.requests == 2


def test_s8_the_local_server_reports_reasoning_it_returned_apart(monkeypatch):
    from traceforge.describe.llm import LLMRequest, LocalServerClient
    from test_ollama import Reply

    payload = {"model": "qwen", "id": "x", "choices": [{"finish_reason": "stop", "message": {"content": "{}", "reasoning_content": "thought"}}],
               "usage": {"prompt_tokens": 3, "completion_tokens": 4}}
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=None: Reply(payload))
    r = LocalServerClient("qwen", thinking=True).complete(LLMRequest(system="", user="", schema={}, max_tokens=10))
    assert r.usage["reasoning_chars"] == 7 and r.usage["prompt_tokens"] == 3


# ------------------------------------------------------------------ S10: the packet's size


def test_s10_long_records_are_shortened_in_the_packet_page_but_kept_whole_in_packet_json(tmp_path):
    from traceforge.review import Route
    from traceforge.review.render import APPENDIX_LIST, render_packet_html

    root = tmp_path / "b"
    write_series_bundle(root, "pump-2", values=lambda r, k: round(1.5 + 0.25 * k + r, 3))
    recs = [{"id": f"run{r}", "split": "train", "series": [{"t": k, "y": round(0.5 * k + r, 3)} for k in range(300)]} for r in range(3)]
    (root / "runs.jsonl").write_text("".join(json.dumps(x) + "\n" for x in recs), encoding="utf-8")
    p, run, _, _ = through_describe(root, tmp_path)
    set_id = next(iter(p.descriptions(run.id)))
    run, items = p.items(run.id, set_id, None, actor=BY)
    run, review, packet, _ = p.request_review(run.id, ItemOptions().set_id(set_id), Route.SELF_ATTESTED, BY)
    html = render_packet_html(packet)
    assert "Shortened for this page" in html and "packet.json holds the whole record" in html
    whole = sum(len(c.episode["observations"]) for i in packet.items for c in i.context)
    assert whole > APPENDIX_LIST * len(packet.items)  # packet.json (the model dump) still has every reading
    for i in packet.items:  # every fact a question rests on is still on the page
        for f in i.facts:
            key = f.ref.partition("#")[2].partition(":")[2]
            assert key in html
    assert review.packet_digest == packet.digest()  # the page is display only: the packet and its digest are unchanged


# ------------------------------------------------------------------ L3: the counterfactual prefix


def test_l3_readings_at_the_interventions_own_instant_are_not_part_of_the_shared_history():
    from traceforge.capability import build_report

    # paired: the heater's first effect shows in the reading at its onset (t = 10); before it the runs agree
    report = build_report(ingest(SYNTH / "paired").dataset)
    status = {v.family.value: v.status for v in report.families}
    assert status["counterfactual"] is Status.SUPPORTED and status["explanation"] is Status.SUPPORTED


def test_l3_a_prefix_that_differs_says_where_first(tmp_path):
    from traceforge.capability import build_report

    root = copy("paired", tmp_path)
    rows = [json.loads(x) for x in (root / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    for r in rows:
        if r["id"].endswith("-noheat"):
            r["series"][2]["temp"] += 0.5  # the re-run parts from its base at t = 2, before the heater
    (root / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    report = build_report(ingest(root).dataset)
    cf = next(v for v in report.families if v.family.value == "counterfactual")
    failure = next(r for r in cf.requirements if r.id == "prefix-matches").example_failure
    assert cf.status is Status.UNSUPPORTED
    assert "first: room temperature at 2 s" in failure and "in the base" in failure and "in the alternative" in failure


# ------------------------------------------------------------------ L6: package ids from content


def test_l6_the_same_content_packaged_by_two_runs_gets_the_same_id(tmp_path):
    from traceforge.package import verify_package

    ids = []
    for n in range(2):
        p, run = frozen_series(tmp_path / f"run{n}")
        set_id = next(iter(p.descriptions(run.id)))
        run, _ = p.items(run.id, set_id, None, actor=BY)
        run, package, folder = p.package(run.id, ItemOptions().set_id(set_id), draft=True, actor=f"person {n}")
        assert verify_package(folder) == []
        ids.append(package.package_id)
        receipts = json.loads((folder / "public" / "receipts.json").read_text(encoding="utf-8"))
        assert receipts["package"]["run_id"] == run.id  # the receipts still say which run made it
    assert ids[0] == ids[1]


def test_l6_a_package_made_by_the_earlier_version_still_verifies(tmp_path):
    from traceforge.package import verify_package
    from traceforge.package.build import _content_digest, _sha

    p, run = frozen_series(tmp_path)
    set_id = next(iter(p.descriptions(run.id)))
    run, _ = p.items(run.id, set_id, None, actor=BY)
    run, package, folder = p.package(run.id, ItemOptions().set_id(set_id), draft=True, actor=BY)
    # rewrite it as a 0.2.0 package: no identity file, the id named every file but the manifests
    (folder / "public" / "identity.json").unlink()
    files = {f"{h}/{q.relative_to(folder / h).as_posix()}": q.read_bytes() for h in ("public", "private")
             for q in (folder / h).rglob("*") if q.is_file() and q.name != "manifest.json"}
    old = "traceforge-package/0.2.0"
    pid = "draft-" + _content_digest(files, old)[:12]
    pub = {"manifest_version": old, "half": "public", "package_id": pid, "status": "draft",
           "files": {k.removeprefix("public/"): _sha(v) for k, v in files.items() if k.startswith("public/")}}
    raw = json.dumps(pub).encode()
    (folder / "public" / "manifest.json").write_bytes(raw)
    priv = {"manifest_version": old, "half": "private", "package_id": pid, "status": "draft", "public_manifest_sha256": _sha(raw),
            "files": {k.removeprefix("private/"): _sha(v) for k, v in files.items() if k.startswith("private/")}}
    (folder / "private" / "manifest.json").write_bytes(json.dumps(priv).encode())
    assert verify_package(folder) == []


# ------------------------------------------------------------------ B5: what was stored before keeps its digest


def test_b5_receipt_fields_never_change_what_a_stored_set_or_plan_is_identified_by():
    from datetime import UTC, datetime

    from traceforge.ingest.plan import ReadingPlan
    from traceforge.link import LinkOptions
    from traceforge.link.models import LinkSet

    base = dict(prompt_version="p", schema_sha256="s", source_digest="d", mapping_digest="m", started_at=datetime(2026, 1, 1, tzinfo=UTC))
    old = LinkSet(options=LinkOptions(provider="word-match", model="word-match-v1"), **base)
    new = LinkSet(options=LinkOptions(provider="word-match", model="word-match-v1", cost_cap_usd=2.0), code="1.0.0+abc", usd=0.5, **base)
    assert old.digest() == new.digest()

    plain = json.loads((SYNTH / "no-events" / "reading_plan.json").read_text(encoding="utf-8"))
    with_nulls = {**plain, "observations": [{**r, "table": None, "on": None} for r in plain["observations"]]}
    a, b = ReadingPlan.model_validate(plain), ReadingPlan.model_validate(with_nulls)
    assert a.digest() == b.digest()
    own_table = {**plain, "observations": [{**plain["observations"][0], "table": "series", "on": "id"}]}
    assert ReadingPlan.model_validate(own_table).digest() != a.digest()


def test_b5_every_run_event_and_receipt_names_the_code_that_made_it(tmp_path):
    from traceforge import code_sha256, code_stamp

    p, run, _, described = through_describe(write_series_bundle(tmp_path / "b", "pump-2"), tmp_path)
    assert {e.code for e in p.store.load(run.id).history} == {code_stamp()}
    assert described.code == code_stamp() and code_stamp().startswith("1.0.0+") and len(code_sha256()) == 64
