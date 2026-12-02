import copy
import json
from pathlib import Path

import pytest

from traceforge.ingest import ingest
from traceforge.trace import EventRole, Severity, validate_dataset

FIXTURES = Path(__file__).parent / "fixtures"
DRIVING = json.loads((FIXTURES / "simphysqa_driving.json").read_text(encoding="utf-8"))
ILLUSTRATIVE = json.loads((FIXTURES / "simphysqa_illustrative.json").read_text(encoding="utf-8"))


def make_bundle(root, records, pairs=None):
    root.mkdir()
    (root / "records.jsonl").write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    tables = [{"id": "records", "path": "records.jsonl"}]
    if pairs is not None:
        (root / "pairs.json").write_text(json.dumps(pairs), encoding="utf-8")
        tables.append({"id": "pairs", "path": "pairs.json"})
    manifest = {
        "manifest_version": "1",
        "dataset_id": "sim",
        "domain": "physics_simulation",
        "adapter": "simphysqa",
        "tables": tables,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def alternative_of(record):
    """A stand-in matched omission run: same prefix, intervention removed.
    Values after the cutoff are left unchanged; only the structure is tested."""
    alt = copy.deepcopy(record)
    alt["sample_id"] = record["sample_id"] + "-omit"
    alt["input"]["known_events"] = []
    alt["reference"]["events"] = []
    return alt


def test_real_driving_record_maps_cleanly(tmp_path):
    result = ingest(make_bundle(tmp_path / "b", [DRIVING]))
    assert result.ok and [f for f in result.findings if f.severity is not Severity.INFO] == []
    (ep,) = result.dataset.episodes
    assert ep.id == DRIVING["metadata"]["base_scenario_id"]
    assert ep.time_model == "continuous" and ep.time_unit == "s"
    assert len(ep.steps) == 11 + 90
    assert [s.t for s in ep.steps] == sorted(s.t for s in ep.steps)
    assert ep.declared_cutoff_step_id == DRIVING["input"]["states"][-1]["state_id"]
    assert ep.metadata["subdomain"] == "driving"


def test_observations_keep_vectors_bools_and_pointers(tmp_path):
    ds = ingest(make_bundle(tmp_path / "b", [DRIVING])).dataset
    obs = ds.episodes[0].observations
    position = next(o for o in obs if o.quantity == "position" and o.step_id)
    assert isinstance(position.value, list) and len(position.value) == 3
    stopped = next(o for o in obs if o.quantity == "stopped_by_T")
    assert stopped.value is False
    assert stopped.evidence[0].path.endswith("/value")


def test_scheduled_intervention_and_realised_event(tmp_path):
    ds = ingest(make_bundle(tmp_path / "b", [DRIVING])).dataset
    events = ds.episodes[0].events
    scheduled = [e for e in events if e.scheduled]
    realised = [e for e in events if not e.scheduled]
    assert [e.role for e in scheduled] == [EventRole.INTERVENTION]
    assert scheduled[0].t_start > DRIVING["input"]["observation_cutoff"]
    assert scheduled[0].parameters[0].unit == "N*m"
    assert [e.type for e in realised] == ["applied_intervention"]


GROUP = DRIVING["metadata"]["base_scenario_id"]


def second_question(record, keep_states=40):
    """Same rollout, earlier question: how the release stores 2 QA per group.
    Its private reference stops at its own horizon, so it holds fewer states."""
    other = copy.deepcopy(record)
    other["sample_id"] = record["sample_id"] + "-q2"
    other["input"]["question"] = "Where is the car at 1.0 s?"
    other["input"]["answer_spec"] = other["input"]["answer_spec"][:1]
    other["reference"]["states"] = other["reference"]["states"][:keep_states]
    return other


def test_matched_omission_pair_links_episodes(tmp_path):
    alt = alternative_of(DRIVING)
    event_id = DRIVING["input"]["known_events"][0]["event_id"]
    pairs = [{"alternative_sample_id": alt["sample_id"], "parent_sample_id": DRIVING["sample_id"], "omitted_event_id": event_id}]
    result = ingest(make_bundle(tmp_path / "b", [DRIVING, alt], pairs))
    assert result.ok
    variant = next(e for e in result.dataset.episodes if e.variant_of)
    assert variant.id == alt["sample_id"]
    assert variant.variant_of.of_episode_id == GROUP


def test_questions_about_one_rollout_share_one_episode(tmp_path):
    # Shorter-horizon record first, to check the longest one is used as the base.
    result = ingest(make_bundle(tmp_path / "b", [second_question(DRIVING), DRIVING]))
    assert result.ok
    (ep,) = result.dataset.episodes
    assert ep.id == GROUP
    assert len(ep.steps) == 11 + 90
    assert ep.source_ids[0] == f"record:{DRIVING['sample_id']}"
    assert sorted(t["sample_id"] for t in ep.metadata["source_tasks"]) == [DRIVING["sample_id"], DRIVING["sample_id"] + "-q2"]


def test_shared_future_state_that_disagrees_is_a_mismatch(tmp_path):
    other = second_question(DRIVING)
    other["reference"]["states"][5]["measurements"][0]["value"] = [9.9, 9.9, 9.9]
    result = ingest(make_bundle(tmp_path / "b", [DRIVING, other]))
    assert [f.code for f in result.findings if f.severity is Severity.ERROR] == ["group-trajectory-mismatch"]


def test_split_release_layout_is_joined(tmp_path):
    root = tmp_path / "b"
    root.mkdir()
    records = [DRIVING, second_question(DRIVING)]
    parts = {
        "inputs": [{k: r[k] for k in ("schema_version", "sample_id", "input")} for r in records],
        "references": [{"sample_id": r["sample_id"], "reference": r["reference"]} for r in records],
        "evaluator": [{"sample_id": r["sample_id"], "metadata": r["metadata"]} for r in records[:1]],
    }
    for name, rows in parts.items():
        (root / f"{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    manifest = {
        "manifest_version": "1",
        "dataset_id": "split",
        "domain": "physics_simulation",
        "adapter": "simphysqa",
        "tables": [{"id": n, "path": f"{n}.jsonl"} for n in parts],
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    result = ingest(root)
    errors = [(f.code, f.episode_id) for f in result.findings if f.severity is Severity.ERROR]
    assert errors == [("missing-metadata", DRIVING["sample_id"] + "-q2"), ("incomplete-record", DRIVING["sample_id"] + "-q2")]
    (ep,) = result.dataset.episodes
    assert ep.observations[0].evidence[0].path.startswith("/input/")
    assert any(o.evidence[0].path.startswith("/reference/") for o in ep.observations)


def test_pair_must_name_a_real_intervention(tmp_path):
    alt = alternative_of(DRIVING)
    pairs = [{"alternative_sample_id": alt["sample_id"], "parent_sample_id": DRIVING["sample_id"], "omitted_event_id": "nope"}]
    result = ingest(make_bundle(tmp_path / "b", [DRIVING, alt], pairs))
    assert [f.code for f in result.findings if f.severity is Severity.ERROR] == ["bad-variant-intervention"]


def test_undeclared_alternative_in_a_group_is_an_error(tmp_path):
    result = ingest(make_bundle(tmp_path / "b", [DRIVING, alternative_of(DRIVING)]))
    errors = [f.code for f in result.findings if f.severity is Severity.ERROR]
    assert errors == ["group-trajectory-mismatch"]
    assert len(result.dataset.episodes) == 1


def test_illustrative_record_is_flagged(tmp_path):
    result = ingest(make_bundle(tmp_path / "b", [ILLUSTRATIVE]))
    codes = {f.code for f in result.findings}
    assert {"not-simulated", "not-accepted"} <= codes
    (ep,) = result.dataset.episodes
    assert ep.events[0].role is EventRole.CONTROL  # constant torque schedule
    assert any(o.step_id is None and o.quantity == "link_lengths" for o in ep.observations)


def test_tampered_value_is_caught(tmp_path):
    ds = ingest(make_bundle(tmp_path / "b", [DRIVING])).dataset
    obs = next(o for o in ds.episodes[0].observations if o.quantity == "forward_velocity")
    obs.value = obs.value + 1.0
    assert [f.code for f in validate_dataset(ds)] == ["value-mismatch"]
    stopped = next(o for o in ds.episodes[0].observations if o.quantity == "stopped_by_T")
    stopped.value = 0  # equal to False in Python, but not the same fact
    assert [f.code for f in validate_dataset(ds)].count("value-mismatch") == 2


def test_incomplete_record_is_an_error(tmp_path):
    result = ingest(make_bundle(tmp_path / "b", [{"sample_id": "x", "input": {}}]))
    assert [f.code for f in result.findings if f.severity is Severity.ERROR] == ["incomplete-record"]


SPQ02_BUNDLE = Path(__file__).resolve().parents[1] / "bundles" / "simphysqa-spq02-pairs"


@pytest.mark.skipif(not SPQ02_BUNDLE.is_dir(), reason="run scripts/make_spq02_pairs_bundle.py first")
def test_real_spq02_pairs_share_prefix_and_diverge_after_onset():
    result = ingest(SPQ02_BUNDLE)
    assert result.ok and result.findings == []
    eps = {e.id: e for e in result.dataset.episodes}
    variants = [e for e in eps.values() if e.variant_of]
    assert len(eps) == 16 and len(variants) == 8

    def readings(ep):
        t = {s.id: s.t for s in ep.steps}
        return {(t[o.step_id], o.entity_id, o.quantity): o.value for o in ep.observations if o.step_id}

    for alt in variants:
        parent = eps[alt.variant_of.of_episode_id]
        onset = next(e.t_start for e in parent.events if e.id == alt.variant_of.omitted_intervention_id)
        a, p = readings(alt), readings(parent)
        shared = a.keys() & p.keys()
        assert all(a[k] == p[k] for k in shared if k[0] <= onset), alt.id
        assert any(a[k] != p[k] for k in shared if k[0] > onset), alt.id
        assert not any(e.scheduled and e.role is EventRole.INTERVENTION for e in alt.events)
