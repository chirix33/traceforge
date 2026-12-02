"""Answer tolerances declared once in the bundle manifest reach every reading: an adapter's and a
reading plan's alike (the user's decision of 2026-11-23)."""

import pytest
from pydantic import ValidationError

from test_ingest import write_bundle
from test_plan_reader import NESTED_PLAN, _jsonl, _runs
from traceforge.ingest import MappingEdits, load_bundle, read_dataset
from traceforge.ingest.manifest import AnswerTolerance
from traceforge.ingest.plan import ReadingPlan
from traceforge.items.build import _tolerance


def _read(tmp_path, tolerances=None):
    m = {"manifest_version": "1", "dataset_id": "t", "domain": "other", "tables": [{"id": "recs", "path": "recs.jsonl"}]}
    if tolerances is not None:
        m["answer_tolerances"] = tolerances
    bundle = load_bundle(write_bundle(tmp_path / "b", m, {"recs.jsonl": _jsonl(_runs())}))
    dataset, _ = read_dataset(bundle, MappingEdits(), ReadingPlan.model_validate(NESTED_PLAN))
    return dataset.episodes[0]


def test_a_manifest_tolerance_reaches_a_plan_reading(tmp_path):
    ep = _read(tmp_path, [{"quantity": "x", "unit": "m", "absolute": 0.01}])
    tol, origin = _tolerance(ep, "cart", "x", 1.0, "m")
    assert origin == "source" and tol.metric == "absolute" and tol.absolute == 0.01


def test_a_tolerance_for_another_unit_does_not_apply(tmp_path):
    ep = _read(tmp_path, [{"quantity": "x", "unit": "cm", "absolute": 1.0}])
    assert _tolerance(ep, "cart", "x", 1.0, "m")[1] == "undeclared"


def test_an_episodes_own_tolerance_for_its_entity_comes_first(tmp_path):
    ep = _read(tmp_path, [{"quantity": "x", "absolute": 0.5}])
    ep.metadata["answer_tolerances"].insert(0, {"entity": "cart", "quantity": "x", "metric": "absolute", "absolute": 0.1})
    assert _tolerance(ep, "cart", "x", 1.0, "m")[0].absolute == 0.1
    assert _tolerance(ep, "other", "x", 1.0, "m")[0].absolute == 0.5  # the manifest's covers every entity


def test_no_declaration_changes_nothing(tmp_path):
    ep = _read(tmp_path)
    assert "answer_tolerances" not in ep.metadata
    assert _tolerance(ep, "cart", "x", 1.0, "m")[1] == "undeclared"


def test_a_negative_radius_is_refused():
    with pytest.raises(ValidationError):
        AnswerTolerance(quantity="x", absolute=-1.0)
