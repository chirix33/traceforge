import json

import pytest

from test_chronocti_adapter import make_bundle as make_cti_bundle
from test_describe import pipeline  # noqa: F401  (fixture)
from test_items import faster_at_horizon, write_pair_bundle
from test_review import EXPERT, bad, ok, reword_relations, submit, with_items
from test_run import BY, CONSISTENT_ROWS
from traceforge.capability import Family
from traceforge.freeze import fact_index
from traceforge.items import ItemOptions, ItemSet
from traceforge.package import DRAFT_MARK, PACKAGE_VERSION, error_interval, verify_package
from traceforge.review import ATTESTATION, Route
from traceforge.run import Gate3Request, GateError, InvalidTransition, RunState
from traceforge.run.__main__ import main as cli
from traceforge.trace.model import Episode


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def text_of(folder, half):
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted((folder / half).rglob("*")) if p.is_file())


def many_reports(root, n=6):
    """n reports with the same two 'before' relations: one direct item per report."""
    table = [
        row
        for k in range(1, n + 1)
        for row in (
            (f"r-{k}", "T1566: Phishing", "T1204: User Execution", "NEXT", None, "train"),
            (f"r-{k}", "T1204: User Execution", "T1059: Command and Scripting Interpreter", "NEXT", None, "train"),
        )
    ]
    return make_cti_bundle(root, rows=table, docs=tuple(f"r-{k}" for k in range(1, n + 1)))


def reviewed(p, bundle, judge=ok, route=Route.SELF_ATTESTED, set_id=None, **kw):
    run, sid, items = with_items(p, bundle, set_id=set_id)
    run, review, packet, token = p.request_review(run.id, sid, route, BY, **kw)
    run, decision = submit(p, run.id, review, judge, **({"token": token} if token else {}))
    return run, sid, items, review, decision


# ------------------------------------------------------------------ what goes in, and where


def test_a_final_package_splits_public_from_private_and_adds_up_to_the_data(pipeline, tmp_path):
    bundle = write_pair_bundle(tmp_path / "b", faster_at_horizon)
    run, sid, items, review, decision = reviewed(pipeline, bundle, set_id="template")
    assert decision.outcome == "packageable"
    run, package, folder = pipeline.package(run.id, sid, actor=BY)
    assert folder == pipeline.store.root / run.id / "packages" / package.package_id and package.package_id.startswith("package-")
    assert verify_package(folder) == [] and package.status == "final" and package.families == {f.value: 1 for f in Family}
    (split,) = package.splits
    public, private = folder / "public" / split, folder / "private" / split
    assert {p.name for p in public.iterdir()} == {"items.jsonl", "episodes.jsonl"}
    assert {p.name for p in private.iterdir()} == {"references.jsonl", "held_back.jsonl", "alternatives.jsonl"}

    # the public half: questions without answers, and only public views
    published = rows(public / "items.jsonl")
    assert {r["item_id"] for r in published} == {i.item_id for i in items.items}
    assert all("private" not in r and "kind" not in r and r["package_status"] == "final" for r in published)
    assert all(set(r["quality"]) == {"family_status", "weaknesses", "caveats"} for r in published)  # notes stay private
    public_text = text_of(folder, "public")
    for item in items.items:
        assert item.kind not in public_text  # "withheld-entity" would say what a clarification leaves out
        for note in item.quality.notes:
            assert note not in public_text
    clar = next(i for i in items.items if i.family is Family.CLARIFICATION)
    assert clar.private.withheld.reference_question not in public_text

    # the private half: references (with the reviewer's judgment) and what the cutoff held back
    refs = {r["item_id"]: r for r in rows(private / "references.jsonl")}
    assert refs[clar.item_id]["kind"] == clar.kind and refs[clar.item_id]["review"]["judgment"] == "acceptable"
    dataset = pipeline_dataset(pipeline, run)
    episodes = {e.id: e for e in dataset.episodes}
    for shown, held in zip(rows(public / "episodes.jsonl"), rows(private / "held_back.jsonl"), strict=True):
        assert shown["episode_id"] == held["episode_id"]
        joined = Episode.model_validate(
            {**shown["episode"], **{k: shown["episode"][k] + held[k] for k in ("steps", "observations", "events", "relations", "outcomes")},
             "source_ids": held["source_ids"], "variant_of": held["variant_of"]}
        )
        full = episodes[shown["episode_id"]]
        assert fact_index(joined) == fact_index(full)  # public + held back = every fact, once
        assert held["observations"] and not set(fact_index(Episode.model_validate(shown["episode"]))) & {
            f"observation:{o['id']}" for o in held["observations"]
        }
    (alt,) = rows(private / "alternatives.jsonl")
    assert alt["alternative_of"] in {r["episode_id"] for r in rows(public / "episodes.jsonl")}
    # the alternative is never shown; only an explanation names one of its readings, on purpose
    assert alt["episode_id"] not in (public / "episodes.jsonl").read_text(encoding="utf-8")
    assert all(alt["episode_id"] not in json.dumps(r) for r in published if r["family"] != "explanation")
    cf = next(i for i in items.items if i.family is Family.COUNTERFACTUAL)
    assert {f.episode_id for f in cf.private.answer_facts} == {alt["episode_id"]}

    receipts = json.loads((folder / "public" / "receipts.json").read_text(encoding="utf-8"))
    assert receipts["gate3"]["route"] == "self-attested" and receipts["gate3"]["attestation"] == ATTESTATION
    assert receipts["annotation"]["provider"] == "template" and receipts["items"]["digest"] == items.digest()
    assert receipts["package"]["version"] == PACKAGE_VERSION and receipts["contents"]["left_out"] == {}
    sheet = (folder / "public" / "datasheet.md").read_text(encoding="utf-8")
    assert "Self-attested" in sheet and "No expert reviewed this package" in sheet and DRAFT_MARK not in sheet
    assert "do not show items of different families built on the same episode" not in sheet  # enforced, not a usage rule
    assert "Known limitation" in sheet and "still hint at it" in sheet
    assert "Every item inherits its episode's split" in sheet  # the freeze's other usage notes
    assert run.state.value == review.resume_state and run.history[-1].kind == "packaged"  # packaging moves no state
    assert run.packages[package.package_id].review_id == review.review_id


def pipeline_dataset(p, run):
    return p._frozen(p.store.load(run.id))[0]


def test_failed_families_and_rejected_items_are_left_out_and_said_why(pipeline, tmp_path):
    def judge(item_id):
        if item_id == first:
            return bad(item_id)
        return ok(item_id)

    run, sid, items = with_items(pipeline, many_reports(tmp_path / "b"))
    direct = [i.item_id for i in items.items if i.family is Family.DIRECT]
    assert len(direct) == 6
    run, review, _, _ = pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY)
    first = next(i for i in review.sampled_ids() if i.startswith("direct"))
    run, decision = submit(pipeline, run.id, review, judge)
    (result,) = [f for f in decision.families if f.family is Family.DIRECT]
    assert (result.outcome, result.dropped) == ("passed", [first])  # 1 of 6 is under 20%
    run, package, folder = pipeline.package(run.id, sid)
    published = {r["item_id"] for s in package.splits for r in rows(folder / "public" / s / "items.jsonl")}
    assert first not in published and set(direct) - {first} <= published
    assert first in text_of(folder, "private")  # the private receipts say which item was dropped

    assert package.left_out == {
        "counterfactual": package.left_out["counterfactual"],
        "explanation": "approved at Gate 2, but no item could be built (6 episodes yielded no item)",
        "clarification": package.left_out["clarification"],
    }
    assert package.left_out["counterfactual"].startswith("not supported by the data")

    # a family over the limit in another item set is not packaged from it, and the datasheet says why
    more = ItemOptions(max_per_episode=2)
    run, _ = pipeline.items(run.id, options=more, actor=BY)
    run, review2, _, _ = pipeline.request_review(run.id, more.set_id(None), Route.SELF_ATTESTED, BY)
    run, decision2 = submit(pipeline, run.id, review2, lambda i: bad(i) if i.startswith("direct") else ok(i))
    assert {f.family: f.outcome for f in decision2.families} == {Family.DIRECT: "regenerate", Family.PREDICTIVE: "passed"}
    run, package2, folder2 = pipeline.package(run.id, more.set_id(None))
    assert package2.families == {"predictive": 6} and package2.left_out["direct"].startswith("regenerate at Gate 3: 6 of 6")
    assert "**direct**: regenerate at Gate 3" in (folder2 / "public" / "datasheet.md").read_text(encoding="utf-8")


def test_nothing_is_packaged_when_no_family_passed(pipeline, tmp_path):
    run, sid, *_ = reviewed(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS), judge=bad)
    with pytest.raises(GateError, match="no family passed Gate 3"):
        pipeline.package(run.id, sid)
    with pytest.raises(GateError, match="make the final package instead"):
        pipeline.package(run.id, sid, draft=True)


# ------------------------------------------------------------------ drafts (G4)


def test_a_draft_is_allowed_only_before_the_decision_and_is_marked_everywhere(pipeline, tmp_path):
    run, sid, items = with_items(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    with pytest.raises(GateError, match="no Gate 3 decision; request a review, or make a draft"):
        pipeline.package(run.id, sid)
    run, review, _, _ = pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY)
    with pytest.raises(GateError, match="under review"):
        pipeline.package(run.id, sid)
    run, draft, folder = pipeline.package(run.id, sid, draft=True, actor=BY)  # while the review is out
    assert run.state is RunState.AWAITING_REVIEW and draft.package_id.startswith("draft-") and draft.status == "draft"
    assert verify_package(folder) == [] and draft.items == len(items.items)  # every family, none reviewed
    for half in ("public", "private"):
        for path in (folder / half).rglob("*.jsonl"):
            assert all(r["package_status"] == DRAFT_MARK for r in rows(path))
    sheet = (folder / "public" / "datasheet.md").read_text(encoding="utf-8")
    assert sheet.count(DRAFT_MARK) == 1 and "out for Gate 3 review" in sheet
    receipts = json.loads((folder / "public" / "receipts.json").read_text(encoding="utf-8"))
    assert receipts["gate3"]["status"] == "under review" and receipts["package"]["mark"] == DRAFT_MARK

    run, _ = submit(pipeline, run.id, review)
    with pytest.raises(GateError, match="make the final package instead"):
        pipeline.package(run.id, sid, draft=True)
    run, final, _ = pipeline.package(run.id, sid)
    assert final.package_id != draft.package_id and set(run.packages) == {draft.package_id, final.package_id}


# ------------------------------------------------------------------ the decision must be on these very items


def test_a_decision_on_items_since_rebuilt_does_not_package_them(pipeline, tmp_path, monkeypatch):
    run, sid, items, review, _ = reviewed(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    reword_relations(monkeypatch)
    path = pipeline.store._artifact_path(run.id, run.attempt, sid)
    path.write_text(items.model_copy(update={"language_digest": "an-earlier-layer"}).model_dump_json(), encoding="utf-8")
    run, rebuilt = pipeline.items(run.id, actor=BY)
    assert rebuilt.digest() != items.digest() and run.item_sets[sid] == rebuilt.digest()
    with pytest.raises(GateError, match="no Gate 3 decision"):
        pipeline.package(run.id, sid)  # the old decision was on other content
    run, draft, folder = pipeline.package(run.id, sid, draft=True)
    receipts = json.loads((folder / "public" / "receipts.json").read_text(encoding="utf-8"))
    (old,) = receipts["gate3"]["reviews"]
    assert old["review_id"] == review.review_id and old["of_these_items"] is False and receipts["gate3"]["status"] == "not reviewed"


def test_tampered_items_are_refused_before_anything_is_written(pipeline, tmp_path):
    run, sid, items, *_ = reviewed(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    path = pipeline.store._artifact_path(run.id, run.attempt, sid)
    tampered = ItemSet.model_validate_json(path.read_text(encoding="utf-8"))
    tampered.items[0].private.answer_text = "something else"
    path.write_text(tampered.model_dump_json(), encoding="utf-8")
    with pytest.raises(InvalidTransition, match="does not match the digest"):
        pipeline.package(run.id, sid)
    assert not (pipeline.store.root / run.id / "packages").exists()


# ------------------------------------------------------------------ identities and receipts


def test_identities_and_notes_stay_in_the_private_half(pipeline, tmp_path):
    owner, expert = "Dana Okafor", "Prof. Lee Marsh"
    run, sid, _ = with_items(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    run, first, _, _ = pipeline.request_review(run.id, sid, Route.DESIGNATED, owner, reviewer=EXPERT)
    run = pipeline.withdraw_review(run.id, first.review_id, owner, "sent to the wrong address")
    run, review, _, token = pipeline.request_review(run.id, sid, Route.DESIGNATED, owner, reviewer=EXPERT)
    request = Gate3Request(
        decided_by=expert, note="looked carefully at every span", review_id=review.review_id,
        packet_digest=review.packet_digest, judgments=[ok(i) for i in review.sampled_ids()], token=token,
    )
    run, decision = pipeline.gate3(run.id, request)
    run, package, folder = pipeline.package(run.id, sid)
    public, private = text_of(folder, "public"), text_of(folder, "private")
    for secret in (EXPERT, owner, expert, "sent to the wrong address", "looked carefully at every span"):
        assert secret not in public and secret in private
    receipts = json.loads((folder / "public" / "receipts.json").read_text(encoding="utf-8"))
    assert [r["status"] for r in receipts["gate3"]["reviews"]] == ["withdrawn", "decided"]  # withdrawn reviews are listed
    assert receipts["gate3"]["route"] == "designated-reviewer" and receipts["gate3"]["per_family"] == 10
    assert "designated reviewer" in (folder / "public" / "datasheet.md").read_text(encoding="utf-8")
    kept = json.loads((folder / "private" / "receipts.json").read_text(encoding="utf-8"))
    assert kept["reviews"][0]["withdrawn"]["note"] == "sent to the wrong address" and kept["reviews"][1]["reviewer"] == EXPERT
    assert {j["item_id"] for j in kept["gate3"]["judgments"]} == set(review.sampled_ids())


def test_copied_text_and_the_source_license_reach_the_datasheet(pipeline, tmp_path):
    bundle = make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS)
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    manifest.update(license="Apache-2.0; report texts are third-party web articles", source_url="https://example.org/cti")
    (bundle / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    run, sid, *_ = reviewed(pipeline, bundle)
    run, package, folder = pipeline.package(run.id, sid)
    shown = [e for s in package.splits for e in rows(folder / "public" / s / "episodes.jsonl")]
    assert any(e["texts"] for e in shown)
    sheet = (folder / "public" / "datasheet.md").read_text(encoding="utf-8")
    assert "third-party web articles" in sheet and "Copied text" in sheet and "https://example.org/cti" in sheet
    assert "To be completed by the dataset owner" in sheet


# ------------------------------------------------------------------ bytes on disk


def test_packages_are_deterministic_content_addressed_and_never_overwritten(pipeline, tmp_path):
    run, sid, *_ = reviewed(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    run, one, a = pipeline.package(run.id, sid, parent=tmp_path / "a")
    run, two, b = pipeline.package(run.id, sid, parent=tmp_path / "b2")
    assert one.package_id == two.package_id and one.files == two.files
    with pytest.raises(ValueError, match="never overwritten"):
        pipeline.package(run.id, sid, parent=tmp_path / "a")
    assert [e.kind for e in run.history[-2:]] == ["packaged", "packaged"] and len(run.packages) == 1


def test_verify_package_finds_changed_missing_and_extra_files(pipeline, tmp_path):
    run, sid, *_ = reviewed(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    run, package, folder = pipeline.package(run.id, sid)
    assert verify_package(folder) == []
    shared = tmp_path / "shared"
    (shared / "public").mkdir(parents=True)
    for path in (folder / "public").rglob("*"):
        if path.is_file():
            target = shared / "public" / path.relative_to(folder / "public")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    assert verify_package(shared) == []  # the public half alone, as shared
    split = next(iter(package.splits))
    items = folder / "public" / split / "items.jsonl"
    items.write_bytes(items.read_bytes().replace(b'"question":"', b'"question":"Hint: ', 1))
    (folder / "private" / "notes.txt").write_text("extra", encoding="utf-8")
    (folder / "private" / split / "held_back.jsonl").unlink()
    problems = " | ".join(verify_package(folder))
    assert "changed since the package was made" in problems and "not in the manifest" in problems and "is missing" in problems
    assert verify_package(tmp_path) == [f"{tmp_path} holds no package (no public/ or private/ manifest)"]
    manifest = json.loads((shared / "public" / "manifest.json").read_text(encoding="utf-8"))
    (shared / "public" / "manifest.json").write_text(json.dumps({**manifest, "files": ["items.jsonl"]}), encoding="utf-8")
    assert verify_package(shared) == ["public/manifest.json does not list its files as name -> sha256"]


def test_error_interval_is_the_exact_binomial_interval():
    assert error_interval(0, 10) == (0.0, pytest.approx(0.3085, abs=1e-4))
    assert error_interval(2, 10) == (pytest.approx(0.0252, abs=1e-4), pytest.approx(0.5561, abs=1e-4))
    assert error_interval(3, 10)[0] == pytest.approx(0.0667, abs=1e-4)
    assert error_interval(0, 40)[1] == pytest.approx(0.0881, abs=1e-4)
    assert error_interval(5, 5) == (pytest.approx(0.4782, abs=1e-4), 1.0)


# ------------------------------------------------------------------ CLI


def test_cli_packages_a_draft_and_a_final_and_verifies_them(pipeline, tmp_path, capsys):
    run, sid, _ = with_items(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    runs = ["--runs", str(pipeline.store.root)]
    assert cli([*runs, "package", run.id, sid]) == 2
    assert "request a review, or make a draft" in capsys.readouterr().err
    assert cli([*runs, "package", run.id, sid, "--draft", "--by", BY, "--out", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert DRAFT_MARK in out and "share only public/" in out
    (folder,) = (tmp_path / "out").iterdir()
    assert cli([*runs, "verify-package", str(folder)]) == 0
    assert "every file matches its manifest (public and private)" in capsys.readouterr().out
    (folder / "public" / "datasheet.md").write_text("edited", encoding="utf-8")
    assert cli([*runs, "verify-package", str(folder)]) == 1
    assert "datasheet.md changed" in capsys.readouterr().err
    assert cli([*runs, "show", run.id]) == 0
    assert f"{folder.name} of {sid}: draft" in capsys.readouterr().out
