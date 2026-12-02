import json
import re
import typing
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import openpyxl
import openpyxl.utils
import pytest

from test_chronocti_adapter import make_bundle as make_cti_bundle
from test_describe import TEMPLATE, frozen_run, pipeline  # noqa: F401  (fixture)
from test_items import faster_at_horizon, write_pair_bundle
from test_run import BY, CONSISTENT_ROWS
from traceforge.capability import Family
from traceforge.items import ItemOptions, ItemSet
from traceforge.review import (
    ATTESTATION,
    CATEGORIES,
    CRITERIA,
    FAMILY_NOTES,
    RUBRIC_VERSION,
    FamilySample,
    FormError,
    Judgment,
    ReviewOptions,
    ReviewRequest,
    Route,
    blank_form,
    draw_sample,
    excerpt,
    read_form,
    read_form_xlsx,
    render_packet_html,
)
from traceforge.review.models import Criterion, ErrorCategory
from traceforge.review.render import PRIVATE_WARNING
from traceforge.run import Gate3Decision, Gate3Request, GateError, InvalidTransition, Pipeline, RunState, RunStore, decide_gate3
from traceforge.run.__main__ import main as cli
from traceforge.trace import Pointer
from traceforge.trace.model import Source

NOW = datetime(2026, 11, 2, 12, tzinfo=UTC)
EXPERT = "expert@example.org"


class Clock:
    def __init__(self):
        self.now = NOW

    def __call__(self):
        return self.now


@pytest.fixture
def clocked(tmp_path):
    clock = Clock()
    return Pipeline(RunStore(tmp_path / "runs"), clock=clock), clock


def with_items(p, bundle, set_id=None, options=None):
    run = frozen_run(p, bundle)
    p.language(run.id)
    if set_id == "template":
        p.describe(run.id, TEMPLATE, actor=BY)
        set_id = next(iter(p.descriptions(run.id)))
    run, items = p.items(run.id, set_id, options, actor=BY)
    return run, options.set_id(set_id) if options else ItemOptions().set_id(set_id), items


def ok(item_id):
    return Judgment(item_id=item_id, judgment="acceptable")


def bad(item_id, category="reference_error"):
    return Judgment(item_id=item_id, judgment="material_error", categories=[category], note="the reference is not the recorded value")


def submit(p, run_id, review, judge=ok, **kw):
    kw = {"attestation": review.route is Route.SELF_ATTESTED, **kw}
    request = Gate3Request(
        decided_by=BY, review_id=review.review_id, packet_digest=review.packet_digest, judgments=[judge(i) for i in review.sampled_ids()], **kw
    )
    return p.gate3(run_id, request)


# ------------------------------------------------------------------ rubric and sample


def test_rubric_names_match_the_judgment_form():
    assert list(CRITERIA) == list(typing.get_args(Criterion))
    assert list(CATEGORIES) == list(typing.get_args(ErrorCategory))
    assert set(FAMILY_NOTES) == set(Family)


def fake_items(spec):
    """spec: family -> (episodes, items per episode)"""
    items = [
        SimpleNamespace(family=family, episode_id=f"e{e:02d}", item_id=f"{family.value}-{e:02d}-{k}")
        for family, (episodes, per) in spec.items()
        for e in range(episodes)
        for k in range(per)
    ]
    return SimpleNamespace(items=items)


def test_the_sample_takes_one_item_per_episode_is_seeded_and_capped():
    items = fake_items({Family.DIRECT: (30, 2), Family.PREDICTIVE: (3, 1)})
    direct, predictive = draw_sample(items, ReviewOptions(), "digest-a")
    assert (direct.population, direct.episodes, len(direct.sampled)) == (60, 30, 10)
    assert len({i.split("-")[1] for i in direct.sampled}) == 10  # ten different episodes
    assert (predictive.population, len(predictive.sampled)) == (3, 3)  # a small family is reviewed whole
    assert draw_sample(items, ReviewOptions(), "digest-a") == [direct, predictive]
    assert draw_sample(items, ReviewOptions(), "digest-b")[0].sampled != direct.sampled
    # each family has its own generator: another family's presence changes nothing
    more = fake_items({Family.DIRECT: (30, 2), Family.EXPLANATION: (5, 1)})
    assert draw_sample(more, ReviewOptions(), "digest-a")[0] == direct


def test_the_requester_cannot_choose_the_sample():
    assert set(ReviewOptions.model_fields) == {"per_family", "census"}  # no seed, and no list of items, to pick
    with pytest.raises(ValueError):
        ReviewOptions(per_family=10, seed=1)
    items = fake_items({Family.DIRECT: (30, 2), Family.PREDICTIVE: (3, 1)})
    everything = draw_sample(items, ReviewOptions(census=True), "digest-a")
    assert [s.sampled for s in everything] == [[i.item_id for i in items.items if i.family is s.family] for s in everything]


def test_excerpts_show_what_a_pointer_points_at_and_survive_broken_ones():
    sources = {"r": Source(id="r", media_type="text/plain", text="x" * 100 + "the actor used phishing" + "y" * 100)}
    shown = excerpt(Pointer(source_id="r", kind="text_span", start=100, end=123), sources).text
    assert "[[the actor used phishing]]" in shown and shown.startswith("...") and len(shown) < 260
    assert excerpt(Pointer(source_id="gone", kind="json_pointer", path="/a"), sources).text == "(pointer does not resolve)"


# ------------------------------------------------------------------ packet


def test_the_packet_shows_references_with_their_evidence_but_not_which_model_annotated(pipeline, tmp_path):
    run, sid, items = with_items(pipeline, write_pair_bundle(tmp_path / "b", faster_at_horizon), set_id="template")
    run, review, packet, token = pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY)
    assert token is None and run.state is RunState.AWAITING_REVIEW
    assert {p.item.family for p in packet.items} == set(Family) and len(packet.items) == len(items.items)
    assert review.description_set is not None and packet.digest() == review.packet_digest

    cf = next(p for p in packet.items if p.item.family is Family.COUNTERFACTUAL)
    answers = [f for f in cf.facts if "answer" in f.roles]
    assert answers and all(f.visibility == "private" and f.evidence and f.evidence[0].text for f in answers)
    assert cf.context[0].annotation.description_set == items.description_set
    clar = next(p for p in packet.items if p.item.family is Family.CLARIFICATION)
    assert clar.item.private.withheld is not None  # the reviewer sees what was withheld
    # readings an explanation supplies, and a predictive query time, are shown to the model on purpose
    ex = next(p for p in packet.items if p.item.family is Family.EXPLANATION)
    supplied = {str(s.fact) for s in ex.item.public.supplied}
    assert supplied and all(f.visibility == "disclosed" for f in ex.facts if f.ref in supplied)
    pred = next(p for p in packet.items if p.item.family is Family.PREDICTIVE)
    assert [f.visibility for f in pred.facts if "disclosed" in f.roles] == ["disclosed"]
    assert all(f.visibility == "private" for f in pred.facts if f.roles == ["answer"])

    body = packet.model_dump_json()
    assert "template-v1" not in body and TEMPLATE.label() not in body  # blind to the annotating model
    html = render_packet_html(packet)
    assert PRIVATE_WARNING in html and all(p.item.item_id in html for p in packet.items)
    assert "<script" not in html and clar.item.private.withheld.acceptable in html
    assert "yes, given by the question on purpose" in html and "everything later is held back" in html
    assert pipeline.review(run.id, review.review_id) == (review, packet)  # rebuilt identically


# ------------------------------------------------------------------ self-attested route


def test_a_self_attested_review_end_to_end(pipeline, tmp_path):
    run, sid, items = with_items(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    run, review, packet, _ = pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY)
    assert run.reviews[review.review_id].status == "open" and run.history[-1].kind == "review-requested"
    with pytest.raises(InvalidTransition, match="awaiting_review"):
        pipeline.items(run.id, options=ItemOptions(max_per_episode=2))
    assert pipeline.item_set(run.id, sid) == items  # reading is still allowed

    with pytest.raises(GateError, match="attestation ticked"):
        submit(pipeline, run.id, review, attestation=False)
    with pytest.raises(GateError, match="has no token"):
        submit(pipeline, run.id, review, token="anything")
    run, decision = submit(pipeline, run.id, review)
    assert decision.outcome == "packageable" and decision.attestation == ATTESTATION
    assert decision.route is Route.SELF_ATTESTED and decision.reviewer == BY and decision.rubric_version == RUBRIC_VERSION
    assert [f.outcome for f in decision.families] == ["passed"] * len(review.samples)
    assert run.state is RunState.FROZEN and run.reviews[review.review_id].status == "decided"
    assert run.history[-1].kind == "gate3:packageable"
    assert pipeline.gate3_decision(run.id, review.review_id) == decision

    with pytest.raises(GateError, match="already decided"):
        pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY)


def test_every_problem_with_the_judgments_is_listed_at_once(pipeline, tmp_path):
    run, sid, _ = with_items(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    run, review, _, _ = pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY)
    first, second, third = review.sampled_ids()
    judgments = [
        Judgment(item_id=first, judgment="acceptable", categories=["language_error"]),
        Judgment(item_id=first, judgment="acceptable"),
        Judgment(item_id=second, judgment="material_error", categories=["reference_error"]),  # no note
        Judgment(item_id="direct-0000000000000000", judgment="acceptable"),
    ]
    request = Gate3Request(decided_by=BY, review_id=review.review_id, packet_digest="other", judgments=judgments, attestation=True)
    with pytest.raises(GateError) as caught:
        pipeline.gate3(run.id, request)
    problems = " | ".join(caught.value.problems)
    for expected in ("different packet", "judged more than once", "not in this packet", "1 of 3 items are not judged", "lists error categories", "needs at least one error category and a note"):
        assert expected in problems
    assert third in problems
    assert pipeline.store.load(run.id).state is RunState.AWAITING_REVIEW  # nothing recorded


# ------------------------------------------------------------------ G3 outcome rules


def request_for(samples):
    return ReviewRequest(
        review_id="review-000000000001",
        item_set_id="items-000000000001",
        item_set_digest="d",
        description_set=None,
        options=ReviewOptions(),
        samples=samples,
        route=Route.SELF_ATTESTED,
        reviewer=BY,
        requested_by=BY,
        requested_at=NOW,
        resume_state="frozen",
        rubric_version=RUBRIC_VERSION,
        packet_digest="p",
    )


def sample(family, n):
    return FamilySample(family=family, population=n, episodes=n, sampled=[f"{family.value}-{k}" for k in range(n)])


def test_family_outcomes_follow_the_twenty_percent_rule():
    review = request_for([sample(Family.DIRECT, 5), sample(Family.PREDICTIVE, 2), sample(Family.EXPLANATION, 1), sample(Family.CLARIFICATION, 3)])
    errors = {"direct-0", "predictive-1", "explanation-0"}
    judgments = [bad(i) if i in errors else ok(i) for i in review.sampled_ids()]
    request = Gate3Request(decided_by=BY, review_id=review.review_id, packet_digest="p", judgments=judgments, attestation=True)
    decision = decide_gate3(review, "p", request, regenerated={Family.EXPLANATION}, demoted={Family.CLARIFICATION}, now=NOW)
    by = {f.family: f for f in decision.families}
    assert (by[Family.DIRECT].outcome, by[Family.DIRECT].dropped, by[Family.DIRECT].error_rate) == ("passed", ["direct-0"], 0.2)
    assert by[Family.PREDICTIVE].outcome == "regenerate" and "regenerated once" in by[Family.PREDICTIVE].reason
    assert by[Family.EXPLANATION].outcome == "demoted" and "after its one regeneration" in by[Family.EXPLANATION].reason
    assert by[Family.CLARIFICATION].outcome == "demoted" and by[Family.CLARIFICATION].material_errors == 0
    assert decision.outcome == "packageable" and decision.mapping_errors == []

    judgments[1] = bad(judgments[1].item_id, "mapping_error")
    request = request.model_copy(update={"judgments": judgments})
    decision = decide_gate3(review, "p", request, set(), set(), NOW)
    assert decision.outcome == "back-to-gate1" and decision.mapping_errors == ["direct-1"]

    only_failures = [bad(i) for i in review.sampled_ids()]
    decision = decide_gate3(review, "p", request.model_copy(update={"judgments": only_failures}), set(), set(), NOW)
    assert decision.outcome == "nothing-passed"


def test_a_family_is_regenerated_once_then_demoted_for_the_rest_of_the_attempt(pipeline, tmp_path):
    run, first, _ = with_items(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    fail_direct = lambda i: bad(i) if i.startswith("direct") else ok(i)  # noqa: E731
    run, review, _, _ = pipeline.request_review(run.id, first, Route.SELF_ATTESTED, BY)
    run, decision = submit(pipeline, run.id, review, fail_direct)
    assert {f.family: f.outcome for f in decision.families} == {Family.DIRECT: "regenerate", Family.PREDICTIVE: "passed"}
    assert decision.outcome == "packageable" and run.state is RunState.FROZEN

    outcomes = []
    for per, judge in ((2, fail_direct), (3, ok)):  # a regeneration that fails, then one that would pass
        run, regenerated = pipeline.items(run.id, options=ItemOptions(max_per_episode=per), actor=BY)
        sid = ItemOptions(max_per_episode=per).set_id(None)
        run, review, _, _ = pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY)
        run, decision = submit(pipeline, run.id, review, judge)
        outcomes.append({f.family: f.outcome for f in decision.families}[Family.DIRECT])
    assert outcomes == ["demoted", "demoted"]  # demotion sticks: no third try


# ------------------------------------------------------------------ designated route


def test_a_designated_review_needs_a_valid_unexpired_token(clocked, tmp_path):
    p, clock = clocked
    run, sid, _ = with_items(p, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    with pytest.raises(GateError, match="email address"):
        p.request_review(run.id, sid, Route.DESIGNATED, BY, reviewer="not an address")
    with pytest.raises(GateError, match="no designated reviewer"):
        p.request_review(run.id, sid, Route.SELF_ATTESTED, BY, reviewer=EXPERT)
    run, review, packet, token = p.request_review(run.id, sid, Route.DESIGNATED, BY, reviewer=EXPERT, expires_days=7)
    assert token and review.expires_at == NOW + timedelta(days=7) and review.reviewer == EXPERT
    stored = [f.read_text(encoding="utf-8") for f in p.store.root.rglob("*") if f.is_file()]
    assert not any(token in text for text in stored)  # only its digest is kept

    with pytest.raises(GateError, match="not valid"):
        p.open_review(run.id, review.review_id, "guess")
    assert p.open_review(run.id, review.review_id, token) == packet
    with pytest.raises(GateError, match="needs the token"):
        submit(p, run.id, review)
    with pytest.raises(GateError, match="not valid"):
        submit(p, run.id, review, token="guess")
    with pytest.raises(GateError, match="attestation is for self-attested"):
        submit(p, run.id, review, token=token, attestation=True)

    clock.now = NOW + timedelta(days=8)
    with pytest.raises(GateError, match="expired"):
        p.open_review(run.id, review.review_id, token)
    with pytest.raises(GateError, match="expired"):
        submit(p, run.id, review, token=token)
    with pytest.raises(GateError, match="note saying why"):
        p.withdraw_review(run.id, review.review_id, BY, None)
    run = p.withdraw_review(run.id, review.review_id, BY, "the link expired")
    assert run.state is RunState.FROZEN and run.reviews[review.review_id].status == "withdrawn"
    with pytest.raises(InvalidTransition):
        submit(p, run.id, review, token=token)

    run, again, _, token = p.request_review(run.id, sid, Route.DESIGNATED, BY, reviewer=EXPERT)
    assert again.review_id != review.review_id and again.sampled_ids() == review.sampled_ids()
    run, decision = submit(p, run.id, again, token=token)
    assert decision.route is Route.DESIGNATED and decision.reviewer == EXPERT and decision.attestation is None
    with pytest.raises(GateError, match="decided"):
        p.open_review(run.id, again.review_id, token)  # the link is dead once decided


def test_changed_items_invalidate_an_open_review(pipeline, tmp_path):
    run, sid, items = with_items(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    run, review, _, _ = pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY)
    path = pipeline.store._artifact_path(run.id, run.attempt, sid)
    tampered = ItemSet.model_validate_json(path.read_text(encoding="utf-8"))
    tampered.items[0].private.answer_text = "something else"
    path.write_text(tampered.model_dump_json(), encoding="utf-8")
    with pytest.raises(InvalidTransition, match="does not match the digest"):
        submit(pipeline, run.id, review)


def reword_relations(monkeypatch):
    """Stand-in for a TraceForge upgrade that changes how items are worded."""
    from traceforge.items import build

    for key, text in build._CATEGORY_TEXT.items():
        monkeypatch.setitem(build._CATEGORY_TEXT, key, text + " (reworded)")


def test_an_upgrade_while_a_review_is_out_says_to_withdraw(pipeline, tmp_path, monkeypatch):
    run, sid, _ = with_items(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    run, review, _, _ = pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY)
    reword_relations(monkeypatch)
    with pytest.raises(InvalidTransition, match="withdraw it and request a new review"):
        submit(pipeline, run.id, review)


def test_items_rebuilt_under_the_same_id_are_new_content_to_review(pipeline, tmp_path, monkeypatch):
    run, sid, items = with_items(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    run, review, _, _ = pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY)
    run, _ = submit(pipeline, run.id, review)
    # the event language is rebuilt (here: faked by an older layer digest) under reworded builders
    reword_relations(monkeypatch)
    path = pipeline.store._artifact_path(run.id, run.attempt, sid)
    path.write_text(items.model_copy(update={"language_digest": "an-earlier-layer"}).model_dump_json(), encoding="utf-8")
    run, rebuilt = pipeline.items(run.id, actor=BY)
    assert run.item_sets[sid] == rebuilt.digest() != items.digest() and run.history[-1].kind == "items-rebuilt"
    run, again, _, _ = pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY)  # not refused: new content
    assert again.item_set_digest == rebuilt.digest() and run.reviews[review.review_id].item_set_digest == items.digest()
    run, _ = submit(pipeline, run.id, again)
    with pytest.raises(GateError, match="already decided"):
        pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY)


# ------------------------------------------------------------------ back to Gate 1


def test_a_mapping_error_sends_the_run_back_to_gate1_and_reopen_keeps_the_data(pipeline, tmp_path):
    bundle = make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS)
    run, sid, _ = with_items(pipeline, bundle)
    run, review, _, _ = pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY)
    first = review.sampled_ids()[0]
    run, decision = submit(pipeline, run.id, review, lambda i: bad(i, "mapping_error") if i == first else ok(i))
    assert decision.outcome == "back-to-gate1" and run.state is RunState.NEEDS_REVISION
    assert run.history[-1].detail["mapping_errors"] == [first]

    digest = run.source_digest
    run = pipeline.reopen(run.id, BY, note="relation labels were read the wrong way round")
    assert (run.state, run.attempt, run.source_digest) == (RunState.INGESTED, 2, digest)
    assert run.item_sets == {} and run.reviews == {} and run.report_digest is None
    assert run.history[-1].kind == "reopened"
    kept = pipeline.store.read_artifact(run, "gate3-" + review.review_id.removeprefix("review-"), Gate3Decision, attempt=1)
    assert kept == decision  # the earlier attempt stays on record


def test_reopen_refuses_changed_data(pipeline, tmp_path):
    bundle = make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS)
    run, sid, _ = with_items(pipeline, bundle)
    run, review, _, _ = pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY)
    run, _ = submit(pipeline, run.id, review, lambda i: bad(i, "mapping_error"))
    (bundle / "reports" / "r-1.md").write_text("changed", encoding="utf-8")
    with pytest.raises(GateError, match="resubmit it instead"):
        pipeline.reopen(run.id, BY)


# ------------------------------------------------------------------ form and CLI


def test_the_form_skips_unjudged_rows_and_refuses_findings_without_a_judgment(pipeline, tmp_path):
    run, sid, _ = with_items(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    _, review, packet, _ = pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY)
    form = blank_form(packet)
    form["judgments"][0].update(judgment="material_error", categories=["language_error"], note=" wrong time ", criteria={"language_fidelity": "material_error", "reference": ""})
    review_id, digest, judgments = read_form(form)
    assert (review_id, digest) == (review.review_id, review.packet_digest)
    assert len(judgments) == 1 and judgments[0].note == "wrong time" and judgments[0].criteria == {"language_fidelity": "material_error"}
    form["judgments"][1]["note"] = "looked fine"
    form["judgments"][2]["judgment"] = "maybe"
    with pytest.raises(FormError) as caught:
        read_form(form)
    assert len(caught.value.problems) == 2 and "findings without a judgment" in caught.value.problems[0]
    # hand-edited JSON of the wrong shape is refused, not a crash
    for broken in ([], {"judgments": "all fine"}):
        with pytest.raises(FormError, match="not a review form"):
            read_form(broken)
    form = blank_form(packet)
    form["judgments"][0] = "acceptable"
    form["judgments"][1].update(judgment="acceptable", criteria=["reference"])
    with pytest.raises(FormError) as caught:
        read_form(form)
    assert [p.split(":")[0] for p in caught.value.problems] == ["row 1", "row 2"]


def test_cli_requests_a_review_writes_the_packet_and_decides(pipeline, tmp_path, capsys):
    run, sid, _ = with_items(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    runs = ["--runs", str(pipeline.store.root)]
    assert cli([*runs, "request-review", run.id, sid, "--route", "self", "--by", BY]) == 0
    out = capsys.readouterr().out
    review_id = next(iter(pipeline.store.load(run.id).reviews))
    folder = pipeline.store.root / run.id / "packets" / review_id
    assert {f.name for f in folder.iterdir()} == {"packet.html", "packet.json", "form.json", "form.xlsx"}
    assert "private reference answers" in out and "gate3 --attest" in out
    assert cli([*runs, "request-review", run.id, sid, "--route", "self", "--by", BY]) == 2  # one open review at a time

    form = json.loads((folder / "form.json").read_text(encoding="utf-8"))
    for row in form["judgments"]:
        row["judgment"] = "acceptable"
    filled = tmp_path / "filled.json"
    filled.write_text(json.dumps(form), encoding="utf-8")
    assert cli([*runs, "gate3", run.id, "--form", str(filled), "--by", BY]) == 2  # not attested
    assert "attestation" in capsys.readouterr().err
    assert cli([*runs, "gate3", run.id, "--form", str(filled), "--by", BY, "--attest"]) == 0
    assert "packageable" in capsys.readouterr().out
    assert cli([*runs, "show-review", run.id, review_id]) == 0
    assert "passed" in capsys.readouterr().out
    assert cli([*runs, "review-packet", run.id, review_id, "--out", str(tmp_path / "again")]) == 0
    assert (tmp_path / "again" / "packet.json").read_text(encoding="utf-8") == (folder / "packet.json").read_text(encoding="utf-8")
    assert cli([*runs, "review-packet", run.id, review_id, "--out", str(tmp_path / "again")]) == 2  # never overwritten


def test_the_excel_form_has_dropdowns_locks_the_rest_and_decides_like_form_json(pipeline, tmp_path, capsys):
    run, sid, _ = with_items(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    runs = ["--runs", str(pipeline.store.root)]
    assert cli([*runs, "request-review", run.id, sid, "--route", "self", "--by", BY]) == 0
    capsys.readouterr()
    review_id = next(iter(pipeline.store.load(run.id).reviews))
    folder = pipeline.store.root / run.id / "packets" / review_id
    form = json.loads((folder / "form.json").read_text(encoding="utf-8"))
    page = (folder / "packet.html").read_text(encoding="utf-8")
    families = {row["family"] for row in form["judgments"]}
    assert 'id="family-all" checked' in page and "<script" not in page  # a CSS filter: the packet stays script-free
    assert all(f'id="family-{f}"' in page and f'data-family="{f}"' in page for f in families)

    wb = openpyxl.load_workbook(folder / "form.xlsx")
    assert wb.sheetnames == ["Judgments", "How to fill", "TraceForge"]
    assert [ws.sheet_state for ws in wb.worksheets] == ["visible", "visible", "veryHidden"]  # Excel's menus cannot show it
    ws = wb["Judgments"]
    header = [c.value for c in ws[1]]
    assert header[:6] == ["#", "family", "kind", "question", "expected answer", "judgment"]
    assert "reference_answer" in header and "reference" not in header and "item_id" not in header
    col = {name: n + 1 for n, name in enumerate(header)}
    assert [ws.cell(r, col["#"]).value for r in range(2, ws.max_row + 1)] == list(range(1, len(form["judgments"]) + 1))
    review = pipeline.review(run.id, review_id)[1]
    assert [ws.cell(r, col["expected answer"]).value for r in range(2, ws.max_row + 1)] == [p.item.private.answer_text for p in review.items]
    seen = " ".join(str(c.value) for sheet in wb.worksheets[:2] for row in sheet.iter_rows() for c in row if c.value is not None)
    assert review_id not in seen and form["packet_digest"] not in seen and not any(row["item_id"] in seen for row in form["judgments"])
    lists = {dv.formula1: str(dv.sqref) for dv in ws.data_validations.dataValidation}
    judgment = openpyxl.utils.get_column_letter(col["judgment"])
    assert lists['"acceptable,material_error"'] == f"{judgment}2:{judgment}{ws.max_row}"  # a single choice of the two
    assert ws.protection.sheet and ws.cell(2, col["#"]).protection.locked and ws.cell(2, col["expected answer"]).protection.locked
    assert not ws.cell(2, col["judgment"]).protection.locked and not ws.cell(2, col["reference_answer"]).protection.locked

    for r in range(2, ws.max_row + 1):
        ws.cell(r, col["judgment"]).value = "acceptable"
    ws.cell(2, col["judgment"]).value = "material_error"  # needs a category and a note
    filled = tmp_path / "filled.xlsx"
    wb.save(filled)
    assert cli([*runs, "gate3", run.id, "--form", str(filled), "--by", BY, "--attest"]) == 2
    assert "needs at least one error category and a note" in capsys.readouterr().err
    ws.cell(2, col["category_1"]).value = "reference_error"
    ws.cell(2, col["category_2"]).value = "reference_error"  # a repeat counts once
    ws.cell(2, col["reference_answer"]).value = "material_error"
    ws.cell(2, col["note"]).value = "The source gives the opposite order."
    wb.save(filled)
    assert cli([*runs, "gate3", run.id, "--form", str(filled), "--by", BY, "--attest"]) == 0
    decision = pipeline.store.read_artifact(pipeline.store.load(run.id), "gate3-" + review_id.removeprefix("review-"), Gate3Decision)
    (wrong,) = [j for j in decision.judgments if j.judgment == "material_error"]
    assert (wrong.item_id, wrong.categories, wrong.criteria, wrong.note) == (
        form["judgments"][0]["item_id"],
        ["reference_error"],
        {"reference": "material_error"},  # the rubric's own name: nothing downstream sees the label
        "The source gives the opposite order.",
    )


def test_a_form_in_the_earlier_layout_is_still_read(tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Judgments"
    ws.append(["item_id", "family", "kind", "question", "judgment", "reference", "category_1", "note"])
    ws.append(["direct-1", "direct", "k", "q?", "material_error", "material_error", "reference_error", "wrong"])
    ws.append(["direct-2", "direct", "k", "q?", "acceptable", None, None, None])
    about = wb.create_sheet("About")
    for row in (["form_version", "traceforge-review-form/0.1.0"], ["review_id", "review-x"], ["packet_digest", "abc"], [], ["Do not edit this sheet."]):
        about.append(row)
    old = tmp_path / "old.xlsx"
    wb.save(old)
    form = read_form_xlsx(old)
    assert (form["review_id"], form["packet_digest"]) == ("review-x", "abc")
    assert [(j["item_id"], j["judgment"], j["criteria"]) for j in form["judgments"]] == [
        ("direct-1", "material_error", {"reference": "material_error"}),
        ("direct-2", "acceptable", {}),
    ]


def test_a_row_number_that_is_not_a_question_is_refused(tmp_path):
    packet = SimpleNamespace(review_id="review-x", items=[], digest=lambda: "abc")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Judgments"
    ws.append(["#", "judgment"])
    ws.append([9, "acceptable"])
    key = wb.create_sheet("TraceForge")
    for row in (["form_version", "v"], ["review_id", packet.review_id], ["packet_digest", "abc"], [], ["#", "item_id"], [1, "direct-1"]):
        key.append(row)
    bad = tmp_path / "bad.xlsx"
    wb.save(bad)
    with pytest.raises(FormError, match="numbered '9'"):
        read_form_xlsx(bad)


def test_the_page_shows_no_internal_ids_or_digests(pipeline, tmp_path):
    run, sid, items = with_items(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    run, review, packet, _ = pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY, options=ReviewOptions(census=True))
    page = render_packet_html(packet)
    appendix = page.index("Technical appendix")
    visible = re.sub(r"<[^>]+>", " ", page[:appendix])  # text a reader sees; link targets are attributes
    assert review.review_id not in visible and packet.digest() not in visible and "rubric/" not in visible
    assert not any(p.item.item_id in visible for p in packet.items)
    assert not any(f.ref in visible for p in packet.items for f in p.facts)
    assert "reference_answer" in visible and "Question 1 of" in visible
    assert "not needed for judging" in page[appendix:].lower()  # the raw record stays, labelled


def test_a_workbook_from_elsewhere_is_refused(tmp_path):
    other = tmp_path / "other.xlsx"
    openpyxl.Workbook().save(other)
    with pytest.raises(FormError, match="not a TraceForge review workbook"):
        read_form_xlsx(other)
    junk = tmp_path / "junk.xlsx"
    junk.write_text("not a workbook", encoding="utf-8")
    with pytest.raises(FormError, match="cannot be read as an Excel workbook"):
        read_form_xlsx(junk)


def test_cli_designated_route_prints_the_token_once(pipeline, tmp_path, capsys):
    run, sid, _ = with_items(pipeline, make_cti_bundle(tmp_path / "b", rows=CONSISTENT_ROWS))
    runs = ["--runs", str(pipeline.store.root)]
    assert cli([*runs, "request-review", run.id, sid, "--route", "designated", "--reviewer", EXPERT, "--by", BY, "--per-family", "1"]) == 0
    out = capsys.readouterr().out
    token = out.split("token (shown once, not stored; send it to the reviewer with the packet): ")[1].split()[0]
    review = next(iter(pipeline.store.load(run.id).reviews))
    assert pipeline.open_review(run.id, review, token).review_id == review
    assert cli([*runs, "withdraw-review", run.id, review, "--by", BY, "--note", "wrong reviewer"]) == 0
    assert pipeline.store.load(run.id).state is RunState.FROZEN
