import json

import pytest

from test_chronocti_adapter import make_bundle as make_cti_bundle
from test_describe import Scripted, pipeline  # noqa: F401  (fixture)
from test_freeze import approve_all
from test_review import submit, with_items  # noqa: F401
from test_run import BY, CONSISTENT_ROWS, approve1
from traceforge.capability import Family
from traceforge.describe import LLMError, LLMResponse
from traceforge.freeze import fact_index
from traceforge.freeze.boundary import text_policies
from traceforge.ingest import ingest
from traceforge.link import LinkOptions, LinkSet, link_episode, split_sentences, units_of, windows
from traceforge.link.linker import RECALL_INSTRUCTIONS, check
from traceforge.package import verify_package
from traceforge.review import ReviewOptions, Route
from traceforge.review.render import render_packet_html
from traceforge.run import Action, ConsentRequired, Gate2Request, InvalidTransition, LinkInterrupted, RunState
from traceforge.run.__main__ import main as cli
from traceforge.run.models import FamilyApproval
from traceforge.trace.model import Pointer, Provenance

R1 = (
    "The intrusion began with a phishing email sent to finance staff.\n"
    "One employee opened the attachment and enabled its macro. "
    "Opening the macro launched a PowerShell script at the same time.\n"
    "The script was saved under the name of a Windows system file. "
    "Finally the script downloaded further tools from a remote server."
)
R2 = "Days later the actor ran systeminfo while also checking the logged-in user with whoami."
BEFORE, OVERLAP = "relation:T1566->T1204:before:NEXT", "relation:T1204->T1059:overlap:OVERLAP"
R1_LINKS = [
    ("event:T1566", 1, "began with a phishing email"),
    ("event:T1204", 2, "opened the attachment and enabled its macro"),
    ("event:T1204", 3, "Opening the macro launched"),
    ("event:T1059", 3, "launched a PowerShell script"),
    ("event:T1036", 4, "saved under the name of a Windows system file"),
    ("event:T1105", 5, "downloaded further tools from a remote server"),
    (BEFORE, 2, "One employee opened the attachment"),
    (OVERLAP, 3, "launched a PowerShell script at the same time"),
]
R2_LINKS = [
    ("event:T1082", 1, "the actor ran systeminfo"),
    ("event:T1033", 1, "checking the logged-in user with whoami"),
    ("relation:T1082->T1033:concurrent:CONCURRENT", 1, "ran systeminfo while also checking"),
]
LOCAL = LinkOptions(provider="local", model="scripted-1")
NONE = json.dumps({"links": []})  # the recall pass finds nothing more


def answer(links):
    return json.dumps({"links": [{"fact": f, "sentence": n, "quote": q} for f, n, q in links]})


def reports(root):
    bundle = make_cti_bundle(root, rows=CONSISTENT_ROWS)
    (bundle / "reports" / "r-1.md").write_bytes(R1.encode("utf-8"))  # exact characters: no CRLF on Windows
    (bundle / "reports" / "r-2.md").write_bytes(R2.encode("utf-8"))
    return bundle


def linked_run(p, root, client=None, consent_by=None):
    run = approve1(p, p.start(reports(root)))
    client = client or Scripted(answer(R1_LINKS), NONE, answer(R2_LINKS), NONE)
    return p.link(run.id, LOCAL, actor=BY, consent_by=consent_by, client=client)


def frozen_with_links(p, root, client=None, consent_by=None):
    run, links = linked_run(p, root, client, consent_by)
    run, report, digest = p.build_report(run.id)
    decision, _ = approve_all(report, ingest(reports(root.parent / (root.name + "-copy"))).dataset)
    request = Gate2Request(
        action=Action.APPROVE,
        decided_by=BY,
        report_digest=digest,
        families=[
            FamilyApproval(family=a.family, acknowledged_weaknesses=[w.id for w in a.weaknesses], acknowledged_caveats=bool(a.caveats))
            for a in decision.approved
        ],
    )
    p.gate2(run.id, request)
    return p.freeze(run.id, actor=BY), report


# ------------------------------------------------------------------ sentences and checks


def test_sentences_are_lines_split_at_sentence_ends():
    text = "The actor sent mail, e.g. to staff. Then a macro ran!\n\n- Downloaded a tool\n## Heading\nno end"
    assert [text[a:b] for a, b in split_sentences(text)] == [
        "The actor sent mail, e.g. to staff.",
        "Then a macro ran!",
        "- Downloaded a tool",
        "## Heading",
        "no end",
    ]


def test_a_link_needs_a_known_fact_a_real_sentence_and_its_own_words(tmp_path):
    ds = ingest(reports(tmp_path / "b")).dataset
    ep = next(e for e in ds.episodes if e.id == "r-1")
    units = units_of(ep, ds)
    keys = {"event:T1566", BEFORE}
    entries = [
        {"fact": "event:T1566", "sentence": 1, "quote": "began  with a PHISHING email"},  # spacing and case are forgiven
        {"fact": "event:T9999", "sentence": 1, "quote": "began with a phishing email"},
        {"fact": BEFORE, "sentence": 9, "quote": "One employee opened"},
        {"fact": BEFORE, "sentence": 2, "quote": "the employee clicked a link"},
        {"fact": BEFORE, "sentence": 2, "quote": "opened"},
        {"fact": BEFORE, "sentence": True, "quote": "One employee opened the attachment"},
    ]
    valid, problems = check(json.dumps({"links": entries}), units, keys)
    assert valid == [("event:T1566", 1, "began  with a PHISHING email")]
    assert [p.split(": ", 1)[1] for p in problems] == [
        "'event:T9999' is not one of the facts",
        "sentence 9 does not exist",
        "the quote is not in sentence 2",
        "the quote is too short to show anything; copy a few words",
        "sentence True does not exist",
    ]
    assert check("not json", units, keys) == (None, ["the output is not JSON"])


def test_one_repair_then_invalid_entries_are_dropped_and_word_matches_added(tmp_path):
    ds = ingest(reports(tmp_path / "b")).dataset
    ep = next(e for e in ds.episodes if e.id == "r-1")
    first = answer([("event:T1204", 2, "clicked a link in the email")])
    second = answer([("event:T1204", 2, "opened the attachment"), ("event:T1059", 9, "a PowerShell script")])
    client = Scripted(first, second, NONE)
    result = link_episode(ep, ds, client, LOCAL)
    assert result.status == "accepted" and result.repaired and len(result.requests[0].attempts) == 2
    assert "the quote is not in sentence 2" in client.requests[1].system  # the repair names what was wrong
    assert result.dropped == ["links[1]: sentence 9 does not exist"]
    by = {(lk.fact, lk.sentence): lk.by for lk in result.links}
    assert by == {("event:T1204", 2): "model", ("event:T1566", 1): "word-match"}  # "phishing" names T1566
    assert result.targets == 7 and result.linked == 2  # 5 events, 2 labelled relations
    no = LLMResponse(None, "m", "refusal")
    declined = link_episode(ep, ds, Scripted(no, no), LOCAL)
    assert declined.status == "rejected" and len(declined.attempts) == 2 and [lk.by for lk in declined.links] == ["word-match"]
    assert declined.recall == "incomplete"  # the recall pass still looked for the word-matched event, and was declined too


def test_windows_cover_every_sentence_in_order_and_overlap(tmp_path):
    ds = ingest(reports(tmp_path / "b")).dataset
    units = units_of(next(e for e in ds.episodes if e.id == "r-1"), ds)
    assert windows(units, 10**6, 3) == [units]
    parts = windows(units, 200, 1)
    assert [(w[0].n, w[-1].n) for w in parts] == [(1, 3), (3, 5)]
    assert all(sum(len(u.text) for u in w) <= 200 for w in parts)
    tiny = windows(units, 1, 5)  # each sentence alone, and an overlap that large still moves on
    assert [[u.n for u in w] for w in tiny] == [[1], [2], [3], [4], [5]]


WINDOWED = LinkOptions(provider="local", model="scripted-1", window_chars=200, overlap=1, recall=False)


def test_a_long_text_is_read_in_windows_and_their_links_combine(tmp_path):
    ds = ingest(reports(tmp_path / "b")).dataset
    ep = next(e for e in ds.episodes if e.id == "r-1")
    first = [lk for lk in R1_LINKS if lk[1] <= 3] + [("event:T1105", 5, "downloaded further tools")]  # 5 is not in this window
    second = [lk for lk in R1_LINKS if lk[1] >= 3]  # sentence 3 again: the windows overlap
    client = Scripted(answer(first), answer(first), answer(second))
    result = link_episode(ep, ds, client, WINDOWED)
    assert [json.loads(r.user)["sentences"][0]["n"] for r in client.requests] == [1, 1, 3]
    assert [(r.step, r.first, r.last, len(r.attempts)) for r in result.requests] == [("link", 1, 3, 2), ("link", 3, 5, 1)]
    assert result.status == "accepted" and result.windows == 2 and result.recall == "not-run"
    assert result.dropped == ["sentences 1-3: links[6]: sentence 5 does not exist"]
    assert {(lk.fact, lk.sentence) for lk in result.links} == {(f, n) for f, n, _ in R1_LINKS}
    assert all(lk.by == "model" for lk in result.links)


def test_a_window_without_usable_output_drops_all_the_models_links(tmp_path):
    ds = ingest(reports(tmp_path / "b")).dataset
    ep = next(e for e in ds.episodes if e.id == "r-1")
    first = [lk for lk in R1_LINKS if lk[1] <= 3]
    result = link_episode(ep, ds, Scripted(answer(first), "not json", "not json"), WINDOWED)
    assert result.status == "rejected" and [r.readable for r in result.requests] == [True, False]
    assert [(lk.fact, lk.by) for lk in result.links] == [("event:T1566", "word-match")]  # half the text would miss mentions


def test_the_recall_pass_adds_missed_mentions_only_to_facts_with_links(tmp_path):
    ds = ingest(reports(tmp_path / "b")).dataset
    ep = next(e for e in ds.episodes if e.id == "r-1")
    first = [("event:T1566", 1, "began with a phishing email"), ("event:T1059", 4, "The script was saved"), R1_LINKS[5]]
    recall = [
        ("event:T1059", 3, "launched a PowerShell script"),  # missed: it comes before the one found
        ("event:T1036", 4, "saved under the name of a Windows system file"),  # had no links, so it stays withheld
        ("event:T1059", 4, "The script was saved"),  # already found
        (BEFORE, 2, "One employee opened the attachment"),  # relations are not recalled
    ]
    client = Scripted(answer(first), answer(recall), answer(recall))
    result = link_episode(ep, ds, client, LOCAL)
    ask = client.requests[1]
    assert ask.system.startswith(RECALL_INSTRUCTIONS[:60])
    assert {f["key"]: f["found"] for f in json.loads(ask.user)["facts"]} == {"event:T1566": [1], "event:T1059": [4], "event:T1105": [5]}
    assert result.status == "accepted" and result.recall == "done" and result.recall_targets == 3
    assert [(r.step, len(r.attempts)) for r in result.requests] == [("link", 1), ("recall", 2)]
    assert result.dropped == [
        "recall pass: links[1]: 'event:T1036' is not one of the facts",
        f"recall pass: links[3]: {BEFORE!r} is not one of the facts",
    ]
    t1059 = {lk.sentence: lk.by for lk in result.links if lk.fact == "event:T1059"}
    assert t1059 == {3: "recall", 4: "model"}
    assert min(lk.start for lk in result.links if lk.fact == "event:T1059") == R1.index("Opening the macro")  # the cut moves earlier
    assert not any(lk.fact == "event:T1036" for lk in result.links)


def test_an_unreadable_recall_pass_keeps_the_first_links_and_says_so(tmp_path):
    ds = ingest(reports(tmp_path / "b")).dataset
    ep = next(e for e in ds.episodes if e.id == "r-1")
    result = link_episode(ep, ds, Scripted(answer(R1_LINKS), "not json", "not json"), LOCAL)
    assert result.status == "accepted" and result.recall == "incomplete" and result.linked == 7
    assert {lk.by for lk in result.links} == {"model"}


def test_gold_pointers_serialise_as_before_and_derived_ones_say_so():
    gold = Pointer(source_id="r", kind="text_span", start=1, end=4)
    assert "provenance" not in gold.model_dump(mode="json")  # earlier seals keep their digests
    derived = gold.model_copy(update={"provenance": Provenance.DERIVED})
    assert derived.model_dump(mode="json")["provenance"] == "derived" and Pointer.model_validate_json(derived.model_dump_json()) == derived


# ------------------------------------------------------------------ the run


def test_linking_sits_between_gate1_and_the_report_and_is_applied_from_then_on(pipeline, tmp_path):
    run, links = linked_run(pipeline, tmp_path / "b")
    assert run.state is RunState.MAPPING_APPROVED and run.link_set and run.link_digest == links.digest()
    assert run.history[-1].kind == "linked" and links.counts()["linked"] == 10 and links.counts()["targets"] == 10
    assert links.counts()["recall_done"] == 2 and links.counts()["by_recall"] == 0
    run, report, _ = pipeline.build_report(run.id)
    direct = next(v for v in report.families if v.family is Family.DIRECT)
    reqs = {r.id: r for r in direct.requirements}
    assert reqs["answers-bound-to-source"].passed == reqs["answers-bound-to-source"].evaluated  # now checkable against the text
    assert "only by TraceForge's evidence links" in reqs["facts-not-derived"].example_failure  # but the links need audit
    assert direct.status.value == "supported_with_caveats"

    # linking again with other settings sends the run back to have its report rebuilt
    run, words = pipeline.link(run.id, LinkOptions(provider="word-match", model="word-match-v1"), actor=BY)
    assert run.state is RunState.MAPPING_APPROVED and run.report_digest is None and run.link_set != links and run.history[-1].detail["report_discarded"]
    assert {lk.by for e in words.episodes.values() for lk in e.links} == {"word-match"}
    with pytest.raises(InvalidTransition, match="already linked with these settings"):
        pipeline.link(run.id, LinkOptions(provider="word-match", model="word-match-v1"))


def test_outside_text_needs_consent_and_an_interruption_keeps_progress(pipeline, tmp_path):
    run = approve1(pipeline, pipeline.start(reports(tmp_path / "b")))
    remote = Scripted(answer(R1_LINKS))
    remote.leaves_machine = True
    with pytest.raises(ConsentRequired, match="texts would be sent"):
        pipeline.link(run.id, LOCAL, client=remote)
    flaky = Scripted(answer(R1_LINKS), NONE, LLMError("server down", True))
    with pytest.raises(LinkInterrupted, match="1 episodes kept"):
        pipeline.link(run.id, LOCAL, client=flaky)
    run = pipeline.store.load(run.id)
    assert run.link_set is None and run.history[-1].kind == "link-interrupted"
    run, links = pipeline.link(run.id, LOCAL, client=Scripted(answer(R2_LINKS), NONE))  # resumes with r-2 only
    assert set(links.episodes) == {"r-1", "r-2"} and run.link_set is not None


def test_the_freeze_cuts_text_before_the_first_linked_held_back_event(pipeline, tmp_path):
    run, report = frozen_with_links(pipeline, tmp_path / "b")
    predictive = next(v for v in report.families if v.family is Family.PREDICTIVE)
    assert any("TraceForge's evidence links first mention" in c for c in predictive.caveats)
    plan, views = pipeline.frozen(run.id)
    r1 = next(e for e in plan.episodes if e.episode_id == "r-1")
    (policy,) = r1.texts
    assert policy.shown == "truncated" and views["r-1"].texts["r-1"] == R1[: R1.index("One employee")]
    shown = views["r-1"].episode
    assert [e.id for e in shown.events] == ["T1566"]
    # the seal covers the links: a changed link set is refused
    path = pipeline.store._artifact_path(run.id, run.attempt, run.link_set)
    links = LinkSet.model_validate_json(path.read_text(encoding="utf-8"))
    links.episodes["r-1"].links.pop()
    path.write_text(links.model_dump_json(), encoding="utf-8")
    with pytest.raises(InvalidTransition, match="does not match the digest"):
        pipeline.frozen(run.id)


def test_a_held_back_relation_is_told_where_its_events_are(tmp_path):
    ds = ingest(reports(tmp_path / "b")).dataset
    ep = next(e for e in ds.episodes if e.id == "r-1")
    index = fact_index(ep)
    for key in ("event:T1204", "event:T1059"):
        index[key].evidence.append(Pointer(source_id="r-1", kind="text_span", start=70, end=90, provenance=Provenance.DERIVED))
    private = {"event:T1204", "event:T1059", OVERLAP}
    (policy,) = text_policies(ep, ds.sources, private)
    assert (policy.shown, policy.cut_at) == ("truncated", 70)  # the relation has no span of its own
    (policy,) = text_policies(ep, ds.sources, private | {"event:T1036"})
    assert policy.shown == "withheld"  # an event with no span cannot be located


def test_items_packets_and_packages_show_that_links_are_derived(pipeline, tmp_path):
    run, _ = frozen_with_links(pipeline, tmp_path / "b")
    pipeline.language(run.id)
    run, items = pipeline.items(run.id, actor=BY)
    assert {i.quality.answer_evidence for i in items.items} == {"linked"}
    sid = next(iter(run.item_sets))
    run, review, packet, _ = pipeline.request_review(run.id, sid, Route.SELF_ATTESTED, BY)
    spans = [e for pi in packet.items for f in pi.facts for e in f.evidence if e.kind == "text_span"]  # not the label rows
    assert spans and all(e.derived and "linked by TraceForge" in e.pointer and e.pointer.startswith("reports/") for e in spans)
    run, package, folder = pipeline.package(run.id, sid, draft=True)
    assert verify_package(folder) == []
    receipts = json.loads((folder / "public" / "receipts.json").read_text(encoding="utf-8"))
    assert receipts["evidence_links"]["link_set"] == run.link_set and receipts["evidence_links"]["counts"]["linked"] == 10
    sheet = (folder / "public" / "datasheet.md").read_text(encoding="utf-8")
    assert "Evidence linking:" in sheet and "only through TraceForge's evidence links" in sheet
    assert "No text left this machine for linking." in sheet


def test_a_census_review_shows_every_item_and_where_each_text_is_cut(pipeline, tmp_path):
    run, _ = frozen_with_links(pipeline, tmp_path / "b")
    pipeline.language(run.id)
    run, items = pipeline.items(run.id, actor=BY)
    run, review, packet, _ = pipeline.request_review(run.id, next(iter(run.item_sets)), Route.SELF_ATTESTED, BY, options=ReviewOptions(census=True))
    assert sorted(p.item.item_id for p in packet.items) == sorted(i.item_id for i in items.items)
    assert all(s.population == len(s.sampled) for s in review.samples)
    r1 = next(c for p in packet.items for c in p.context if c.episode_id == "r-1")
    assert {f.name for f in r1.held_back} >= {"User Execution", "Command and Scripting Interpreter"}
    (audit,) = r1.text_audit
    assert audit.shown == "truncated" and [s.shown for s in audit.sentences] == ["yes", "no", "no", "no", "no"]
    first, second = audit.sentences[0], audit.sentences[1]
    assert [(f.key, f.held_back, f.linked) for f in first.facts] == [("event:T1566", False, True)]
    assert ("event:T1204", True, True) in [(f.key, f.held_back, f.linked) for f in second.facts]
    page = render_packet_html(packet)
    assert page.count('id="cut-r-1"') == 1 and "the public text ends here" in page and 'class="leak"' not in page
    n = len(packet.items)
    assert page.count('<div class="card">') == n and page.count("<h3>Facts the item rests on</h3>") == n  # the table is collapsed
    assert page.count("<h3>Quality and caveats</h3>") == n and page.count('id="report-r-1"') == 1  # the annotation once
    assert page.count('href="#report-r-1"') == sum("r-1" in p.item.public.context_episode_ids for p in packet.items)
    assert "<b>Phishing before User Execution</b>" in page or "<b>User Execution</b>" in page  # facts by name, keys after
    assert f"Questions 1&ndash;{n}: record each in <b>form.xlsx</b>" in page and "<h3>Full rubric</h3>" in page


def test_the_public_half_leaves_out_pointers_into_hidden_text(pipeline, tmp_path):
    told_again = (*R1_LINKS, ("event:T1566", 5, "downloaded further tools from a remote server"))  # after the cut
    remote = Scripted(answer(told_again), NONE, answer(R2_LINKS), NONE)
    remote.leaves_machine = True
    run, _ = frozen_with_links(pipeline, tmp_path / "b", client=remote, consent_by=BY)
    pipeline.language(run.id)
    run, items = pipeline.items(run.id, actor=BY)
    run, package, folder = pipeline.package(run.id, next(iter(run.item_sets)), draft=True)
    assert verify_package(folder) == []
    public = {r["episode_id"]: r for p in folder.glob("public/*/episodes.jsonl") for r in map(json.loads, p.read_text("utf-8").splitlines())}
    held = {r["episode_id"]: r for p in folder.glob("private/*/held_back.jsonl") for r in map(json.loads, p.read_text("utf-8").splitlines())}
    for row in public.values():  # no public pointer leads past the public text
        lengths = {sid: len(t) for sid, t in row["texts"].items()}
        spans = [p for kind in ("events", "relations", "outcomes") for f in row["episode"][kind] for p in f["evidence"] if p["kind"] == "text_span"]
        assert all(p["source_id"] in lengths and p["end"] <= lengths[p["source_id"]] for p in spans)
    (t1566,) = public["r-1"]["episode"]["events"]
    assert [p["start"] for p in t1566["evidence"]] == [0]  # the first sentence, which is public
    later = R1.index("Finally")
    hidden = {k: [(p["source_id"], p["kind"], p["start"], p["end"], p["provenance"]) for p in v] for k, v in held["r-1"]["hidden_evidence"].items()}
    assert hidden == {"event:T1566": [("r-1", "text_span", later, len(R1), "derived")]}
    sheet = (folder / "public" / "datasheet.md").read_text(encoding="utf-8")
    assert "including the parts later cut or withheld, was sent to" in sheet


def test_cli_links_with_word_match_and_shows_the_links(pipeline, tmp_path, capsys):
    run = approve1(pipeline, pipeline.start(reports(tmp_path / "b")))
    runs = ["--runs", str(pipeline.store.root)]
    assert cli([*runs, "show-links", run.id]) == 2
    capsys.readouterr()
    assert cli([*runs, "link", run.id, "--provider", "word-match", "--by", BY]) == 0
    out = capsys.readouterr().out
    assert "1 of 10 facts without evidence now linked" in out and "evidence links: links-" in out
    assert cli([*runs, "show-links", run.id]) == 0
    assert "event:T1566  [S1, word-match]  The intrusion began with a phishing email" in capsys.readouterr().out
