import io
import json
import os
import tempfile
import time
import zipfile

os.environ["TF_DATA"] = tempfile.mkdtemp()
os.environ["TF_PUBLIC_URL"] = "http://testserver"
os.environ["TF_SECURE_COOKIE"] = "0"
os.environ["TF_HOST_CODE"] = ""

import pytest
from fastapi.testclient import TestClient

from tfapp import config, jobs, uploads
from tfapp.main import app

B = {"by": "Tester"}


@pytest.fixture
def client():
    return TestClient(app, raise_server_exceptions=False)


def wait(c, pid, kind="done"):
    for _ in range(1200):
        j = c.get(f"/api/projects/{pid}/job").json()
        if j["status"] != "running":
            assert j["status"] == kind, j
            return j
        time.sleep(0.05)
    raise AssertionError("job never finished")


def sample(c, sid):
    r = c.post("/api/projects/sample", json={"id": sid})
    assert r.status_code == 200, r.text
    pid = r.json()["id"]
    assert c.post(f"/api/projects/{pid}/read", json={"mode": "replay", **B}).status_code == 200
    c.post(f"/api/projects/{pid}/job/skip")
    wait(c, pid)
    return pid


def to_gate2(c, pid, correct=False, link=False):
    card = c.get(f"/api/projects/{pid}/card").json()
    if correct:
        assert card["correction"]
        r = c.post(f"/api/projects/{pid}/plan", json={"kind": "correction", "mapping_digest": card["mapping_digest"], **B})
        assert r.status_code == 200, r.text
        card = c.get(f"/api/projects/{pid}/card").json()
    r = c.post(f"/api/projects/{pid}/gate1", json={"review_digest": card["review_digest"], "link": link, **B})
    assert r.status_code == 200, r.text
    wait(c, pid)
    return card, c.get(f"/api/projects/{pid}/report").json()


def approve(c, pid, rep):
    fams = [{"family": f["family"], "acknowledged_weaknesses": [w["id"] for w in f["weaknesses"]], "acknowledged_caveats": bool(f["caveats"])}
            for f in rep["families"] if f["status"] != "not_supported"]
    r = c.post(f"/api/projects/{pid}/gate2", json={"digest": rep["digest"], "families": fams, **B})
    assert r.status_code == 200, r.text
    assert c.post(f"/api/projects/{pid}/build", json={"writer": "template", **B}).status_code == 200
    wait(c, pid)


def judge(packet, **extra):
    return {"digest": packet["digest"], "judgments": [{"item_id": i["id"], "judgment": "acceptable"} for i in packet["items"]], **B, **extra}


@pytest.mark.parametrize("sid", ["simphysqa-spq02-pairs", "chronocti-eval", "simglucose-t1d", "h2-sim-events"])
def test_whole_flow(client, sid):
    c = client
    pid = sample(c, sid)
    card, rep = to_gate2(c, pid, correct=sid.startswith("simphysqa"), link=sid == "chronocti-eval")
    status = {f["family"]: f["status"] for f in rep["families"]}
    if sid == "chronocti-eval":
        assert status["counterfactual"] == "not_supported"
    if sid.startswith("simphysqa"):
        assert card["episodes"] == 16 and set(status.values()) == {"supported"}
    approve(c, pid, rep)
    assert c.get(f"/api/projects/{pid}/items").json()["total"] > 0
    r = c.post(f"/api/projects/{pid}/review", json={"route": "self", "per_family": 1, **B})
    assert r.status_code == 200, r.text
    packet = c.get(f"/api/projects/{pid}/review").json()
    html = c.get(f"/api/projects/{pid}/review/packet.html")
    assert "sandbox" in html.headers["content-security-policy"]
    assert c.post(f"/api/projects/{pid}/gate3", json=judge(packet)).status_code == 409  # no attestation
    r = c.post(f"/api/projects/{pid}/gate3", json=judge(packet, attest=True))
    assert r.status_code == 200 and r.json()["decision"]["outcome"] == "packageable"
    assert c.post(f"/api/projects/{pid}/package", json=B).status_code == 200
    wait(c, pid)
    info = c.get(f"/api/projects/{pid}/package").json()
    assert info["status"] == "final" and info["stamp"] == config.EXPECTED_STAMP
    z = zipfile.ZipFile(io.BytesIO(c.get(f"/api/projects/{pid}/package/public.zip").content))
    assert z.namelist()
    for body in [json.dumps(c.get(f"/api/projects/{pid}").json()), html.text, *[z.read(n).decode() for n in z.namelist()]]:
        assert str(config.DATA) not in body and "aashraf" not in body and json.dumps(str(config.DATA))[1:-1] not in body


def test_mixed_result_offers_a_rebuild_with_another_writer_only(client):
    c = client
    pid = sample(c, "simphysqa-spq02-pairs")
    _, rep = to_gate2(c, pid, correct=True)
    approve(c, pid, rep)
    first = c.get(f"/api/projects/{pid}").json()["items_id"]
    assert c.get(f"/api/projects/{pid}/writers").json()["template"]["problem"] is None
    assert c.post(f"/api/projects/{pid}/review", json={"route": "self", "per_family": 1, **B}).status_code == 200
    packet = c.get(f"/api/projects/{pid}/review").json()
    failed = packet["items"][0]["family"]
    body = judge(packet, attest=True)
    for j, item in zip(body["judgments"], packet["items"]):
        if item["family"] == failed:
            j.update(judgment="material_error", categories=["reference_error"], note="the reference answer is wrong")
    r = c.post(f"/api/projects/{pid}/gate3", json=body)
    assert r.status_code == 200, r.text
    d = r.json()["decision"]
    assert d["outcome"] == "packageable" and {f["family"]: f["outcome"] for f in d["families"]}[failed] == "regenerate"
    p = r.json()
    rev = next(v for v in p["reviews"].values() if v["status"] == "decided")
    assert rev["current"] and rev["item_set"] == first
    # the same wording would build the same questions, which cannot be reviewed twice
    assert c.get(f"/api/projects/{pid}/writers").json()["template"]["problem"]
    r = c.post(f"/api/projects/{pid}/build", json={"writer": "template", **B})
    assert r.status_code == 409 and "already reviewed" in r.text
    assert c.post(f"/api/projects/{pid}/package", json=B).status_code == 200
    wait(c, pid)
    p = c.get(f"/api/projects/{pid}").json()
    assert [k["current"] for k in p["packages"].values()] == [True]
    assert c.get(f"/api/projects/{pid}/decision").json()["outcome"] == "packageable"


def test_designated_review_needs_token_and_isolation(client):
    c = client
    pid = sample(c, "simphysqa-spq02-pairs")
    _, rep = to_gate2(c, pid, correct=True)
    approve(c, pid, rep)
    r = c.post(f"/api/projects/{pid}/review", json={"route": "designated", "reviewer": "x@example.org", "per_family": 1, **B})
    made = r.json()["review_made"]
    rid, token = made["review_id"], made["link"].split("#")[1]
    assert c.get(f"/api/projects/{pid}/review").status_code == 409  # the owner does not judge it
    other = TestClient(app, raise_server_exceptions=False)
    assert other.get(f"/api/projects/{pid}").status_code == 404
    assert other.get(f"/api/reviews/{rid}", headers={"x-review-token": "wrong"}).status_code == 409
    assert other.get(f"/api/reviews/{rid}").status_code == 409
    packet = other.get(f"/api/reviews/{rid}", headers={"x-review-token": token}).json()
    r = other.post(f"/api/reviews/{rid}/decide", json=judge(packet), headers={"x-review-token": token})
    assert r.status_code == 200, r.text
    assert other.get(f"/api/reviews/{rid}", headers={"x-review-token": token}).status_code == 404


def post(c, files, **kw):
    return c.post("/api/projects", files=[("files", f) for f in files], data={"name": "n", "domain": "other", **kw})


def zipped(entries):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in entries.items():
            z.writestr(k, v)
    return ("a.zip", b.getvalue())


def test_upload_plain_csv(client):
    r = post(client, [("data.csv", b"t,v\n1,2\n2,3\n"), ("note.txt", b"hello")])
    assert r.status_code == 200, r.text
    assert r.json()["shape"] == {"tables": [{"id": "data", "file": "data.csv", "rows": 2}], "documents": 1}
    # live needs consent, named model, and replay is only for prepared sets
    pid = r.json()["id"]
    assert client.post(f"/api/projects/{pid}/read", json={"mode": "replay", **B}).status_code == 409
    assert client.post(f"/api/projects/{pid}/read", json={"mode": "live", "provider": "nope", **B}).status_code == 409


def test_manifest_pattern_cannot_escape(client):
    (config.DATA / "secret.txt").write_text("SERVER SECRET")
    for pattern in ("../../../../secret.txt", "../**/*.txt"):
        m = {"manifest_version": "1", "dataset_id": "x", "domain": "x", "tables": [{"id": "t", "path": "t.csv"}], "documents": [{"path": "reports", "pattern": pattern}]}
        r = post(client, [zipped({"manifest.json": json.dumps(m), "t.csv": "a,b\n1,2\n", "reports/a.txt": "hi"})])
        assert r.status_code == 200
        assert r.json()["shape"]["documents"] == 1


@pytest.mark.parametrize("files", [
    [zipped({"../x.csv": "a\n1\n"})],
    [zipped({"C:/x.csv": "a\n1\n"})],
    [("a.zip", b"not a zip")],
    [("x.xlsx", b"not excel")],
    [("x.exe", b"MZ")],
    [("x.csv", b"")],
    [("x.json", b"{bad")],
    [("x.json", b"[" * 200000)],
])
def test_bad_uploads_refused_and_removed(client, files):
    r = post(client, files)
    assert r.status_code == 409, r.text
    assert client.get("/api/projects").json() == []


def test_limits(client, monkeypatch):
    assert post(client, [("x.csv", b"a\n" + b"1\n" * (6 * config.MB))]).status_code == 413
    monkeypatch.setattr(config, "MAX_UNPACKED", 1000)
    assert post(client, [zipped({"x.csv": "a\n" + "1\n" * 5000})]).status_code == 409
    assert post(client, [zipped({f"{i}.csv": "a\n1\n" for i in range(config.MAX_FILES + 1)})]).status_code == 409


def test_cross_site_write_refused(client):
    r = client.post("/api/projects/sample", json={"id": "chronocti-eval"}, headers={"origin": "https://evil.example"})
    assert r.status_code == 403


def test_live_needs_consent_and_counts(client, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    pid = client.post("/api/projects/sample", json={"id": "chronocti-eval"}).json()["id"]
    r = client.post(f"/api/projects/{pid}/read", json={"mode": "live", "provider": "openai", **B})
    assert r.status_code == 409 and "Agree" in r.text
    monkeypatch.setattr(config, "DAILY_USD", 0.0)
    r = client.post(f"/api/projects/{pid}/read", json={"mode": "live", "provider": "openai", "consent": True, **B})
    assert r.status_code == 409 and "budget" in r.text


def test_live_steps_are_shown_and_failures_are_plain(client, monkeypatch):
    """A scripted model: its steps reach the page as they happen, and a provider's own words do not."""
    from traceforge.describe import LLMError, LLMResponse

    from tfapp import main

    class Scripted:
        provider, model, leaves_machine = "openai", "gpt-5.6-sol", True
        n = 0

        def complete(self, request):
            Scripted.n += 1
            if Scripted.n == 1:
                return LLMResponse(json.dumps({"reason": "look", "tool": "overview", "argument": None, "final": None, "plan": None}), "m", "stop")
            raise LLMError("secret provider detail", False)

    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setattr(main, "make_reading_client", lambda o: Scripted())
    pid = client.post("/api/projects/sample", json={"id": "chronocti-eval"}).json()["id"]
    r = client.post(f"/api/projects/{pid}/read", json={"mode": "live", "provider": "openai", "consent": True, **B})
    assert r.status_code == 200, r.text
    j = wait(client, pid, "failed")
    assert [e["kind"] for e in j["events"]] == ["thinking", "step", "result", "thinking"]
    assert "secret" not in json.dumps(j)
    assert client.get(f"/api/projects/{pid}").json()["state"] is None


def test_email_needs_setup(client):
    pid = sample(client, "simphysqa-spq02-pairs")
    _, rep = to_gate2(client, pid, correct=True)
    approve(client, pid, rep)
    r = client.post(f"/api/projects/{pid}/review", json={"route": "designated", "reviewer": "x@example.org", "send_email": True, **B})
    assert r.status_code == 409
    assert client.get(f"/api/projects/{pid}").json()["open_review"] is None


def test_resend_goes_over_https(monkeypatch):
    from tfapp import mail

    sent = []

    class Reply(io.BytesIO):
        pass

    monkeypatch.setattr(config, "SMTP", {"HOST": "smtp.resend.com", "PORT": "465", "USER": "resend", "PASSWORD": "k", "FROM": "TraceForge <review@mail.example.org>"})
    monkeypatch.setattr(mail.urllib.request, "urlopen", lambda r, timeout: sent.append(r) or Reply(b"{}"))
    mail.send_review("x@example.org", "https://example.org/review/r#t", 5, "1 January 2027")
    body = json.loads(sent[0].data)
    assert sent[0].full_url == "https://api.resend.com/emails" and body["to"] == ["x@example.org"]
    assert body["from"] == "TraceForge <review@mail.example.org>" and "https://example.org/review/r#t" in body["text"]
    with pytest.raises(ValueError):
        mail.send_review("x@example.org,y@example.org", "l", 1, "d")


@pytest.mark.parametrize("sid", ["simphysqa-spq02-pairs", "chronocti-eval", "h2-sim-events"])
def test_packet_page_keeps_every_word(client, sid, monkeypatch):
    from html import escape

    from traceforge.review.render import render_packet_html

    from tfapp import main
    from tfapp import packet_page as pp

    packets = []
    monkeypatch.setattr(main, "packet_page", lambda p: packets.append(p) or pp.packet_page(p))
    pid = sample(client, sid)
    _, rep = to_gate2(client, pid, correct=sid.startswith("simphysqa"), link=sid == "chronocti-eval")
    approve(client, pid, rep)
    client.post(f"/api/projects/{pid}/review", json={"route": "self", "per_family": 3, **B})
    ours = client.get(f"/api/projects/{pid}/review/packet.html").text
    packet = packets[0]
    before = packet.digest()
    core = render_packet_html(packet)
    assert 'class="work"' in ours and "<script" not in ours and "click to show" not in ours and "form.xlsx" not in ours
    assert pp.checked(core, ours) and packet.digest() == before
    words = " ".join(pp.read_text(ours).words)
    for p in packet.items:
        assert " ".join(p.item.public.question.split()) in words and " ".join(p.item.private.answer_text.split()) in words
    assert (pp.NO_TEXT in ours) == (sid != "chronocti-eval")
    # the check is not a formality: a lost answer, rubric line or link target is caught
    answer = escape(packet.items[0].item.private.answer_text)
    for lost in (f'<p class="reference">{answer}</p>', "Judge each item on its own", f'id="{packet.items[0].item.item_id}"'):
        assert lost in ours and not pp.checked(core, ours.replace(lost, "", 1)), lost
    # a core page of another shape is shown as it is
    monkeypatch.setattr(pp, "render_packet_html", lambda p: core.replace('class="item"', 'class="thing"'))
    assert 'class="work"' not in pp.packet_page(packet)


def test_packet_page_content_cannot_pose_as_markup():
    from tfapp import packet_page as pp

    section = '<section id="a" class="item"><h2>Question 1 of 1</h2><p>&lt;p class=&quot;label&quot;&gt;Where the text tells these facts&lt;/p&gt;</p>'
    assert pp.NO_TEXT not in pp._item(section, True)


def approved(c, sid):
    pid = sample(c, sid)
    _, rep = to_gate2(c, pid, correct=sid.startswith("simphysqa"))
    fams = [{"family": f["family"], "acknowledged_weaknesses": [w["id"] for w in f["weaknesses"]], "acknowledged_caveats": bool(f["caveats"])}
            for f in rep["families"] if f["status"] != "not_supported"]
    assert c.post(f"/api/projects/{pid}/gate2", json={"digest": rep["digest"], "families": fams, **B}).status_code == 200
    return pid


def test_a_build_that_cannot_fit_is_refused_before_anything_is_sent(client, monkeypatch):
    from tfapp import main

    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("OLLAMA_API_KEY", "x")
    monkeypatch.setattr(main, "make_client", lambda o: pytest.fail("a model was called"))
    pid = approved(client, "simglucose-t1d")
    before = client.get("/api/health").json()["providers"]
    w = client.get(f"/api/projects/{pid}/writers").json()
    assert "Too long" in w["openai"]["problem"] and "Too long" in w["ollama"]["problem"]
    for writer in ("openai", "ollama"):
        r = client.post(f"/api/projects/{pid}/build", json={"writer": writer, "consent": True, **B})
        assert r.status_code == 409 and "Too long" in r.text
    assert client.get("/api/health").json()["providers"] == before  # no run was counted
    assert client.get(f"/api/projects/{pid}").json()["state"] == "families_approved"  # nothing was sealed
    ok = approved(client, "simphysqa-spq02-pairs")
    w = client.get(f"/api/projects/{ok}/writers").json()
    assert w["openai"]["problem"] is None and 0 < w["openai"]["usd"] < 1


def test_a_spent_limit_is_said_plainly_and_not_retried(client, monkeypatch):
    """The set's spending carries over, so asking again could never send anything."""
    from traceforge.describe import LLMResponse

    from tfapp import main

    class Dear:
        provider, model, leaves_machine = "openai", "gpt-5.6-sol", True

        def complete(self, request):
            return LLMResponse("{}", "m", "completed", {"input_tokens": 400000, "output_tokens": 1000})

    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setattr(main, "make_client", lambda o: Dear())
    monkeypatch.setattr(config, "DAILY_USD", 1000.0)
    pid = approved(client, "simphysqa-spq02-pairs")
    body = {"writer": "openai", "consent": True, **B}
    assert client.post(f"/api/projects/{pid}/build", json=body).status_code == 200
    j = wait(client, pid, "failed")
    assert "limit on this dataset" in j["error"]
    r = client.post(f"/api/projects/{pid}/build", json=body)
    assert r.status_code == 409 and "already used" in r.text
    assert client.post(f"/api/projects/{pid}/build", json={"writer": "template", **B}).status_code == 200
    wait(client, pid)


def test_review_cards_name_the_episode_like_the_full_packet(client, monkeypatch):
    from traceforge.review.render import render_packet_html

    from tfapp import main
    from tfapp import packet_page as pp

    packets = []
    monkeypatch.setattr(main, "packet_page", lambda p: packets.append(p) or pp.packet_page(p))
    pid = sample(client, "chronocti-eval")
    _, rep = to_gate2(client, pid)
    approve(client, pid, rep)
    client.post(f"/api/projects/{pid}/review", json={"route": "self", "per_family": 2, **B})
    cards = client.get(f"/api/projects/{pid}/review").json()["items"]
    page = client.get(f"/api/projects/{pid}/review/packet.html").text
    core = render_packet_html(packets[0])
    ids = pp.read_text(page).ids
    for card in cards:
        assert card["episode"] and card["records"]
        # the full packet names the question's episode the same way, in that question's own section
        section = core.split(f'id="{card["id"]}"', 1)[1].split("</section>", 1)[0]
        assert f"&middot; {card['episode']} (" in section
        for r in card["records"]:
            assert r["anchor"] in ids  # the link lands on a section that exists


def test_skipped_field_counts(client, tmp_path):
    """Real reasons from a recorded reading, and invented ones the data contradicts."""
    from traceforge.ingest import ReadingPlan, load_bundle

    from tfapp import fieldcheck

    pid = sample(client, "simphysqa-spq02-pairs")
    card = client.get(f"/api/projects/{pid}/card").json()
    data = {n["field"]: n["data"] for n in card["not_read"] if n["data"]}
    shifts = data["/metadata/shifts"]  # reason: "Always an empty list."
    assert shifts["rows"] == 22 and shifts["filled"] == 0 and not shifts["contradicted"]

    folder = tmp_path / "b"
    folder.mkdir()
    rows = [f"c{i % 3},{i},{i},{'ann' if i < 2 else ''},{'true' if i == 5 else 'false'}" for i in range(9)]
    (folder / "log.csv").write_text("\n".join(["case,t,v,assignee,done", *rows]) + "\n")
    (folder / "manifest.json").write_text(json.dumps({"manifest_version": "1", "dataset_id": "x", "domain": "other", "tables": [{"id": "log", "path": "log.csv"}]}))
    plan = ReadingPlan.model_validate({
        "records": {"table": "log", "id": ""}, "episodes": {"key": "case", "time_model": "continuous", "time_unit": "s"},
        "steps": [{"each": "", "id": "t", "t": "t"}],
        "observations": [{"each": "", "entity": {"const": "x"}, "quantity": {"const": "v"}, "value": "v", "step": "t"}],
        "ignored": {"assignee": "Always empty.", "done": "Always false.", "v": "Read elsewhere."},
    })
    got = fieldcheck.check(load_bundle(folder), plan)
    assert got["assignee"] == {"rows": 9, "filled": 2, "values": [["ann", 2]], "distinct": 1, "contradicted": True}
    assert got["done"]["contradicted"] and got["done"]["values"][0] == ["false", 8]
    assert not got["v"]["contradicted"] and got["v"]["filled"] == 9


def test_delete_stops_the_reviewer_link_and_jobs(client):
    pid = sample(client, "simphysqa-spq02-pairs")
    _, rep = to_gate2(client, pid, correct=True)
    approve(client, pid, rep)
    made = client.post(f"/api/projects/{pid}/review", json={"route": "designated", "reviewer": "x@example.org", "per_family": 1, **B}).json()["review_made"]
    rid, token = made["review_id"], made["link"].split("#")[1]
    other = TestClient(app, raise_server_exceptions=False)
    assert other.get(f"/api/reviews/{rid}", headers={"x-review-token": token}).status_code == 200
    assert client.delete(f"/api/projects/{pid}").json() == {"ok": True}
    assert other.get(f"/api/reviews/{rid}", headers={"x-review-token": token}).status_code == 404
    assert client.get(f"/api/projects/{pid}").status_code == 404
    assert client.delete(f"/api/projects/{pid}").status_code == 404  # a second delete fails, and says so


# ---------------------------------------------------------------- the data preview

from tfapp import preview as PV


def _walk(node, depth=0):
    """Every node of a preview tree, with its depth."""
    yield node, depth
    for child in node.get("l", []):
        yield from _walk(child, depth + 1)
    for _, child in node.get("o", []):
        yield from _walk(child, depth + 1)


def _check_caps(p):
    for t in p["tables"]:
        assert t["shown"] == min(PV.RECORDS, t["rows"])  # every table shows its first records, up to the limit
        if t["view"] == "grid":
            assert len(t["columns"]) <= PV.COLUMNS
            assert all(len(c) <= PV.CELL + 1 for row in t["cells"] for c in row)
        for i, r in enumerate(t.get("records", [])):
            assert sum(1 for _ in _walk(r)) <= (PV.FIRST_RECORD if i == 0 else PV.PER_RECORD) + PV.KEYS + 1
            for n, d in _walk(r):
                assert d <= PV.DEPTH
                assert len(n.get("l", [])) <= PV.LIST_ITEMS and len(n.get("o", [])) <= PV.KEYS
                assert len(n.get("s", "")) <= PV.TEXT + 1
    if p["documents"]:
        assert len(p["documents"]["items"]) <= PV.DOC_LIST
        assert len(p["documents"]["first"]["excerpt"]) <= PV.EXCERPT


@pytest.mark.parametrize("sid,views,docs", [
    ("simphysqa-spq02-pairs", {"records": "tree", "pairs": "tree"}, 0),
    ("chronocti-eval", {"relations": "grid"}, 94),
    ("simglucose-t1d", {"runs": "tree", "patients": "tree", "variants": "tree"}, 0),
    ("h2-sim-events", {"runs": "tree", "scenes": "tree", "variants": "tree"}, 0),
])
def test_preview_of_each_prepared_dataset(client, sid, views, docs):
    r = client.get(f"/api/samples/{sid}/preview")
    assert r.status_code == 200, r.text
    p = r.json()
    assert {t["id"]: t["view"] for t in p["tables"]} == views
    shape = client.post("/api/projects/sample", json={"id": sid}).json()["shape"]
    assert [(f["path"], f["rows"]) for f in p["files"] if f["kind"] == "table"] == [(t["file"], t["rows"]) for t in shape["tables"]]
    assert all(f["bytes"] > 0 for f in p["files"])
    assert (p["documents"] or {"count": 0})["count"] == docs == shape["documents"]
    _check_caps(p)
    assert len(r.content) < 400_000
    if docs:
        first = p["documents"]["first"]
        assert first["path"].startswith("reports/") and first["cut"] and first["excerpt"]
    # long nested lists are cut to their first items, and say how many were left out
    if sid != "chronocti-eval":
        assert any(n.get("more", 0) > 0 and "l" in n for t in p["tables"] for rec in t["records"] for n, _ in _walk(rec))


def test_preview_caps_and_cache(tmp_path):
    long_list = list(range(500))
    deep = {"a": {"b": {"c": {"d": {"e": {"f": {"g": {"h": 1}}}}}}}}
    rows = [{"id": i, "series": long_list, "text": "x" * 5000, "deep": deep, **{f"k{j}": j for j in range(60)}} for i in range(50)]
    (tmp_path / "t.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp_path / "s.csv").write_text(",".join(f"c{i}" for i in range(45)) + "\n" + "\n".join(",".join("y" * 300 for _ in range(45)) for _ in range(30)))
    (tmp_path / "docs").mkdir()
    for i in range(130):
        (tmp_path / "docs" / f"d{i:03}.txt").write_text("word " * 1000)
    (tmp_path / "manifest.json").write_text(json.dumps({"manifest_version": "1", "dataset_id": "x", "domain": "x",
        "tables": [{"id": "t", "path": "t.jsonl"}, {"id": "s", "path": "s.csv"}], "documents": [{"path": "docs", "pattern": "*.txt"}]}))
    p = PV.preview(tmp_path)
    _check_caps(p)
    t, s = p["tables"]
    assert t["view"] == "tree" and t["rows"] == 50 and t["shown"] == PV.RECORDS
    rec = dict(t["records"][0]["o"])
    assert rec["series"]["more"] == 495 and len(rec["series"]["l"]) == 5
    assert rec["text"]["cut"] == 5000
    assert t["records"][0]["more"] == 64 - PV.KEYS
    assert any("deep" in n for n, _ in _walk(rec["deep"]))
    assert s["view"] == "grid" and s["shown"] == 20 and s["more_columns"] == 15
    assert p["documents"]["count"] == 130 and len(p["documents"]["items"]) == PV.DOC_LIST and p["documents"]["first"]["cut"]
    assert PV.preview(tmp_path) is p  # computed once
    (tmp_path / "s.csv").write_text("c0\nnew\n")
    assert PV.preview(tmp_path) is not p  # a changed file is not served from the cache


@pytest.mark.parametrize("manifest", [
    {"tables": [{"id": "t", "path": "t.csv"}], "documents": [{"path": "docs", "pattern": "../../secret.txt"}]},
    {"tables": [{"id": "t", "path": "t.csv"}], "documents": [{"path": "docs", "pattern": "../../**/*.txt"}]},
])
def test_preview_reads_only_inside_the_bundle(tmp_path, manifest):
    root = tmp_path / "bundle"
    (root / "docs").mkdir(parents=True)
    (root / "t.csv").write_text("a\n1\n")
    (root / "docs" / "a.txt").write_text("inside")
    (tmp_path / "secret.txt").write_text("SERVER SECRET")
    (root / "manifest.json").write_text(json.dumps({"manifest_version": "1", "dataset_id": "x", "domain": "x", **manifest}))
    with pytest.raises(PV.Unsafe):
        PV.preview(root)


def test_preview_of_an_upload(client):
    rows = [{"case": f"c{i}", "events": [{"t": j, "what": "step"} for j in range(40)]} for i in range(30)]
    r = post(client, [("log.json", json.dumps(rows).encode()), ("sheet.csv", b"a,b\n1,2\n3,4\n"), ("note.md", b"# Notes\nhello")])
    pid = r.json()["id"]
    p = client.get(f"/api/projects/{pid}/preview").json()
    log, sheet = p["tables"]
    assert (log["view"], log["rows"], log["shown"]) == ("tree", 30, 20)
    assert dict(log["records"][0]["o"])["events"]["more"] == 35
    assert (sheet["view"], sheet["columns"], sheet["cells"]) == ("grid", ["a", "b"], [["1", "2"], ["3", "4"]])
    assert p["documents"]["first"]["excerpt"] == "# Notes\nhello"
    other = TestClient(app, raise_server_exceptions=False)
    assert other.get(f"/api/projects/{pid}/preview").status_code == 404  # only its owner sees it
    assert client.get("/api/samples/nope/preview").status_code == 404
    assert client.get("/api/samples/..%2F..%2Fx/preview").status_code == 404


def test_a_large_record_is_shown_less_deep_but_whole(tmp_path):
    """Each record has its own allowance: a large one keeps every field and loses levels, and
    what is left out still says how much it holds."""
    big = {f"f{i}": [{"a": [{"b": list(range(9))} for _ in range(8)]} for _ in range(7)] for i in range(12)}
    rows = [big] * 25 + [{"small": {"x": [1, 2]}}]
    (tmp_path / "t.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (tmp_path / "manifest.json").write_text(json.dumps({"manifest_version": "1", "dataset_id": "x", "domain": "x", "tables": [{"id": "t", "path": "t.jsonl"}]}))
    t = PV.preview(tmp_path)["tables"][0]
    assert t["shown"] == PV.RECORDS and len(t["records"]) == PV.RECORDS
    levels = [max(d for _, d in _walk(rec)) for rec in t["records"]]
    assert levels[0] > levels[1] == levels[-1]  # the first record is shown more fully than the rest
    for i, rec in enumerate(t["records"]):
        assert [k for k, _ in rec["o"]] == [f"f{i}" for i in range(12)] and rec["more"] == 0
        assert sum(1 for _ in _walk(rec)) <= (PV.FIRST_RECORD if i == 0 else PV.PER_RECORD)
        deep = [n for n, _ in _walk(rec) if "deep" in n]
        assert deep and all(n["size"] in (7, 8, 9, 1) for n in deep)  # the real sizes of what was cut
        f0 = dict(rec["o"])["f0"]
        assert f0.get("more", 0) == 2 or f0.get("size") == 7  # 7 items: 5 shown and "2 more", or the whole list counted


# ---------------------------------------------------------------- what the model sees

from tfapp import modelview as MV


def _texts(v):
    yield from v["start"].values()
    for t in v["tables"]:
        yield from t["fields"].values()
        yield from t["sample"].values()
    if v["document"]:
        yield v["document"]["shapes"]
        yield v["document"]["samples"]


def _caps_hold(v):
    from traceforge.ingest.agent_tools import CAPS
    for t in v["tables"]:
        for tier in MV.TIERS:
            assert len(t["fields"][tier]) <= CAPS["fields"] + 40 and len(t["sample"][tier]) <= CAPS["sample"] + 40  # plus the core's "(cut, N more chars)"
    for tier in MV.TIERS:
        assert all(len(part) <= MV.START + 40 for part in v["start"][tier].split("\n\n"))
        if v["document"]:
            assert len(v["document"][tier]) <= 2500 + 40


@pytest.mark.parametrize("sid", ["simphysqa-spq02-pairs", "chronocti-eval", "simglucose-t1d", "h2-sim-events"])
def test_model_view_of_each_prepared_dataset(client, sid):
    before = client.get("/api/health").json()["providers"]
    r = client.get(f"/api/samples/{sid}/model-view")
    assert r.status_code == 200, r.text
    v = r.json()
    _caps_hold(v)
    assert [t["id"] for t in v["tables"]] == [t["id"] for t in client.get(f"/api/samples/{sid}/preview").json()["tables"]]
    for t in v["tables"]:
        assert t["sample"]["shapes"] != t["sample"]["samples"]  # the two levels differ
        assert "<number>" in t["sample"]["shapes"] or "<format" in t["sample"]["shapes"] or t["sample"]["shapes"] == t["sample"]["samples"]
    assert client.get("/api/health").json()["providers"] == before  # nothing counted as sent
    if sid == "chronocti-eval":
        text = config.SAMPLES.joinpath(sid, "bundle", "reports", "r-1011.md").read_text(encoding="utf-8")
        start = [v["start"]["shapes"], *(t[k]["shapes"] for t in v["tables"] for k in ("fields", "sample")), v["document"]["shapes"]]
        for s in start:
            assert "T1566: Phishing" not in s and "Phishing" not in s  # a technique name is masked
            assert text[:60] not in s and "APT29" not in s  # no document text
        assert "T1566: Phishing" in v["tables"][0]["sample"]["samples"] and text.strip()[:40] in v["document"]["samples"]


def test_model_view_masks_an_upload_and_is_private(client):
    rows = "name,score,team\n" + "\n".join(f"Person Number{i},{1000 + i * 7.25},blue" for i in range(30))
    r = post(client, [("people.csv", rows.encode()), ("note.md", b"Secret plan: meet at noon by the old mill.")])
    pid = r.json()["id"]
    v = client.get(f"/api/projects/{pid}/model-view").json()
    _caps_hold(v)
    shapes = [v["start"]["shapes"], v["tables"][0]["fields"]["shapes"], v["tables"][0]["sample"]["shapes"], v["document"]["shapes"]]
    for s in shapes:
        assert "Person Number" not in s and "1000" not in s and "Secret plan" not in s and "old mill" not in s
    assert "blue" in v["tables"][0]["sample"]["shapes"]  # a repeating label is shown by name
    assert "Person Number0" in v["tables"][0]["sample"]["samples"] and "Secret plan" in v["document"]["samples"]
    other = TestClient(app, raise_server_exceptions=False)
    assert other.get(f"/api/projects/{pid}/model-view").status_code == 404
    assert client.get("/api/samples/nope/model-view").status_code == 404


def test_model_view_reads_only_inside_the_bundle(tmp_path):
    root = tmp_path / "bundle"
    (root / "docs").mkdir(parents=True)
    (root / "t.csv").write_text("a\n1\n")
    (tmp_path / "secret.txt").write_text("SERVER SECRET")
    (root / "manifest.json").write_text(json.dumps({"manifest_version": "1", "dataset_id": "x", "domain": "x",
        "tables": [{"id": "t", "path": "t.csv"}], "documents": [{"path": "docs", "pattern": "../../*.txt"}]}))
    with pytest.raises(PV.Unsafe):
        MV.model_view(root)


# ---------------------------------------------------------------- the reading as a map

from tfapp import mapview as MP
from tfapp import projects as P


def _dataset(pid):
    folder = next(config.DATA.glob(f"sessions/*/{pid}"))
    return P.Project(folder).card()[1].dataset


def _nodes(n):
    yield n
    for c in n["children"]:
        yield from _nodes(c)


def _map_holds(client, pid):
    m = client.get(f"/api/projects/{pid}/map").json()
    ds = _dataset(pid)
    kids = {c["id"]: c for c in m["children"]}
    assert m["count"] == len(ds.episodes) == kids["episodes"]["count"]
    for kind, _, _ in MP.KINDS:
        n = sum(len(getattr(e, kind)) for e in ds.episodes)
        assert kids[kind]["count"] == n
        assert kids[kind]["absent"] == (n == 0)
        if n == 0:
            assert kids[kind]["note"] == "none in this dataset"  # absence is shown, not hidden
        elif kids[kind]["children"] and not kids[kind]["more"]:
            assert sum(c["count"] for c in kids[kind]["children"]) == n  # each fact counted once, by its type
    assert kids["variants"]["count"] == sum(1 for e in ds.episodes if e.variant_of)
    for n in _nodes(m):  # the caps
        assert len(n["children"]) <= max(MP.TYPES + 5, MP.EPISODES, MP.NOT_READ)
        assert len(n.get("example") or "") <= MP.EXAMPLE + 3
    listed = next(c for c in kids["episodes"]["children"] if c["id"] == "episodes/list")
    assert len(listed["children"]) == min(MP.EPISODES, len(ds.episodes)) and listed["more"] == max(0, len(ds.episodes) - MP.EPISODES)
    # one episode, on request
    first = listed["children"][0]
    e = client.get(f"/api/projects/{pid}/map/episode", params={"id": first["episode"]}).json()
    real = next(x for x in ds.episodes if x.id == first["episode"])
    facts = next(c for c in e["children"] if c["label"] == "Facts in time order")
    assert facts["count"] == len(real.events) + len(real.observations) + len(real.outcomes)
    assert len(facts["children"]) == min(MP.FACTS, facts["count"]) and facts["more"] == max(0, facts["count"] - MP.FACTS)
    return m


@pytest.mark.parametrize("sid", ["simphysqa-spq02-pairs", "chronocti-eval", "simglucose-t1d", "h2-sim-events"])
def test_reading_map_of_each_prepared_dataset(client, sid):
    pid = sample(client, sid)
    r = client.get(f"/api/projects/{pid}/map")
    assert r.status_code == 200 and len(r.content) < 200_000
    m = _map_holds(client, pid)
    assert client.get(f"/api/projects/{pid}/map").json() == m  # the same answer from the cache
    examples = [n for n in _nodes(m) if n.get("example")]
    assert examples and any(n.get("location") for n in examples)  # real examples, with where they are in the files
    assert client.get(f"/api/projects/{pid}/map/episode", params={"id": "no such episode"}).status_code == 404
    some = m["children"][0]["children"][-1]["children"][0]["episode"]
    found = client.get(f"/api/projects/{pid}/map/episodes", params={"find": some[-4:]}).json()
    assert some in [e["episode"] for e in found["episodes"]] and found["total"] >= 1
    other = TestClient(app, raise_server_exceptions=False)
    assert other.get(f"/api/projects/{pid}/map").status_code == 404  # only its owner sees it
    assert other.get(f"/api/projects/{pid}/map/episode", params={"id": some}).status_code == 404
    if sid == "chronocti-eval":
        kids = {c["id"]: c for c in m["children"]}
        assert kids["events"]["more"] > 0 and len(kids["events"]["children"]) == MP.TYPES  # 100+ techniques, capped
        assert kids["observations"]["absent"] and kids["entities"]["absent"]


def test_reading_map_of_an_upload(client, monkeypatch):
    """An upload read by a scripted model: the map follows its plan, and the skipped field carries its counts."""
    from traceforge.describe import LLMResponse

    from tfapp import main
    plan = {"records": {"table": "log"}, "episodes": {"key": {"path": "/case"}, "time_model": "continuous", "time_unit": "s"},
            "events": [{"id": {"path": "/t"}, "id_prefix": "e", "type": {"path": "/what"}, "t_start": {"path": "/t"}}], "ignored": {"/v": "Always empty."}}

    class Scripted:
        provider, model, leaves_machine = "openai", "gpt-5.6-sol", True
        n = 0

        def complete(self, request):
            Scripted.n += 1
            step = ({"reason": "test", "tool": "try_plan", "argument": None, "final": None, "plan": plan} if Scripted.n == 1 else
                    {"reason": "done", "tool": "finish", "argument": None, "final": {"summary": "One case per episode.", "context_use": None}, "plan": plan})
            return LLMResponse(json.dumps(step), "m", "stop")

    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setattr(main, "make_reading_client", lambda o: Scripted())
    rows = "case,t,what,v\n" + "\n".join(f"c{i % 60},{i},{'start' if i % 3 else 'stop'},{'' if i % 7 else 5}" for i in range(600))
    pid = post(client, [("log.csv", rows.encode())]).json()["id"]
    assert client.get(f"/api/projects/{pid}/map").status_code == 409  # nothing read yet
    r = client.post(f"/api/projects/{pid}/read", json={"mode": "live", "provider": "openai", "consent": True, **B})
    assert r.status_code == 200, r.text
    wait(client, pid)
    m = _map_holds(client, pid)
    kids = {c["id"]: c for c in m["children"]}
    assert m["count"] == 60 and kids["events"]["count"] == 600
    assert {c["label"]: c["count"] for c in kids["events"]["children"]} == {"start": 400, "stop": 200}
    assert kids["outcomes"]["absent"] and kids["relations"]["absent"] and kids["variants"]["absent"]
    skipped = kids["not_read"]["children"][0]
    assert skipped["label"] == "/v" and skipped["reason"] == "Always empty." and skipped["doubtful"]  # the data disagrees
    assert "a value on 86" in skipped["note"]
    listed = next(c for c in kids["episodes"]["children"] if c["id"] == "episodes/list")
    assert len(listed["children"]) == 50 and listed["more"] == 10
    found = client.get(f"/api/projects/{pid}/map/episodes", params={"find": "c5"}).json()
    assert found["total"] == 11 and all("c5" in e["episode"] for e in found["episodes"])


# ---------------------------------------------------------------- editing the plan with forms: Check and the field list

def _history(c, pid):
    return [(e["kind"], e["at"]) for e in c.get(f"/api/projects/{pid}").json()["history"]]


@pytest.mark.parametrize("sid", ["simphysqa-spq02-pairs", "chronocti-eval", "simglucose-t1d", "h2-sim-events"])
def test_check_the_current_plan_changes_nothing(client, sid):
    """The plan the card sends round-trips to the same digest, and Check reads it as the current reading."""
    pid = sample(client, sid)
    card = client.get(f"/api/projects/{pid}/card").json()
    before = _history(client, pid)
    r = client.post(f"/api/projects/{pid}/plan/check", json={"plan": card["plan"]})
    assert r.status_code == 200, r.text
    v = r.json()
    assert v["refused"] is None and v["same"] is True and v["changed"] == 0
    assert {k: v["new"][k] for k in ("episodes", "counts", "errors", "warnings")} == {k: v["current"][k] for k in ("episodes", "counts", "errors", "warnings")}
    assert v["new"]["episodes"] == card["episodes"]
    assert _history(client, pid) == before  # Check records nothing
    f = client.get(f"/api/projects/{pid}/plan/fields").json()
    assert card["plan"]["records"]["table"] in f["tables"] and all(len(t["fields"]) <= 600 for t in f["tables"].values())
    other = TestClient(app, raise_server_exceptions=False)
    assert other.post(f"/api/projects/{pid}/plan/check", json={"plan": card["plan"]}).status_code == 404
    assert other.get(f"/api/projects/{pid}/plan/fields").status_code == 404


def test_check_matches_what_a_save_produces(client):
    pid = sample(client, "simphysqa-spq02-pairs")
    card = client.get(f"/api/projects/{pid}/card").json()
    plan = json.loads(json.dumps(card["plan"]))
    plan["episodes"]["key"] = {"path": "/metadata/split_group_id"}
    before = _history(client, pid)
    checked = client.post(f"/api/projects/{pid}/plan/check", json={"plan": plan}).json()
    assert checked["same"] is False and checked["changed"] == 1 and checked["new"]["episodes"] != checked["current"]["episodes"]
    assert _history(client, pid) == before
    saved = client.post(f"/api/projects/{pid}/plan", json={"kind": "plan", "plan": plan, "by": "Tester", "mapping_digest": card["mapping_digest"]})
    assert saved.status_code == 200, saved.text
    after = client.get(f"/api/projects/{pid}/card").json()
    assert after["episodes"] == checked["new"]["episodes"] and after["errors"] == checked["new"]["errors"]
    again = client.post(f"/api/projects/{pid}/plan/check", json={"plan": after["plan"]}).json()
    assert again["same"] is True and again["current"]["counts"] == checked["new"]["counts"]


@pytest.mark.parametrize("change, words", [
    (lambda p: p["records"].update(table="nope"), "the reading plan cannot be executed: there is no table 'nope'"),
    (lambda p: p["episodes"].update(time_model="weekly"), "episodes.time_model"),
    (lambda p: p.update(events=[{"type": {"path": "x", "const": "y"}}]), "exactly one of path or const"),
])
def test_check_refuses_a_plan_that_cannot_run(client, change, words):
    pid = sample(client, "chronocti-eval")
    plan = client.get(f"/api/projects/{pid}/card").json()["plan"]
    change(plan)
    before = _history(client, pid)
    v = client.post(f"/api/projects/{pid}/plan/check", json={"plan": plan}).json()
    assert v["refused"] and any(words in m for m in v["refused"]), v
    assert _history(client, pid) == before


def test_map_names_the_rule_behind_a_node(client):
    pid = sample(client, "chronocti-eval")
    m = client.get(f"/api/projects/{pid}/map").json()
    events = next(c for c in m["children"] if c["id"] == "events")
    assert events["read_from"][0]["rule"] == {"kind": "events", "number": 1}


# ---------------------------------------------------------------- the reader's notes, in plain words

from tfapp import notes as N


def test_every_counted_note_of_the_reader_has_a_sentence():
    """Scans the core's plan reader for the codes it counts, so a code added there cannot slip through."""
    import re as _re

    import traceforge.ingest.plan_reader as reader
    text = open(reader.__file__, encoding="utf-8").read()
    codes = set(_re.findall(r'counts\[f?"([a-z-]+(?:\{kind\})?)"\]', text))
    assert codes, "no counted codes found"
    for code in codes:
        kinds = [f"merged-repeat-{k}" for k in ("entities", "steps", "observations", "events", "relations", "outcomes")] if "{kind}" in code else [code]
        for c in kinds:
            s = N.sentence(c, "34772 time(s)")
            assert "34,772" in s and not s.startswith(c.replace("-", " ").capitalize() + ":"), (c, s)  # a real sentence, not the fallback


def test_note_sentences_and_counts():
    assert N.sentence("entity-missing-field", "34772 time(s)") == "34,772 items the entities rule looked at had an empty id or kind, so they gave no entity."
    assert N.sentence("merged-repeat-steps", "14545 time(s)") == "14,545 times the same time point appeared again and was combined into one."
    assert N.sentence("merged-repeat-events", "1 time(s)") == "1 time the same event appeared again and was combined into one."
    assert N.sentence("some-new-code", "12 time(s)") == "Some new code: 12 times."  # the fallback names the code
    assert N.sentence("unused-document", "document 'r-1' belongs to no episode") == "document 'r-1' belongs to no episode"
    v = N.view("info", "event-missing-type", 1, "34154 time(s)")
    assert v["count"] == 34154 and v["counted"] and v["text"].startswith("34,154 items had no event type")  # the real count, not the group's 1
    assert N.view("warning", "unlabeled-pair", 2, "a record: the pair has no label")["count"] == 2


def test_card_and_check_show_the_notes_in_words(client):
    pid = sample(client, "h2-sim-events")
    card = client.get(f"/api/projects/{pid}/card").json()
    info = [f for f in card["findings"] if f["severity"] == "info"]
    assert info and all(f["counted"] and "time(s)" not in f["text"] and f["count"] > 1 for f in info)
    assert any(f["code"] == "entity-missing-field" and f["text"].startswith(f"{f['count']:,} items") for f in info)
    v = client.post(f"/api/projects/{pid}/plan/check", json={"plan": card["plan"]}).json()
    assert [(f["code"], f["count"], f["text"]) for f in v["new"]["findings"]] == [(f["code"], f["count"], f["text"]) for f in info][: len(v["new"]["findings"])]


def test_save_answers_the_editor_relies_on(client):
    """The editor closes with a notice when the core says the plan is already in effect, and keeps
    other refusals inside its window: both come back as plain problems."""
    pid = sample(client, "chronocti-eval")
    card = client.get(f"/api/projects/{pid}/card").json()
    body = {"kind": "plan", "by": "Tester", "mapping_digest": card["mapping_digest"]}
    same = client.post(f"/api/projects/{pid}/plan", json={**body, "plan": card["plan"]})
    assert same.status_code == 409 and any("already in effect" in p for p in same.json()["problems"])
    bad = json.loads(json.dumps(card["plan"]))
    bad["records"]["table"] = "nope"
    r = client.post(f"/api/projects/{pid}/plan", json={**body, "plan": bad})
    assert r.status_code == 409 and any("cannot be executed" in p for p in r.json()["problems"])
    stale = client.post(f"/api/projects/{pid}/plan", json={**body, "plan": {**card["plan"], "episodes": {**card["plan"]["episodes"], "time_unit": "s"}}, "mapping_digest": "old"})
    assert stale.status_code == 409 and any("edited since you loaded it" in p for p in stale.json()["problems"])
    assert [e["kind"] for e in client.get(f"/api/projects/{pid}").json()["history"]] == ["ingested"]


# ---------------------------------------------------------------- the evidence behind each family, at Gate 2

from tfapp import evidence as EV


def _run_files(pid):
    folder = next(config.DATA.glob(f"sessions/*/{pid}"))
    return sorted((str(p.relative_to(folder)), p.stat().st_size, p.stat().st_mtime_ns) for p in folder.rglob("*") if p.is_file())


@pytest.mark.parametrize("sid,correct,link", [
    ("simphysqa-spq02-pairs", True, False),
    ("chronocti-eval", False, True),
    ("simglucose-t1d", False, False),
    ("h2-sim-events", False, False),
])
def test_family_evidence_adds_up_to_the_report(client, sid, correct, link):
    pid = sample(client, sid)
    _, rep = to_gate2(client, pid, correct=correct, link=link)
    before = (_run_files(pid), client.get(f"/api/projects/{pid}").json()["history"])
    project = P.Project(next(config.DATA.glob(f"sessions/*/{pid}")))
    state = EV._state(project)
    run = project.run
    report, _ = project.pipeline.report(run.id)
    for v in report.families:
        rows = state["families"][v.family.value]["rows"]
        # the per-episode results add up exactly to the report's counts, requirement by requirement
        for r in v.requirements:
            got = [c for row in rows.values() for c in row["checks"] if c["id"] == r.id]
            assert sum(c["status"] in ("passed", "failed") for c in got) == r.evaluated, (v.family, r.id)
            assert sum(c["status"] == "passed" for c in got) == r.passed, (v.family, r.id)
        assert [e for e, row in rows.items() if row["eligible"]] == v.eligible_episode_ids
        o = client.get(f"/api/projects/{pid}/evidence/{v.family.value}").json()
        assert o["supporting"]["total"] == v.eligible_episodes and o["others"]["total"] == v.total_episodes - v.eligible_episodes
        assert len(o["supporting"]["episodes"]) <= EV.EPISODES and len(o["others"]["episodes"]) <= EV.EPISODES
        assert len(o["files"]) <= EV.FILES + 1 and (o["facts"] > 0) == (v.eligible_episodes > 0)
        assert all(e["reason"] for e in o["others"]["episodes"])  # every other episode says why, in the core's words
        if o["supporting"]["episodes"]:
            first = o["supporting"]["episodes"][0]["id"]
            e = client.get(f"/api/projects/{pid}/evidence/{v.family.value}/episode", params={"id": first}).json()
            assert e["eligible"] and e["facts"] > 0 and all(f["facts"] for f in e["files"])
            assert all(len(f["facts"]) <= max(5, EV.FACTS // len(e["files"])) for f in e["files"])
            assert any(x["where"] for f in e["files"] for x in f["facts"])  # file locations, from the core
    assert (_run_files(pid), client.get(f"/api/projects/{pid}").json()["history"]) == before  # nothing written
    other = TestClient(app, raise_server_exceptions=False)
    assert other.get(f"/api/projects/{pid}/evidence/direct").status_code == 404
    assert client.get(f"/api/projects/{pid}/evidence/nonsense").status_code == 404
    assert client.get(f"/api/projects/{pid}/evidence/direct/episode", params={"id": "nope"}).status_code == 404
    hit = client.get(f"/api/projects/{pid}/evidence/direct/episodes", params={"find": rep["families"][0] and state["hosts"][0].id}).json()
    assert state["hosts"][0].id in [e["id"] for e in hit["supporting"]["episodes"] + hit["others"]["episodes"]]


def test_family_evidence_needs_a_report(client):
    pid = sample(client, "chronocti-eval")
    assert client.get(f"/api/projects/{pid}/evidence/direct").status_code == 409


def test_one_label_per_file_row():
    from collections import Counter as C
    both = C({"readings after the left-out action, in the re-run": 5, "readings after the left-out action, in this run": 4})
    assert EV.what_it_holds(both) == "readings after the left-out action, in both runs"
    assert EV.what_it_holds(C({"readings that change over time": 3, "readings that differ between entities at one time": 2})) == \
        "readings that change over time and readings that differ between entities at one time"
    assert EV.what_it_holds(C({"the left-out intervention": 1})) == "the left-out intervention"
    assert EV.what_it_holds(C({"readings after the left-out action, in this run": 2})) == "readings after the left-out action, in this run"
    mixed = C({"the left-out intervention": 3, "readings after the left-out action, in this run": 2, "readings after the left-out action, in the re-run": 1})
    assert EV.what_it_holds(mixed) == "the left-out intervention and readings after the left-out action, in both runs"


# ---------------------------------------------------------------- admin: the host's own recording

from tfapp import admin as AD
from tfapp import budget as BU

PW = "test-admin-password"


@pytest.fixture
def adminable(monkeypatch):
    monkeypatch.setattr(config, "HOST_CODE", PW)
    AD._wrong.clear()
    yield
    AD._wrong.clear()


def test_admin_password_is_checked_throttled_and_kept_on_the_server(client, adminable, monkeypatch):
    assert client.get("/api/health").json()["admin"]["until"] is None
    r = client.post("/api/admin", json={"password": "nope"})
    assert r.status_code == 409 and "not right" in r.text
    for _ in range(AD.WRONG_TRIES - 1):
        client.post("/api/admin", json={"password": "nope"})
    r = client.post("/api/admin", json={"password": PW})  # even the right one, after five wrong tries
    assert r.status_code == 409 and "Too many wrong tries" in r.text
    AD._wrong.clear()
    r = client.post("/api/admin", json={"password": PW})
    assert r.status_code == 200 and abs(r.json()["until"] - (time.time() + config.ADMIN_HOURS * 3600)) < 60
    h = client.get("/api/health").json()
    assert h["admin"]["until"] and h["limits"]["run_cap_usd"] == config.ADMIN_RUN_CAP_USD
    assert all(p["left"] is None for p in h["providers"])  # no per-visitor run counts
    other = TestClient(app, raise_server_exceptions=False)  # another visitor is not admin
    assert other.get("/api/health").json()["admin"]["until"] is None
    # the browser cannot make itself admin: nothing in a request is read for it
    sneaky = TestClient(app, raise_server_exceptions=False, headers={"x-admin": "1", "admin": "true"})
    sneaky.cookies.set("admin", "1")
    assert sneaky.get("/api/health?admin=1").json()["admin"]["until"] is None
    # it expires
    visitor, until = next(iter(AD._load().items()))
    AD._save({visitor: time.time() - 1})
    assert client.get("/api/health").json()["admin"]["until"] is None
    AD._save({visitor: until})
    assert client.get("/api/health").json()["admin"]["until"]
    # and it can be turned off
    assert client.delete("/api/admin").json() == {"until": None}
    assert client.get("/api/health").json()["admin"]["until"] is None


def test_no_admin_without_a_password_on_the_server(client, monkeypatch):
    monkeypatch.setattr(config, "HOST_CODE", "")
    r = client.post("/api/admin", json={"password": ""})
    assert r.status_code == 409 and "no admin password" in r.text


def test_admin_lifts_the_episode_limit_but_not_the_too_long_refusal(client, adminable, monkeypatch):
    from tfapp import main

    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("OLLAMA_API_KEY", "x")
    monkeypatch.setattr(main, "make_client", lambda o: pytest.fail("a model was called"))
    pid = approved(client, "chronocti-eval")
    w = client.get(f"/api/projects/{pid}/writers").json()
    assert "94 episodes" in w["openai"]["problem"] and "94 episodes" in w["ollama"]["problem"]  # without admin: unchanged
    assert client.post("/api/admin", json={"password": PW}).status_code == 200
    w = client.get(f"/api/projects/{pid}/writers").json()
    assert w["openai"]["problem"] is None and w["ollama"]["problem"] is None
    assert w["openai"]["cap"] == config.ADMIN_RUN_CAP_USD and 0 < w["openai"]["usd"] * 2 <= config.ADMIN_RUN_CAP_USD
    r = client.post(f"/api/projects/{pid}/build", json={"writer": "openai", "consent": True, **B})
    assert r.status_code == 409 and "Confirm the estimated cost" in r.text  # an admin paid build needs the estimate confirmed
    glucose = approved(client, "simglucose-t1d")
    w = client.get(f"/api/projects/{glucose}/writers").json()
    assert "Too long" in w["openai"]["problem"] and "Too long" in w["ollama"]["problem"]  # replies that cannot fit stay refused
    r = client.post(f"/api/projects/{glucose}/build", json={"writer": "openai", "consent": True, "confirmed": True, **B})
    assert r.status_code == 409 and "Too long" in r.text


def test_admin_spends_from_its_own_ceilings(client, adminable, monkeypatch):
    """An admin build is capped at the admin run cap and counted apart from the public's daily spend."""
    from traceforge.describe import LLMResponse

    from tfapp import main

    class Dear:
        provider, model, leaves_machine = "openai", "gpt-5.6-sol", True

        def complete(self, request):
            return LLMResponse("{}", "m", "completed", {"input_tokens": 1500000, "output_tokens": 1000})

    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setattr(main, "make_client", lambda o: Dear())
    pid = approved(client, "simphysqa-spq02-pairs")
    assert client.post("/api/admin", json={"password": PW}).status_code == 200
    public_before = BU._load()["usd"]
    r = client.post(f"/api/projects/{pid}/build", json={"writer": "openai", "consent": True, "confirmed": True, **B})
    assert r.status_code == 200, r.text
    j = wait(client, pid, "failed")
    assert f"${config.ADMIN_RUN_CAP_USD:.0f} limit on this dataset" in j["error"]  # the run's own cap, said plainly
    d = BU._load()
    assert d["usd"] == public_before and d["admin_usd"] > 0  # the public's daily budget is untouched
    assert not BU._reserved and not BU._admin
    # the admin daily ceiling holds, apart from the public's
    monkeypatch.setattr(config, "ADMIN_DAILY_USD", d["admin_usd"] + 1)
    with pytest.raises(jobs.UserFacing, match="admin budget"):
        BU.begin("openai", "v", "a", "k-admin", config.ADMIN_RUN_CAP_USD, admin=True)
    BU.begin("openai", "v", "a", "k-public", 1.0)  # the public's budget still works
    BU.end("k-public")
    monkeypatch.setattr(config, "ADMIN_DAILY_GEMMA", d.get("admin_ollama", 0))
    with pytest.raises(jobs.UserFacing, match="admin Gemma"):
        BU.begin("ollama", "v", "a", "k-g", 0.0, admin=True)


def test_admin_has_no_per_visitor_run_count(monkeypatch):
    monkeypatch.setattr(config, "RUNS_PER_DAY", {"openai": 0, "ollama": 0})
    with pytest.raises(jobs.UserFacing, match="used today's live runs"):
        BU.begin("ollama", "visitor-x", "addr-x", "k1", 0.0)
    BU.begin("ollama", "visitor-x", "addr-x", "k1", 0.0, admin=True)
    BU.end("k1")


def test_admin_email_does_not_ask_for_the_password_again(client, adminable, monkeypatch):
    from tfapp import main

    sent = []
    monkeypatch.setattr(config, "email_ready", lambda: True)
    monkeypatch.setattr(main.mail, "send_review", lambda *a: sent.append(a))
    pid = sample(client, "simphysqa-spq02-pairs")
    _, rep = to_gate2(client, pid, correct=True)
    approve(client, pid, rep)
    body = {"route": "designated", "reviewer": "x@example.org", "per_family": 1, "send_email": True, **B}
    r = client.post(f"/api/projects/{pid}/review", json={**body, "host_code": "wrong"})
    assert r.status_code == 409 and "admin password is not right" in r.text
    assert client.post("/api/admin", json={"password": PW}).status_code == 200
    r = client.post(f"/api/projects/{pid}/review", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["review_made"]["emailed"] and len(sent) == 1


def test_no_host_code_left_in_the_page():
    src = config.WEBAPP / "frontend" / "src"
    for f in [*src.rglob("*.tsx"), *src.rglob("*.ts")]:
        assert "host code" not in f.read_text(encoding="utf-8").lower(), f.name


# ---------------------------------------------------------------- Gate 3: examples with answers, and the two sides of the seal

from tfapp import sealview as SV


@pytest.mark.parametrize("sid", ["simphysqa-spq02-pairs", "chronocti-eval", "simglucose-t1d", "h2-sim-events"])
def test_built_examples_carry_answers_and_real_facts_on_each_side(client, sid):
    from traceforge.freeze import PrivateSeal

    pid = sample(client, sid)
    _, rep = to_gate2(client, pid, correct=sid.startswith("simphysqa"))
    approve(client, pid, rep)
    v = client.get(f"/api/projects/{pid}/items").json()
    project = P.Project(next(config.DATA.glob(f"sessions/*/{pid}")))
    run = project.run
    its = project.pipeline.item_set(run.id, next(reversed(run.item_sets)))
    assert set(v["examples"]) == {f for f, c in v["counts"].items() if c["items"]}  # an example for every type that got questions
    for fam, ex in v["examples"].items():
        first = next(i for i in its.items if i.family.value == fam)
        assert ex["answer"] == first.private.answer_text[:SV.ANSWER] and ex["answer"]
        assert ex["answer_cut"] == (len(first.private.answer_text) > SV.ANSWER)
        assert ex["episode"] and ("episode " in ex["episode"] or ex["episode"] == first.episode_id)
    # one public and one sealed fact, each really on its side of the seal
    seal = project.pipeline.store.read_artifact(run, "sealed", PrivateSeal)
    sealed = {s.episode_id: set(s.private_keys) for s in seal.episodes}
    _, plan, views = project.pipeline._frozen(run)
    f = v["facts"]
    assert f and f["family"] in ("predictive", "counterfactual") and f["public"]["label"] and f["sealed"]["label"]
    pub, sec = f["public"], f["sealed"]
    assert pub["key"] not in sealed[pub["episode_id"]]
    from traceforge.freeze.boundary import fact_index
    assert pub["key"] in fact_index(views[pub["episode_id"]].episode)  # in the public view
    assert sec["key"] in sealed[sec["episode_id"]]  # held back
    assert v["private_facts"] == sum(e.private_facts for e in plan.episodes) and v["reruns"] == len(plan.reserved)
    other = TestClient(app, raise_server_exceptions=False)
    assert other.get(f"/api/projects/{pid}/items").status_code == 404
