"""The packet as a reviewer reads it (one self-contained HTML page), the blank judgment
form that goes with it, and reading a filled form back.

The page is for people who do not know TraceForge's insides, so it shows no internal
identifiers or digests: questions are numbered, facts are named, and an episode whose id is
an internal hash is called "episode 1", "episode 2". Ids appear only inside link targets,
which a reader never sees. Nothing reads the page back; packet.json and the form carry the ids.
"""

from __future__ import annotations

import json
import re
from html import escape
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from traceforge.freeze.models import CutoffRule
from traceforge.items.render import answer_format, completion_line, supplied_line
from traceforge.review.models import Judgment, PacketItem, ReviewPacket
from traceforge.review.rubric import CATEGORIES, CRITERIA, FAMILY_NOTES, FORM_INSTRUCTIONS, INSTRUCTIONS

FORM_VERSION = "traceforge-review-form/0.1.0"
EXAMPLE_DISCLAIMER = (
    "This example was written by an AI assistant to show one way to apply the rubric. It is not a reviewer's "
    "judgment, it is not counted, and it may be wrong. It is in no way a replacement for your review."
)
EXAMPLE_YOURS = "Please judge this question yourself in your form."
PRIVATE_WARNING = (
    "This packet contains private reference answers. It is for the reviewer only: do not forward it, "
    "and do not paste it into an AI model."
)
_STYLE = (
    "body{max-width:1100px;margin:32px auto;padding:0 16px;font:16px/1.5 system-ui,sans-serif;color:#1d1d1f;background:#fff}"
    "pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f5f7;padding:12px;border-radius:6px}"
    "table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #d2d2d7;padding:6px;vertical-align:top;text-align:left}"
    ".warn{background:#fff4e5;border:1px solid #f5a623;padding:12px;border-radius:6px}"
    "section{border-top:2px solid #d2d2d7;margin-top:32px;padding-top:8px}summary{cursor:pointer}"
    "summary h3{display:inline;margin:0}details.more{margin:16px 0}details.more summary span{color:#6e6e73}"
    ".cut td{background:#fff4e5;font-weight:600;text-align:center}.leak td{background:#ffe5e5}.hidden td{color:#6e6e73}"
    ".filter{position:sticky;top:0;background:inherit;padding:8px 0;display:flex;flex-wrap:wrap;gap:8px 16px;align-items:center;"
    "border-bottom:1px solid #d2d2d7;z-index:1}.filter label{margin-left:8px}.remind{color:#6e6e73;font-size:14px}"
    ".card{border:1px solid #d2d2d7;border-radius:8px;padding:4px 16px 8px;background:#fafafa}"
    ".label{font-size:13px;text-transform:uppercase;letter-spacing:.04em;color:#6e6e73;margin:14px 0 2px}"
    ".question{font-size:18px;font-weight:600;margin:0}.reference{font-weight:600;margin:0}"
    ".note{border-left:3px solid #f5a623;padding-left:8px;font-size:14px}"
    ".meta{color:#6e6e73;font-size:14px}h2 .id{font:600 15px ui-monospace,Menlo,Consolas,monospace;background:#f5f5f7;"
    "padding:2px 6px;border-radius:4px;margin-left:6px}code.key{color:#6e6e73;font-size:12px}mark{background:#fff3a3}"
    "@media (prefers-color-scheme:dark){body{color:#f5f5f7;background:#1d1d1f}pre,h2 .id{background:#2c2c2e}"
    ".warn,.cut td{background:#3a2a10}.leak td{background:#4a1c1c}.hidden td,.remind,.meta,.label,code.key{color:#98989d}"
    "td,th,.card{border-color:#48484a}.card{background:#2c2c2e}mark{background:#5c4b00;color:inherit}}"
)


_SEEN = {"public": "yes", "disclosed": "yes, given by the question on purpose", "private": "no (private)"}
_HASH = re.compile(r"[0-9a-f]{16,}")  # an internal id; the datasets' own names (r-1074, T1105) are kept
# What reviewers call a criterion; the rubric, the decision and every record keep the internal name.
CRITERION_LABELS = {"reference": "reference_answer"}
_TOOL_WORDS = {
    "read_question": "the question and its reference answer",
    "read_rubric": "the rubric and the form's instructions",
    "read_fact": "the fact",
    "read_evidence": "the source evidence for",
    "read_annotation": "the annotation shown with the question",
    "read_cut": "what the model sees, and what is held back",
}


def criterion_label(name: str) -> str:
    return CRITERION_LABELS.get(name, name)


class _Names:
    """Plain names for what the page would otherwise show as ids: facts by name, episodes by
    their own name or, when that is an internal hash, by number."""

    def __init__(self, packet: ReviewPacket):
        self.facts = {f.ref: f.name or "a fact" for p in packet.items for f in p.facts}
        self.episodes: dict[str, str] = {}
        for p in packet.items:
            for c in p.context:
                if c.episode_id not in self.episodes:
                    hashed = _HASH.search(c.episode_id)
                    self.episodes[c.episode_id] = f"episode {len(self.episodes) + 1}" if hashed else c.episode_id

    def episode(self, episode_id: str) -> str:
        return self.episodes.get(episode_id, "an episode" if _HASH.search(episode_id) else episode_id)

    def text(self, text: str) -> str:
        """Free text (tool results, reasons, quotes) with fact refs and episode ids replaced."""
        for ref in sorted(self.facts, key=len, reverse=True):
            text = text.replace(ref, self.facts[ref])
        for eid, label in self.episodes.items():
            if eid != label:
                text = text.replace(eid, label)
        return _HASH.sub("(internal id)", text)


def _cut(cutoff) -> str:
    """Where an episode's public part ends, in words."""
    if cutoff.rule is CutoffRule.NONE:
        return "nothing is held back; the whole episode is public"
    if cutoff.rule is CutoffRule.ORDER:
        where = f"the model sees the first {cutoff.position:g} groups of events in time order" if cutoff.position is not None else "the model sees the earlier events"
    else:
        source = "the source's own cutoff" if cutoff.rule is CutoffRule.DECLARED else "the middle of the record"
        where = f"the model sees the record up to time {cutoff.position:g} ({source})" if cutoff.position is not None else f"the model sees the record up to {source}"
    return where + "; everything later is held back"


def _json(value: Any) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, default=str)


QUOTES_SHOWN = 3  # text sentences quoted on an item's card; the rest are in its facts table


def _item_html(p: PacketItem, total: int, names: _Names, example_item: bool = False) -> str:
    """One question: a card with what to judge (question, answer format, reference, the sentences
    it rests on), then the quality notes and the facts table, both collapsed."""
    item, pub, pr = p.item, p.item.public, p.item.private
    out = [
        f'<section id="{escape(item.item_id)}" class="item" data-family="{escape(item.family.value)}">',
        f"<h2>Question {p.position} of {total}</h2>",
        f'<p class="meta">{escape(item.family.value)} / {escape(item.kind)} &middot; {escape(names.episode(item.episode_id))} '
        f"({escape(item.split)}) &middot; question {p.position} in the form</p>",
        '<div class="card">',
        '<p class="label">Question (what the model is asked)</p>',
        f'<p class="question">{escape(pub.question)}</p>',
        f"<p><b>Answer format:</b> {escape(answer_format(item))}</p>",
    ]
    given = [supplied_line(s) for s in pub.supplied] + [f"shows {names.facts.get(str(d.fact), 'a fact')}: {d.reason}" for d in pub.disclosed]
    if pub.clarification:
        given.append(f"instruction: {pub.clarification.instruction}")
    if given:
        out.append("<p><b>Also given to the model:</b></p><ul>" + "".join(f"<li>{escape(names.text(g))}</li>" for g in given) + "</ul>")
    out += ['<p class="label">Reference answer (private: the model never sees it)</p>', f'<p class="reference">{escape(pr.answer_text)}</p>']
    extra = [f"withheld: {pr.withheld.selector}" + (f" (one of {', '.join(pr.withheld.options)})" if pr.withheld.options else "")] if pr.withheld else []
    extra += [f"{c.kind}: {c.text}" for c in pr.claims]
    extra += [("the recorded reply picks " if i == pr.resolved else "") + completion_line(c) for i, c in enumerate(pr.completions)]
    if pr.certificate:
        extra.append(f"certificate: {pr.certificate.statement}")
    if extra:
        out.append("<ul>" + "".join(f"<li>{escape(e)}</li>" for e in extra) + "</ul>")
    if pr.withheld:
        out.append(f"<p><b>Counts as an equivalent clarifying question:</b> {escape(pr.withheld.acceptable)}</p>")
    out += [*_rests_on(p), "</div>"]
    if example_item:
        out.append(f'<p class="note"><a href="#worked-example">The worked example</a> covers this question. {escape(EXAMPLE_YOURS)}</p>')

    q = item.quality
    weaker = f", weaker on {len(q.weaknesses)} check{'s' * (len(q.weaknesses) != 1)}" if q.weaknesses else ""
    out.append(f'<details class="more"><summary><h3>Quality and caveats</h3> <span>{escape(q.family_status.value)}{weaker} (click to show)</span></summary><ul>')
    out.append(
        f"<li>Evidence check: {escape(q.family_status.value)}"
        + (f"; weaker on {escape(', '.join(q.weaknesses))}" if q.weaknesses else "")
        + f"; answer evidence: {escape(q.answer_evidence)}"
        + (f"; {q.derived_facts} derived facts" if q.derived_facts else "")
        + "</li>"
    )
    out += [f"<li>{escape(note)}</li>" for note in [*q.caveats, *q.notes]]
    out.append("</ul></details>")

    out.append(f'<details class="more"><summary><h3>Facts the item rests on</h3> <span>{escape(_facts_summary(p))}</span></summary>')
    out.append("<table><tr><th>fact</th><th>role</th><th>seen by the model</th><th>provenance</th><th>content</th><th>source evidence</th></tr>")
    for f in p.facts:
        none = "(a time step; steps carry no source pointer)" if f.ref.split("#", 1)[1].startswith("step:") else "(none)"
        evidence = "<br>".join(f"<i>{escape(e.pointer)}</i>: {_marked(e.text)}" for e in f.evidence) or none
        out.append(
            f'<tr><td><b>{escape(f.name or "a fact")}</b></td><td>{escape(", ".join(f.roles))}</td>'
            f"<td>{_SEEN[f.visibility]}</td><td>{escape(f.provenance or '-')}</td>"
            f"<td>{_content(f.content)}</td><td>{evidence}</td></tr>"
        )
    out.append("</table></details>")
    for c in p.context:
        links = [f'<a href="#{_anchor(c.episode_id, "report")}">annotation shown with this question</a>']
        if c.text_audit:
            links.append(f'<a href="#{_anchor(c.episode_id, "cut")}">where its text is cut</a>')
        out.append(f'<p class="meta">{escape(names.episode(c.episode_id).capitalize())}: {" &middot; ".join(links)}</p>')
    out.append("</section>")
    return "\n".join(out)


def _worked_example(packet: ReviewPacket, names: _Names) -> list[str]:
    """The worked example, collapsed under "How to judge", with the disclaimer in plain sight.
    Its record keeps the agent's tool calls and results as they were; the page words them plainly."""
    if packet.no_example:
        return [f"<p>{escape(packet.no_example)}</p>"]
    x = packet.worked_example
    if x is None:
        return []
    position = next((p.position for p in packet.items if p.item.item_id == x.item_id), None)
    where = f'<a href="#{escape(x.item_id)}">question {position}</a>' if position else "a question that is not in your form"
    yours = EXAMPLE_YOURS if position else "This question is not in your form."
    out = [
        '<details class="more" id="worked-example"><summary><h3>Worked example</h3> <span>one question, written by an AI '
        "assistant to show one way to apply the rubric. It is not counted and does not replace your judgment (click to show)</span></summary>",
        f'<p class="warn">{escape(EXAMPLE_DISCLAIMER)} {escape(yours)}</p>',
        f"<p>This example covers {where}.</p><p><b>Approach:</b> {escape(names.text(x.approach))}</p>",
        "<h4>Steps</h4><ol>",
    ]
    for s in x.steps:
        opened = _TOOL_WORDS.get(s.tool, "a record") + (f" {names.facts.get(s.argument, 'a fact')}" if s.argument else "")
        out.append(f"<li>{escape(names.text(s.reason))}<details><summary>What it opened: {escape(opened)}</summary><pre>{escape(names.text(s.saw))}</pre></details></li>")
    out.append("</ol><h4>Findings, criterion by criterion</h4><table><tr><th>criterion</th><th>finding</th><th>why</th><th>quoted from what it opened</th></tr>")
    for c in x.criteria:
        quotes = "<br>".join(f"&ldquo;{escape(names.text(q.strip(chr(34))))}&rdquo;" for q in c.quotes) or "-"
        out.append(f"<tr><td>{escape(criterion_label(c.criterion))}</td><td>{escape(c.finding)}</td><td>{escape(names.text(c.why))}</td><td>{quotes}</td></tr>")
    out.append("</table>")
    verdict = f"<p><b>Its judgment:</b> {escape(x.judgment)}"
    verdict += f"; categories: {escape(', '.join(x.categories))}" if x.categories else ""
    verdict += f"; note: {escape(names.text(x.note))}" if x.note else ""
    out += [verdict + "</p>", "<h4>How it would fill in the form</h4><ul>"]
    for f in x.filling_the_form:
        out.append(f"<li><b>{escape(f.field)}:</b> {escape(names.text(f.value)) or '(left empty)'}. {escape(names.text(f.why))}</li>")
    out.append("</ul></details>")
    return out


def _marked(excerpt_text: str) -> str:
    """An excerpt with its pointed-at span highlighted (``excerpt`` wraps the span in [[ ]])."""
    return escape(excerpt_text).replace("[[", "<mark>").replace("]]", "</mark>")


def _content(content: dict[str, Any]) -> str:
    """A fact's content as short ``name: value`` lines; empty fields are left out."""
    lines = []
    for key, value in content.items():
        if value in (None, "", [], {}):
            continue
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
        if _HASH.search(text):  # an internal id says nothing to a reviewer
            continue
        lines.append(f"{escape(key)}: {escape(text)}")
    return "<br>".join(lines) or "-"


def _rests_on(p: PacketItem) -> list[str]:
    """The text sentences the item's facts point to, answer facts first; or that there are none."""
    quotes = [(f, e) for f in sorted(p.facts, key=lambda f: "answer" not in f.roles) for e in f.evidence if e.kind == "text_span"]
    answers = [f for f in p.facts if "answer" in f.roles]
    out = ['<p class="label">Where the text tells these facts</p>']
    if answers and not any(e.kind == "text_span" for f in answers for e in f.evidence):
        out.append("<p>No sentence of the text states the answer: it rests on the dataset's labels only.</p>")
    if not quotes:
        out.append("<p>No fact of this item points to a sentence of the text.</p>")
        return out
    out.append("<ul>")
    for f, e in quotes[:QUOTES_SHOWN]:
        linked = " <i>(linked by TraceForge)</i>" if e.derived else ""
        out.append(f"<li><b>{escape(f.name or 'a fact')}</b>{linked}, {escape(e.pointer.split(' (linked')[0])}: {_marked(e.text)}</li>")
    out.append("</ul>")
    if len(quotes) > QUOTES_SHOWN:
        out.append(f"<p>{len(quotes) - QUOTES_SHOWN} more in the facts table below.</p>")
    return out


def _facts_summary(p: PacketItem) -> str:
    """The collapsed facts table in one line: how many facts, who sees them, how many a text shows."""
    seen = sum(f.visibility != "private" for f in p.facts)
    told = sum(any(e.kind == "text_span" for e in f.evidence) for f in p.facts)  # text spans, not label rows
    n = len(p.facts)
    return (
        f"{n} fact{'s' * (n != 1)}: {seen} seen by the model, {n - seen} private; "
        f"{told} with a sentence from the text (click to show)"
    )


def _anchor(episode_id: str, kind: str = "public") -> str:
    return escape(f"{kind}-{episode_id}")


def _tied(f) -> str:
    tags = [t for t, on in (("HELD BACK", f.held_back), ("linked", f.linked)) if on]
    return escape(f.name) + (f" <i>({', '.join(tags)})</i>" if tags else "")


def _cut_checks(packet: ReviewPacket, names: _Names) -> list[str]:
    """Each context episode's texts in full, once: where the public part ends, and what each
    sentence is tied to, for checking the cut and TraceForge's evidence links."""
    seen: dict[str, Any] = {}
    for p in packet.items:
        for c in p.context:
            if c.text_audit:
                seen.setdefault(c.episode_id, c)
    if not seen:
        return []
    out = [
        "<section><h2>Where each text is cut</h2>",
        "<p>Each text in full, sentence by sentence. Sentences above the marked line are public. <b>None of them may show "
        "a fact the cutoff holds back</b>, by name or in other words; if one does, judge that episode's items "
        "<code>future_leakage</code>. A public sentence tied to a held-back fact is shaded. Ties marked <i>linked</i> were "
        "placed by TraceForge, not the source: check that the sentence really shows that fact, and look for sentences that "
        "show a held-back fact without being tied to it.</p>",
    ]
    for eid, c in seen.items():
        texts = ", ".join(f"{escape(a.file or a.source_id)}: {escape(a.shown)}" for a in c.text_audit)
        out.append(f'<details id="{_anchor(eid, "cut")}"><summary>{escape(names.episode(eid))} ({texts})</summary>')
        held = "; ".join(_tied(f) for f in c.held_back) or "nothing (the whole episode is public)"
        out.append(f"<p><b>Held back by the cutoff:</b> {held}</p>")
        for a in c.text_audit:
            out.append(f"<p>Text <code>{escape(a.file or a.source_id)}</code> ({escape(a.shown)})</p>")
            out.append("<table><tr><th>#</th><th>sentence</th><th>facts tied to it</th></tr>")
            marked = False
            for s in a.sentences:
                if s.shown != "yes" and not marked:
                    line = (
                        "the cut falls inside the next sentence: its first part is public"
                        if s.shown == "partly"
                        else "the public text ends here; the model sees nothing below"
                    )
                    out.append(f'<tr class="cut"><td colspan="3">{line}</td></tr>')
                    marked = True
                leak = s.shown != "no" and any(f.held_back for f in s.facts)
                cls = ' class="leak"' if leak else ' class="hidden"' if s.shown == "no" else ""
                facts = "<br>".join(_tied(f) for f in s.facts)
                out.append(f"<tr{cls}><td>{s.n}</td><td>{escape(s.text)}</td><td>{facts}</td></tr>")
            out.append("</table>")
        out.append("</details>")
    out.append("</section>")
    return out


def _annotations(packet: ReviewPacket, names: _Names) -> list[str]:
    """Each context episode's annotation once, however many items it serves: what the model is
    shown with the questions, and where the episode's public part ends."""
    seen: dict[str, Any] = {}
    for p in packet.items:
        for c in p.context:
            seen.setdefault(c.episode_id, c)
    out = []
    for eid, c in seen.items():
        a = c.annotation
        out.append(f'<section id="{_anchor(eid, "report")}"><h2>{escape(names.episode(eid).capitalize())}: the annotation shown with its questions</h2>')
        out.append(f"<p>Public part: {escape(_cut(c.cutoff))}." + (f" Description: {escape(a.description_status)}." if a.description_status else "") + "</p><ul>")
        if a.summary:
            out.append(f"<li><b>Summary</b>: {escape(names.text(a.summary.text))}</li>")
        out += [f"<li>{escape(names.text(s.text))}</li>" for s in a.units]
        out.append("</ul>")
        links = [f'<a href="#{_anchor(eid)}">the raw record</a> (technical appendix)']
        if c.text_audit:
            links.append(f'<a href="#{_anchor(eid, "cut")}">where its text is cut</a>')
        out.append(f"<p>{' &middot; '.join(links)}</p></section>")
    return out


def _public_records(packet: ReviewPacket, names: _Names) -> list[str]:
    """Each context episode's public record once, as the model receives it: a technical appendix,
    the one place internal identifiers are shown, collapsed and labelled as such."""
    seen: dict[str, Any] = {}
    for p in packet.items:
        for c in p.context:
            seen.setdefault(c.episode_id, c)
    out = [
        "<section><h2>Technical appendix: exactly what the model receives</h2>",
        "<p>Not needed for judging. This is each episode's raw record as the model receives it, including "
        "TraceForge's internal identifiers, for anyone who wants to verify it.</p>",
    ]
    bound = _bound_ids(packet)
    for eid, c in seen.items():
        shown, note = _short_record(c.episode, bound.get(eid, set()))
        out.append(f'<details id="{_anchor(eid)}"><summary>{escape(names.episode(eid))}</summary>')
        if note:
            out.append(f"<p>{escape(note)}</p>")
        out.append(f"<pre>{escape(_json(shown))}</pre>")
        for sid, text in c.texts.items():
            file = next((a.file for a in c.text_audit if a.source_id == sid and a.file), sid)
            out.append(f"<p>Public text of <code>{escape(file)}</code>:</p><pre>{escape(text)}</pre>")
        out.append("</details>")
    out.append("</section>")
    return out


APPENDIX_LIST = 40  # longer fact lists are shortened in the HTML appendix (packet.json keeps them whole)
APPENDIX_KEEP = 12  # facts kept from each end of a shortened list


def _bound_ids(packet: ReviewPacket) -> dict[str, set[str]]:
    """Episode -> ids of the facts the sampled questions rest on: kept in any shortened record."""
    out: dict[str, set[str]] = {}
    for p in packet.items:
        for f in p.facts:
            eid, _, key = f.ref.partition("#")
            out.setdefault(eid, set()).add(key.partition(":")[2])
    return out


def _short_record(episode: dict[str, Any], keep: set[str]) -> tuple[dict[str, Any], str | None]:
    """The public record with each long fact list cut to its two ends and the facts the questions
    rest on, saying so. A 900-step series made a 49 MB packet; the reviewer needs the shape of the
    record and the facts in question, and packet.json keeps every fact."""
    out, cut = dict(episode), []
    for kind in ("steps", "observations", "events", "relations", "outcomes", "entities"):
        facts = episode.get(kind)
        if not isinstance(facts, list) or len(facts) <= APPENDIX_LIST:
            continue
        ends = set(range(APPENDIX_KEEP)) | set(range(len(facts) - APPENDIX_KEEP, len(facts)))
        chosen = [f for n, f in enumerate(facts) if n in ends or (isinstance(f, dict) and str(f.get("id")) in keep)]
        out[kind] = chosen
        cut.append(f"{len(chosen)} of {len(facts)} {kind}")
    if not cut:
        return episode, None
    return out, ("Shortened for this page: " + ", ".join(cut) + " are shown (the first and last ones, and every one the "
                 "questions rest on). packet.json holds the whole record.")


def render_packet_html(packet: ReviewPacket) -> str:
    families = list(dict.fromkeys(p.item.family for p in packet.items))
    names = _Names(packet)
    head = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>TraceForge review packet</title><style>{_STYLE}</style><body>",
        "<h1>TraceForge review packet</h1>",
        f'<p class="warn">{escape(PRIVATE_WARNING)}</p>',
        f"<p>{len(packet.items)} questions: "
        + ", ".join(f"{sum(p.item.family is f for p in packet.items)} {escape(f.value)}" for f in families)
        + ".</p>",
        "<h2>How to judge</h2><ol>",
        "<li>Read each question and its reference answer, and check them against the source. Each question links to the "
        "annotation the model is shown and to where the text is cut.</li>",
        "<li>Judge each question <b>acceptable</b> or <b>material error</b>. A material error needs at least one error "
        "category and a note saying what is wrong.</li>",
        "<li>Record your judgments in <b>form.xlsx</b>: one row per question, numbered as on this page.</li>",
        "</ol>",
        '<details class="more"><summary><h3>Full rubric</h3> <span>what acceptable means, the criteria, the error categories, '
        "notes on each question family, and how these questions may be used (click to show)</span></summary>",
        f"<p>{escape(INSTRUCTIONS)}</p><h3>Criteria</h3><ul>",
        *(f"<li><b>{escape(criterion_label(k))}</b>: {escape(v)}</li>" for k, v in CRITERIA.items()),
        "</ul><h3>Error categories</h3><ul>",
        *(f"<li><b>{escape(k)}</b>: {escape(v)}</li>" for k, v in CATEGORIES.items()),
        "</ul><h3>Family notes</h3><ul>",
        *(f"<li><b>{escape(f.value)}</b>: {escape(FAMILY_NOTES[f])}</li>" for f in families),
        "</ul><h3>How these questions may be used</h3><ul>",
        *(f"<li>{escape(n)}</li>" for n in packet.usage_notes),
        "</ul></details>",
    ]
    example_id = packet.worked_example.item_id if packet.worked_example else None
    return "\n".join(
        [
            *head,
            *_worked_example(packet, names),
            _filter(packet, families),
            *(_item_html(p, len(packet.items), names, p.item.item_id == example_id) for p in packet.items),
            *_annotations(packet, names),
            *_cut_checks(packet, names),
            *_public_records(packet, names),
            "</body></html>",
        ]
    )


def _filter(packet: ReviewPacket, families) -> str:
    """Show the items of one family. Plain CSS (a radio button per family): the packet carries
    no script, since mail filters often strip or block HTML attachments that do. The sections
    after the items always stay; the browser's own find (Ctrl+F) searches the page."""
    hide = "".join(
        f'body:has(#family-{escape(f.value)}:checked) section.item:not([data-family="{escape(f.value)}"]){{display:none}}' for f in families
    )
    chips = "".join(
        f'<label><input type="radio" name="family" id="family-{escape(f.value)}"> {escape(f.value)} '
        f"({sum(p.item.family is f for p in packet.items)})</label>"
        for f in families
    )
    return (
        f"<style>{hide}</style>"
        f'<div class="filter"><span role="radiogroup" aria-label="Show the questions of one family"><b>Family:</b> '
        f'<label><input type="radio" name="family" id="family-all" checked> all ({len(packet.items)})</label>{chips}</span>'
        f'<span class="remind">Questions 1&ndash;{len(packet.items)}: record each in <b>form.xlsx</b>, in the row with the same '
        "number. Search the page with Ctrl+F (Cmd+F on a Mac).</span></div>"
    )


def blank_form(packet: ReviewPacket) -> dict[str, Any]:
    return {
        "form_version": FORM_VERSION,
        "review_id": packet.review_id,
        "packet_digest": packet.digest(),
        "how_to_fill": FORM_INSTRUCTIONS,
        "allowed": {"judgment": ["acceptable", "material_error"], "criteria": list(CRITERIA), "categories": list(CATEGORIES)},
        "judgments": [
            {"item_id": p.item.item_id, "family": p.item.family.value, "judgment": "", "criteria": {}, "categories": [], "note": ""}
            for p in packet.items
        ],
    }


def write_packet(packet: ReviewPacket, folder: Path) -> list[Path]:
    """Write packet.html, packet.json and the blank form (form.json, and form.xlsx for reviewers
    who prefer a spreadsheet) into a new folder; an existing one is refused, so an earlier packet
    (or a filled form) is never overwritten."""
    from traceforge.review.workbook import write_form_xlsx  # it builds on this module

    try:
        folder.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise ValueError(f"{folder} already exists; a packet is never written over another, so choose a new folder") from None
    files = {
        "packet.html": render_packet_html(packet),
        "packet.json": packet.model_dump_json(indent=2),
        "form.json": json.dumps(blank_form(packet), indent=2),
    }
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")
    return [*(folder / name for name in files), write_form_xlsx(packet, folder / "form.xlsx")]


class FormError(ValueError):
    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("; ".join(problems))


def read_form(form: dict[str, Any]) -> tuple[str, str, list[Judgment]]:
    """(review id, packet digest, judgments) from a filled form. Unjudged rows are left out
    (the gate then names them as missing); a row with findings but no judgment is refused."""
    if not isinstance(form, dict) or not isinstance(form.get("judgments"), list):
        raise FormError(["this is not a review form: expected an object with a list of judgments"])
    problems: list[str] = []
    if form.get("form_version") != FORM_VERSION:
        problems.append(f"this is not a {FORM_VERSION} form")
    judgments: list[Judgment] = []
    for n, row in enumerate(form["judgments"], 1):
        if not isinstance(row, dict) or not isinstance(row.get("criteria") or {}, dict):
            problems.append(f"row {n}: expected an object whose criteria are an object (name -> finding)")
            continue
        row = {k: v for k, v in row.items() if k != "family"}
        row["criteria"] = {k: v for k, v in (row.get("criteria") or {}).items() if v}
        row["note"] = str(row.get("note") or "").strip() or None
        if not row.get("judgment"):
            if row["criteria"] or row.get("categories") or row["note"]:
                problems.append(f"row {n} ({row.get('item_id')}): findings without a judgment")
            continue
        try:
            judgments.append(Judgment.model_validate(row))
        except ValidationError as exc:
            problems.append(f"row {n} ({row.get('item_id')}): " + "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()))
    if problems:
        raise FormError(problems)
    return str(form.get("review_id")), str(form.get("packet_digest")), judgments
