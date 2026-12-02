"""The review packet in the app's own look.

The frozen core renders the packet. This module changes how that page looks and is laid out, and a
few display words. Nothing here reaches a digest, a judgment or a decision: those come from the
packet's data. ``checked`` compares the two pages word by word, and any loss (for example after the
core's HTML changes shape) gives the core's own page instead.

Every pattern below is markup the core writes itself. Content is escaped, so it cannot match one.
"""

from __future__ import annotations

import base64
import re
from collections import Counter
from functools import cache
from html import escape
from html.parser import HTMLParser
from pathlib import Path

from traceforge.review.models import ReviewPacket
from traceforge.review.render import render_packet_html

ASSETS = Path(__file__).parent / "assets"
NO_TEXT = "This dataset has no text, so check the source values below."
BACK = '<p class="back"><a href="#questions">Back to questions</a></p>'
MARK = (
    '<svg viewBox="0 0 64 64" aria-hidden="true"><rect width="64" height="64" rx="14" fill="#5F264A"/>'
    '<path d="M13 17H49M31 17V49M31 32H48" fill="none" stroke="#B0A4A4" stroke-width="5" stroke-linecap="square"/>'
    '<circle cx="48" cy="32" r="3.5" fill="#B0A4A4"/></svg>'
)
LOCK = (
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M16 12h1.4a.6.6 0 0 1 .6.6v6.8a.6.6 0 0 1-.6.6H6.6a.6.6 0 0 1-.6-.6v-6.8a.6.6 0 0 1 .6-.6H8'
    'm8 0V8c0-1.3-.8-4-4-4S8 6.700 8 8v4m8 0H8" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>'
)
STATUS = {"supported_with_caveats": "supported with caveats", "not_supported": "not supported"}

# Display words that change, as (core's text, ours). ``checked`` accepts exactly these.
FORM_STEP = "Record your judgments in <b>form.xlsx</b>: one row per question, numbered as on this page."
OUR_STEP = "Record your judgments on the review page, under the same question number."


def _family(name: str) -> str:
    return name.capitalize()


def _item(section: str, no_text: bool) -> str:
    def meta(m: re.Match) -> str:
        family, kind, rest = m.group(1), m.group(2), m.group(3)
        return f'<p class="meta"><strong>{_family(family)}</strong> &middot; {kind.replace("-", " ")} &middot; {rest}</p>'

    section = re.sub(r'<p class="meta">(\w+) / ([\w-]+) &middot; (.*?) &middot; question \d+ in the form</p>', meta, section, count=1, flags=re.S)
    section = re.sub(r"<p><b>Answer format:</b> (.*?)</p>",
                     lambda m: f'<p class="format"><b>Answer format:</b> {m.group(1).replace("(exact-readout)", "(exact reading)")}</p>', section, count=1, flags=re.S)
    private = '<p class="label">Reference answer (private: the model never sees it)</p>'
    rests = '<p class="label">Where the text tells these facts</p>'
    if private in section and rests in section:
        section = section.replace(private, f'<div class="answer"><p class="label">{LOCK}<span>Reference answer (private: the model never sees it)</span></p>', 1)
        section = section.replace(rests, "</div>" + rests + (f'<p class="neutral">{NO_TEXT}</p>' if no_text else ""), 1)
    for raw, shown in STATUS.items():
        section = section.replace(f"<h3>Quality and caveats</h3> <span>{raw}", f"<h3>Quality and caveats</h3> <span>{shown}", 1)
        section = section.replace(f"<li>Evidence check: {raw}", f"<li>Evidence check: {shown}", 1)
    return section.replace("<h2>Question ", '<h2 class="qn">Question ', 1) + BACK


VISIBLE = {"yes": "seen", "yes, given by the question on purpose": "given", "no (private)": "private"}


def _labelled(table: str, kind: str) -> str:
    """Each cell carries its column's name, so a phone can stack the row as a card."""
    heads = re.findall(r"<th>(.*?)</th>", table, flags=re.S)

    def row(m: re.Match) -> str:
        cells = re.findall(r"<td>(.*?)</td>", m.group(2), flags=re.S)
        if len(cells) != len(heads):
            return m.group(0)
        out = []
        for head, cell in zip(heads, cells):
            mark = f' class="vis vis-{VISIBLE[cell]}"' if kind == "facts" and cell in VISIBLE else ""
            out.append(f'<td data-label="{head}"{mark}>{cell}</td>')
        return f"<tr{m.group(1)}>{''.join(out)}</tr>"

    body = re.sub(r"<tr([^>]*)>(<td>.*?)</tr>", row, table, flags=re.S)
    body = body.replace("<th>", '<th scope="col">')
    return body.replace("<table>", f'<table class="{kind}">', 1)


def _tables(page: str) -> str:
    def one(m: re.Match) -> str:
        t = m.group(0)
        if "<th>source evidence</th>" in t:
            return _labelled(t, "facts")
        if "<th>facts tied to it</th>" in t:
            t = t.replace('<tr class="leak"><td>', '<tr class="leak"><td><span class="leak-tag">Check for a leak</span> ')
            return t.replace("<table>", '<table class="cuts">', 1).replace("<th>", '<th scope="col">')
        if "<th>criterion</th>" in t:
            return _labelled(t, "crit")
        return t

    return re.sub(r"<table>.*?</table>", one, page, flags=re.S)


def _reference(tail: str) -> str:
    """Annotations, cuts and raw records: collapsed, under one heading. A link to an id inside a
    closed ``details`` opens it, so the ids move inside."""
    tail = re.sub(r'<details id="([^"]*)"><summary>(.*?)</summary>', r'<details class="ref"><summary>\2</summary><div id="\1" class="inside">', tail, flags=re.S)
    # close those inner divs: each such details ends at the next top-level </details>
    parts = tail.split('<details class="ref">')
    tail = parts[0] + "".join('<details class="ref">' + p.replace("</details>", "</div></details>", 1) for p in parts[1:])
    tail = re.sub(
        r'<section id="(report-[^"]*)"><h2>(.*?)</h2>(.*?)</section>',
        lambda m: f'<details class="ref note-ref"><summary><h3>{m.group(2)}</h3></summary><div id="{m.group(1)}" class="inside">{m.group(3)}{BACK}</div></details>',
        tail, flags=re.S,
    )
    tail = tail.replace("<section><h2>Where each text is cut</h2>", '<section class="part"><h3>Where each text is cut</h3>')
    tail = tail.replace("<section><h2>Technical appendix: exactly what the model receives</h2>", '<section class="part appendix"><h3>Technical appendix: exactly what the model receives</h3>')
    tail = tail.replace("</section>", BACK + "</section>")
    return f'<section class="reference-part"><h2>Reference material</h2><div class="notes">{tail}</div></section>'


def restyle(page: str, packet: ReviewPacket) -> str:
    no_text = not any(c.text_audit or c.texts for p in packet.items for c in p.context)
    page = page.replace(FORM_STEP, OUR_STEP, 1)
    page = page.replace(" (click to show)</span></summary>", "</span></summary>")
    page = re.sub(r"<style>.*?</style>", lambda m: f"<style>{_style()}</style>", page, count=1, flags=re.S)
    page = _tables(page).replace("<pre>", '<pre tabindex="0">')

    head, rest = page.split("<body>", 1)
    rest = rest.rsplit("</body></html>", 1)[0]
    intro, rest = rest.split('<style>body:has(', 1) if "<style>body:has(" in rest else rest.split("<style></style>", 1)
    filter_css, rest = ("body:has(" + rest).split("</style>", 1)
    bar, rest = rest.split("</span></div>", 1)
    bar = re.sub(r'<span class="remind">.*', "", bar, flags=re.S)
    if bar.count("<span") != bar.count("</span>"):
        raise ValueError("the filter bar has another shape")
    bar = re.sub(r'<label><input type="radio" name="family" id="family-([\w-]+)"( checked)?> (.*?)</label>',
                 lambda m: f'<label class="chip"><input type="radio" name="family" id="family-{m.group(1)}"{m.group(2) or ""}><span>{_family(m.group(3).strip())}</span></label>', bar)

    end = rest.rindex("</section>") if 'class="item"' not in rest else None
    sections = re.findall(r'<section id="[^"]*" class="item".*?</section>', rest, flags=re.S)
    if len(sections) != len(packet.items) or end is not None:
        raise ValueError("the questions have another shape")
    last = rest.index(sections[-1]) + len(sections[-1])
    tail = rest[last:].strip()
    items = "\n".join(_item(s[: -len("</section>")], no_text) + "</section>" for s in sections)
    toc = "".join(
        f'<li><a href="#{escape(p.item.item_id)}" data-family="{escape(p.item.family.value)}"><b>{p.position}</b><span>{_family(escape(p.item.family.value))}</span></a></li>'
        for p in packet.items
    )
    hide = "".join(
        f'body:has(#family-{f}:checked) .toc li:has(a:not([data-family="{f}"])){{display:none}}' for f in sorted({p.item.family.value for p in packet.items})
    )
    return (
        f'{head}<body><a class="skip" href="#questions">Skip to the questions</a>'
        f'<header class="top"><div>{MARK}<span>TraceForge</span></div></header><main><div class="intro">{intro}</div>'
        f"<style>{filter_css}{hide}</style>"
        f'<div class="work"><aside><div class="side"><div id="questions" class="anchor"></div>{bar}</div>'
        f'<nav class="toc" aria-label="Questions"><ol>{toc}</ol></nav></div></aside><div class="flow">{items}</div></div>'
        f"{_reference(tail)}</main></body></html>"
    )


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.words: Counter[str] = Counter()
        self.ids: set[str] = set()
        self.links: set[str] = set()
        self._style = False

    def handle_starttag(self, tag, attrs):
        self._style = tag == "style"
        for k, v in attrs:
            if k == "id":
                self.ids.add(v)
            if k == "href" and v.startswith("#"):
                self.links.add(v[1:])

    def handle_endtag(self, tag):
        if tag == "style":
            self._style = False

    def handle_data(self, data):
        if not self._style and data.strip():
            self.words[" ".join(data.split())] += 1


def read_text(page: str) -> _Text:
    t = _Text()
    t.feed(page)
    return t


# Core text runs left out on purpose: they describe a form file the app does not use.
_DROPPED = re.compile(
    r"Record your judgments in|form\.xlsx|: one row per question, numbered as on this page\.|"
    r"Questions 1–\d+: record each in|, in the row with the same number\. Search the page with Ctrl\+F \(Cmd\+F on a Mac\)\."
)


def _reworded(run: str) -> list[str]:
    """What a core text run may become: exactly these, nothing else."""
    out = [run.removesuffix("(click to show)").strip()]
    for raw, shown in STATUS.items():
        out += [o.replace(raw, shown, 1) for o in list(out) if o.startswith((raw, f"Evidence check: {raw}"))]
    out.append(run.replace("(exact-readout)", "(exact reading)"))
    if re.fullmatch(r"\w+ \(\d+\)", run):  # a family in the filter
        out.append(run.capitalize())
    m = re.fullmatch(r"(\w+) / ([\w-]+) · (.*) · question \d+ in the form", run, flags=re.S)
    if m:  # the family is set apart in bold, so the rest is its own run
        out.append(f"· {m.group(2).replace('-', ' ')} · {m.group(3)}")
    return out


def checked(core: str, ours: str) -> bool:
    """True when ours keeps every run of the core's text, every id and only working links."""
    a, b = read_text(core), read_text(ours)
    if a.ids - b.ids or b.links - b.ids:
        return False
    for run, n in a.words.items():
        if b.words[run] < n and not _DROPPED.fullmatch(run) and not any(b.words[r] for r in _reworded(run) if r and r != run):
            return False
    return True


def packet_page(packet: ReviewPacket) -> str:
    core = render_packet_html(packet)
    try:
        ours = restyle(core, packet)
        if checked(core, ours):
            return ours
        print("packet page: text would be lost; showing the core's page", flush=True)
    except (ValueError, IndexError, KeyError) as exc:
        print(f"packet page: {type(exc).__name__}; showing the core's page", flush=True)
    return core


@cache
def _style() -> str:
    faces = "".join(
        f"@font-face{{font-family:'{name}';font-weight:200 800;font-display:swap;src:url(data:font/woff2;base64,"
        f"{base64.b64encode((ASSETS / file).read_bytes()).decode()}) format('woff2')}}"
        for name, file in (("Manrope", "manrope-latin-wght-normal.woff2"), ("DM Sans", "dm-sans-latin-wght-normal.woff2"))
    )
    return faces + (ASSETS / "packet.css").read_text(encoding="utf-8")
