"""The judgment form as an Excel workbook, for reviewers who would rather fill in a spreadsheet
than form.json: one row per question, a dropdown in every cell they fill in, and everything else
locked. A filled workbook reads back into the same form ``read_form`` checks, so both routes
end in the same Gate 3 decision.

Reviewers see no internal identifiers. Rows are numbered as the questions in packet.html are,
and what TraceForge needs to match the form to its packet (each number's item id, the review
id, the packet's digest) is on a very hidden sheet, which Excel's menus cannot show. Criteria
appear by the names reviewers know (``CRITERION_LABELS``); reading translates them back, so
decisions keep the rubric's own names. Forms in the earlier layout (an item_id column and an
About sheet) are still read.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill, Protection
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from traceforge.review.models import ReviewPacket
from traceforge.review.render import CRITERION_LABELS, FORM_VERSION, FormError, blank_form, criterion_label
from traceforge.review.rubric import CATEGORIES, CRITERIA, INSTRUCTIONS

JUDGMENTS, GUIDE, KEY = "Judgments", "How to fill", "TraceForge"
OLD_ABOUT = "About"  # the earlier layout's visible sheet of ids
NUMBER, EXPECTED = "#", "expected answer"
CATEGORY_COLUMNS = 3  # a material error names at least one; three cover every case seen so far
JUDGEMENTS = ("acceptable", "material_error")
FINDINGS = ("acceptable", "material_error", "not_applicable")
FILL_IN = PatternFill("solid", fgColor="FFF2CC")  # the cells a reviewer fills in
HEADER = PatternFill("solid", fgColor="D9D9D9")
FONT = "Arial"


def _criteria_columns() -> list[str]:
    return [criterion_label(c) for c in CRITERIA]


def _category_columns() -> list[str]:
    return [f"category_{n}" for n in range(1, CATEGORY_COLUMNS + 1)]


def _columns() -> list[str]:
    return [NUMBER, "family", "kind", "question", EXPECTED, "judgment", *_criteria_columns(), *_category_columns(), "note"]


def _dropdown(ws, values, columns: list[str], header: list[str], rows: int, prompt: str) -> None:
    dv = DataValidation(
        type="list",
        formula1='"' + ",".join(values) + '"',
        allow_blank=True,
        showErrorMessage=True,
        errorTitle="Not an allowed value",
        error="Pick one of the values in the list.",
        showInputMessage=True,
        promptTitle="Pick from the list",
        prompt=prompt[:255],
    )
    ws.add_data_validation(dv)
    for name in columns:
        letter = get_column_letter(header.index(name) + 1)
        dv.add(f"{letter}2:{letter}{rows + 1}")


def _style(ws, widths: dict[int, float]) -> None:
    for row in ws.iter_rows():
        for cell in row:
            cell.font = Font(name=FONT, bold=cell.font.bold, italic=cell.font.italic)
    for col, width in widths.items():
        ws.column_dimensions[get_column_letter(col)].width = width


def _judgments_sheet(ws, packet: ReviewPacket) -> None:
    header = _columns()
    ws.append(header)
    for cell in ws[1]:
        cell.font, cell.fill = Font(bold=True), HEADER
    for p in packet.items:
        item = p.item
        ws.append([p.position, item.family.value, item.kind, item.public.question, item.private.answer_text])
    rows = len(packet.items)
    fill_in = {header.index(c) + 1 for c in ["judgment", *_criteria_columns(), *_category_columns(), "note"]}
    wrapped = {header.index(c) + 1 for c in ("question", EXPECTED, "note")}
    for r in range(2, rows + 2):
        for c in range(1, len(header) + 1):
            cell = ws.cell(row=r, column=c)
            cell.alignment = Alignment(wrap_text=c in wrapped, vertical="top")
            if c in fill_in:
                cell.fill, cell.protection = FILL_IN, Protection(locked=False)
    _dropdown(ws, JUDGEMENTS, ["judgment"], header, rows, "Required: acceptable, or material_error (which needs a category and a note).")
    _dropdown(ws, FINDINGS, _criteria_columns(), header, rows, "Optional finding for this criterion.")
    _dropdown(ws, CATEGORIES, _category_columns(), header, rows, "For a material_error: what kind of error (see How to fill).")
    widths = {1: 5, 2: 12, 3: 18, 4: 55, 5: 45, **{header.index(c) + 1: 17 for c in [*_criteria_columns(), *_category_columns()]}}
    widths[header.index("judgment") + 1] = 17
    widths[len(header)] = 50
    _style(ws, widths)
    ws.freeze_panes = "B2"
    ws.protection.sheet = True  # only the yellow cells can be edited
    ws.protection.formatColumns = False
    ws.protection.formatRows = False


def _guide_sheet(ws) -> None:
    lines: list[list[Any]] = [
        ["How to fill in this form"],
        [],
        ["Fill in only the yellow cells on the Judgments sheet, one row per question. Every yellow cell has a dropdown: pick a value from it."],
        ["Each row's # is the question's number in packet.html; read the question there before judging it."],
        ["expected answer is the reference answer TraceForge expects; reference_answer is your finding on whether it is right."],
        ["judgment (required): acceptable, or material_error."],
        ["A material_error needs at least one category (category_1 to category_3) and a note saying what is wrong."],
        ["The criteria columns are optional: a finding for each part of the question you checked."],
        ["Leave judgment empty only for a question you have not judged yet: the decision needs every row."],
        ["Do not change the question numbers: TraceForge matches each row to its question by them."],
        [],
        [INSTRUCTIONS],
        [],
        ["Criterion", "What it checks"],
        *([criterion_label(name), text] for name, text in CRITERIA.items()),
        [],
        ["Category", "Meaning"],
        *([name, text] for name, text in CATEGORIES.items()),
        [],
        ["Example rows (for format only; TraceForge does not read this sheet)"],
        [NUMBER, "judgment", criterion_label("reference"), "category_1", "note"],
        [1, "acceptable", "acceptable", "", ""],
        [4, "material_error", "material_error", "reference_error", "The source states the opposite order: the event the expected answer puts second happens first."],
    ]
    for line in lines:
        ws.append(line)
    headings = (1, 14, 15 + len(CRITERIA) + 1, len(lines) - 3, len(lines) - 2)
    for r in headings:
        for cell in ws[r]:
            cell.font = Font(bold=True)
    for row in ws.iter_rows():
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    _style(ws, {1: 30, 2: 90, 3: 17, 4: 17, 5: 60})


def _key_sheet(ws, packet: ReviewPacket) -> None:
    """What TraceForge needs to match a filled form to its packet, where no reviewer sees it."""
    for row in (["form_version", FORM_VERSION], ["review_id", packet.review_id], ["packet_digest", packet.digest()], [], [NUMBER, "item_id"]):
        ws.append(row)
    for p in packet.items:
        ws.append([p.position, p.item.item_id])
    ws.protection.sheet = True
    ws.sheet_state = "veryHidden"


def write_form_xlsx(packet: ReviewPacket, path: Path) -> Path:
    wb = Workbook()
    _judgments_sheet(wb.active, packet)
    wb.active.title = JUDGMENTS
    _guide_sheet(wb.create_sheet(GUIDE))
    _key_sheet(wb.create_sheet(KEY), packet)
    wb.save(path)
    return path


def _key(wb) -> tuple[dict[str, Any], dict[str, str]]:
    """(the form's identity, question number -> item id), from the hidden sheet or the earlier About sheet."""
    sheet = wb[KEY] if KEY in wb.sheetnames else wb[OLD_ABOUT]
    meta, numbers, in_table = {}, {}, False
    for r in sheet.iter_rows(values_only=True):
        if not r or r[0] is None:
            continue
        if str(r[0]).strip() == NUMBER:
            in_table = True
        elif in_table:
            numbers[str(r[0]).strip()] = str(r[1]).strip() if len(r) > 1 and r[1] is not None else ""
        else:
            meta[str(r[0]).strip()] = r[1] if len(r) > 1 else None
    return meta, numbers


def _number(value: str) -> str:
    """A question number as typed or stored: Excel may give 4 back as 4.0."""
    try:
        return str(int(float(value)))
    except ValueError:
        return value


def read_form_xlsx(path: Path) -> dict[str, Any]:
    """A filled workbook as the form dict ``read_form`` checks; every check is left to it."""
    try:
        wb = load_workbook(path, data_only=True)
    except Exception as exc:  # not a workbook at all: zip, xml or format errors
        raise FormError([f"{getattr(path, 'name', 'the file')} cannot be read as an Excel workbook: {exc}"]) from exc
    if JUDGMENTS not in wb.sheetnames or not ({KEY, OLD_ABOUT} & set(wb.sheetnames)):
        raise FormError(["this is not a TraceForge review workbook: it needs its Judgments sheet and its key sheet"])
    meta, numbers = _key(wb)
    rows = list(wb[JUDGMENTS].iter_rows(values_only=True))
    header = [str(h).strip() if h is not None else "" for h in (rows[0] if rows else [])]
    by = "item_id" if "item_id" in header else NUMBER  # the earlier layout showed the ids
    missing = [c for c in (by, "judgment") if c not in header]
    if missing:
        raise FormError([f"the {JUDGMENTS} sheet has no {' or '.join(missing)} column"])
    col = {name: n for n, name in enumerate(header) if name}
    criteria = {c: next((h for h in (criterion_label(c), c) if h in col), None) for c in CRITERIA}  # either name reads

    def value(row, name: str | None) -> str:
        n = col.get(name) if name else None
        return str(row[n]).strip() if n is not None and n < len(row) and row[n] is not None else ""

    judgments, problems = [], []
    for row in rows[1:]:
        given = value(row, by)
        if not given:
            continue
        item_id = given if by == "item_id" else numbers.get(_number(given))
        if item_id is None:
            problems.append(f"the {JUDGMENTS} sheet has a row numbered {given!r}, which is not a question of this packet")
            continue
        categories = [c for c in (value(row, name) for name in _category_columns()) if c]
        judgments.append(
            {
                "item_id": item_id,
                "judgment": value(row, "judgment"),
                "criteria": {c: value(row, h) for c, h in criteria.items() if value(row, h)},
                "categories": list(dict.fromkeys(categories)),
                "note": value(row, "note"),
            }
        )
    if problems:
        raise FormError(problems)
    return {
        "form_version": meta.get("form_version"),
        "review_id": meta.get("review_id"),
        "packet_digest": meta.get("packet_digest"),
        "judgments": judgments,
    }


__all__ = ["CRITERION_LABELS", "read_form_xlsx", "write_form_xlsx"]
