"""The package datasheet: a Markdown page for people, in the sections of "Datasheets for Datasets"
(Gebru et al.). It is written from the public receipts alone, so nothing private can reach it.
What TraceForge cannot know (why the data was collected, who maintains it) is left for the
dataset owner to complete, and says so."""

from __future__ import annotations

from typing import Any

from traceforge.freeze.freezer import EARLIER_SAME_EPISODE_NOTES, SAME_EPISODE_NOTE
from traceforge.package.models import DRAFT_MARK
from traceforge.review.models import ATTESTATION, Route

OWNER = "_To be completed by the dataset owner._"
# Said once, as a known limit of the data (Composition), not as a rule every user must remember.
_SAME_EPISODE = {SAME_EPISODE_NOTE, *EARLIER_SAME_EPISODE_NOTES}


def route_sentence(gate3: dict[str, Any]) -> str:
    """How the package was (or was not) reviewed at Gate 3, in one sentence."""
    if gate3.get("status") == "under review":
        return "Not reviewed yet: these items are out for Gate 3 review, and this is a draft."
    if gate3.get("status") != "decided":
        return "Not reviewed at Gate 3: this is a draft."
    if gate3["route"] == Route.SELF_ATTESTED.value:
        return (
            "Self-attested: the Gate 3 decision was taken in TraceForge by someone standing in for an expert, "
            f'who ticked "{ATTESTATION}" No expert reviewed this package.'
        )
    return (
        "Reviewed by a designated reviewer, who received the review packet by email with a private, expiring link "
        "(an email address shows who controls it, not their expertise)."
    )


def _pct(value: float) -> str:
    return f"{value:.0%}"


def _counts(counts: dict[str, int]) -> str:
    return ", ".join(f"{n} {k}" for k, n in counts.items() if n) or "none"


def render_datasheet(r: dict[str, Any]) -> str:
    pkg, ds, g3, contents = r["package"], r["dataset"], r["gate3"], r["contents"]
    draft = pkg["status"] == "draft"
    approved = {a["family"]: a for a in r["gate2"]["approved"]}
    results = {f["family"]: f for f in g3.get("families", [])}
    out: list[str] = [f"# Datasheet: {ds['dataset_id']} (TraceForge package)", ""]
    if draft:
        out += [f"> **{DRAFT_MARK}.** Every record in this package carries this mark.", ""]
    out += [
        f"- **Status:** {pkg['status']}",
        f"- **Gate 3:** {route_sentence(g3)}",
        f"- **Made by:** TraceForge {pkg['traceforge_version']} ({pkg['version']}), run {pkg['run_id']}, attempt {pkg['attempt']}",
        "",
        "## At a glance",
        "",
        "| Family | Items | Gate 2 | Gate 3 sample | Material errors | Error rate (95% interval) | Gate 3 outcome |",
        "|---|---|---|---|---|---|---|",
    ]
    for family, row in contents["families"].items():
        status = approved[family]["status"] if family in approved else "-"
        f = results.get(family)
        if f:
            lo, hi = f["error_rate_95ci"]
            sample = f"{f['sampled']} of {f['population']}"
            rate = f"{_pct(f['error_rate'])} ({_pct(lo)}-{_pct(hi)})"
            out.append(f"| {family} | {row['items']} | {status} | {sample} | {f['material_errors']} | {rate} | {f['outcome']} |")
        else:
            out.append(f"| {family} | {row['items']} | {status} | not reviewed | - | - | - |")
    if contents["left_out"]:
        out += ["", "Families not in this package:", ""]
        out += [f"- **{family}**: {why}" for family, why in contents["left_out"].items()]

    out += ["", "## Motivation", ""]
    out += [f"- **Source data:** {ds['description'] or 'no description in the bundle manifest'}" + (f" ({ds['source_url']})" if ds["source_url"] else "")]
    out += [f"- **Why this package was made, by whom, and with what funding:** {OWNER}"]

    out += ["", "## Composition", ""]
    out += [
        "- **An instance** is one question about one or more episodes of the source data. Its public record "
        "(`public/<split>/items.jsonl`) gives the question, how the answer must be given, and the episodes it is "
        "about; each episode's public view, public text and annotation are in `public/<split>/episodes.jsonl`. "
        "Reference answers are only in the private half (`private/<split>/references.jsonl`).",
        "- **Held back:** where an episode is cut for prediction, everything after the cut is left out of its "
        "public view and kept in `private/<split>/held_back.jsonl`; the public view and that record together hold "
        "every fact of the episode. So does every evidence pointer of a public fact that points into cut or withheld "
        "text: it is only in that record (`hidden_evidence`), since it would show where the hidden text mentions the fact. "
        "Matched alternatives (the runs that counterfactual answers are read from) are in "
        "`private/<split>/alternatives.jsonl`.",
        "- **Known limitation:** no item's public part contains another item's answer (TraceForge refuses to build an "
        "item set where one does), but a reading one item shows can lie close to another item's held-back answer about "
        "the same episode -- for example a nearby time of a smoothly changing series -- and so still hint at it.",
        "",
        "| Split | Items | Episodes | Matched alternatives (private) |",
        "|---|---|---|---|",
    ]
    out += [f"| {s} | {row['items']} | {row['episodes']} | {row['alternatives']} |" for s, row in contents["splits"].items()]
    out += ["", "**Known limits of each family** (accepted at Gate 2; every item repeats its episode's caveats):", ""]
    for family in contents["families"]:
        a = approved.get(family)
        if a is None:
            continue
        weak = "; ".join(w["description"] for w in a["weaknesses"]) or "none"
        caveats = "; ".join(a["caveats"]) or "none"
        evidence = contents["answer_evidence"].get(family, {})
        out.append(
            f"- **{family}** ({a['status']}): weaker on: {weak}. Caveats: {caveats}. "
            f"Answers that point into the source: {evidence.get('source', 0)}; only through TraceForge's evidence links: "
            f"{evidence.get('linked', 0)}; resting on labels only: {evidence.get('labels-only', 0)}."
        )

    fr, an, ln = r["freeze"], r["annotation"], r["evidence_links"]
    out += ["", "## Collection and annotation process", ""]
    out += [
        f"- **Source:** read by the `{ds['adapter']}` adapter into TraceForge's trace record (schema {ds['schema_version']}); "
        f"{ds['episodes']} episodes; ingest findings: {_counts(ds['ingest_findings'])}. Data digest `{ds['source_digest']}`.",
        f"- **Gate 1 (how the data was read):** {r['gate1']['action']} on {r['gate1']['decided_at'][:10]}; "
        f"mapping edits: {_counts(r['gate1']['mapping_edits'])}.",
        *(
            [
                f"- **Evidence linking:** {ln['label']} tied {ln['counts']['linked']} of the {ln['counts']['targets']} facts that "
                "pointed nowhere into the text to the sentences that show them "
                f"({ln['counts']['by_model']} links by the model, {ln['counts'].get('by_recall', 0)} more found by its second, "
                f"recall pass, {ln['counts']['by_word_match']} by matching names). These links are "
                "TraceForge's work, not the source's: they are marked derived, the evidence check counts them as needing audit, "
                "and Gate 3 reviewers check them. "
                + (
                    "To place them, each episode's whole text, including the parts later cut or withheld, was sent to "
                    f"{ln['sent_off_machine'][0]['destination']} with recorded consent."
                    if ln.get("sent_off_machine")
                    else "No text left this machine for linking."
                )
            ]
            if ln
            else []
        ),
        f"- **Gate 2 (which question families the evidence supports):** {r['gate2']['action']} on {r['gate2']['decided_at'][:10]}, "
        f"from capability report `{r['capability_report']['digest'][:16]}` (checker {r['capability_report']['checker_version']}).",
        f"- **Freeze (before any model saw the data):** splits {_counts(fr['splits'])} (origin: {_counts(fr['split_origin'])}); "
        f"cutoffs: {_counts(fr['cutoffs'])}; seal `{fr['seal'][:16]}`.",
    ]
    if an is None:
        out.append("- **Annotation:** no LLM. Episodes are annotated by TraceForge's deterministic event language only (the structured-only baseline).")
    else:
        sent = f" Public views were sent to {an['sent_off_machine'][0]['destination']} with recorded consent." if an["sent_off_machine"] else ""
        out.append(
            f"- **Annotation:** {an['label']} described each episode's public view (prompt {an['prompt_version']}); "
            f"episodes {_counts(an['episodes'])}, {an['repaired']} accepted after one repair; models that answered: "
            f"{', '.join(an['served_models']) or 'not reported'}.{sent} Its sentences are joined with TraceForge's deterministic event language "
            f"({r['event_language']['version']})."
        )
    it = r["items"]
    out.append(f"- **Questions:** built by TraceForge's deterministic item builders ({it['version']}), with no model, from the frozen data.")
    if g3["status"] == "decided":
        out.append(
            f"- **Gate 3 (review):** up to {g3['per_family']} items per family were sampled (one per episode) and judged acceptable or "
            f"material error against rubric {g3['rubric_version']}. A family passes when at most {g3['material_error_limit']} "
            "of its sample are material errors; items judged material errors are left out. The interval is an exact binomial "
            "(Clopper-Pearson) interval for the family's error rate: with samples this small it is wide, and the sample can "
            "only rule out high error rates, not prove a low one."
        )
        if g3.get("worked_example"):
            left = g3["worked_example"]["left_this_machine"]
            out.append(
                "- **Worked example shown to the reviewer:** the packet showed one direct question worked through by an AI assistant, "
                "as guidance on applying the rubric. It was not counted, the packet said it does not replace the reviewer's judgment, and "
                "the reviewer judged that question too. "
                + ("To write it, the question, its reference answer and its source text were sent to an outside LLM with recorded consent." if left else "It was written on this machine.")
            )
    out += ["", "## Uses", ""]
    out += [
        "- **Intended:** evaluating models on the question families above, and training or evaluating predictors on the "
        "train split with the held-back futures as targets.",
        "- **Keep the private half private.** It holds the reference answers and the held-back future of every split; "
        "a model under test that has seen it can no longer be evaluated on this package.",
        *(f"- {note}" for note in fr["usage_notes"] if note not in _SAME_EPISODE),
        f"- **Uses to avoid:** {OWNER}",
    ]
    out += ["", "## Distribution", ""]
    out.append(f"- **License of the source data:** {ds['license'] or 'not stated in the bundle manifest; confirm the terms before sharing'}.")
    if contents["episodes_with_text"]:
        out.append(
            f"- **Copied text:** the public half carries source text for {contents['episodes_with_text']} episodes (cut where an "
            "episode is cut). Confirm the license above allows redistributing that text before sharing the public half."
        )
    out += ["", "## Maintenance", "", f"- {OWNER}"]
    out.append(
        "- **Integrity:** each half's `manifest.json` lists the sha256 of every file; "
        "`python -m traceforge.run verify-package <folder>` checks them."
    )
    return "\n".join(out) + "\n"
