"""Drive a run through Part A: ingest, Gate 1, the capability report, Gate 2, freeze, describe, language, items, Gate 3 and packaging.

    python -m traceforge.run [--runs DIR] new BUNDLE [--by NAME]
    python -m traceforge.run propose-plan BUNDLE --provider {claude,openai,ollama,local} [--model M] [--base-url URL]
                                 [--effort E] [--thinking on|off] [--timeout S] [--tier {shapes,samples,local}]
                                 [--max-steps N] [--cost-cap USD] [--context FILE | --blind] [--by NAME] [--consent-by NAME]
    python -m traceforge.run show-plan RUN [--html FILE] [--steps]
    python -m traceforge.run edit-plan RUN --by NAME [--from-json FILE] [--accept-merge] [--group-by PATH|none]
                                 [--time-unit UNIT|none] [--meaning LABEL=MEANING] [--drop-rule KIND:N]
                                 [--ignore PATH=REASON] [--cite evidence|origin|rule] [--note TEXT]
    python -m traceforge.run export-plan RUN --out FILE
    python -m traceforge.run show RUN
    python -m traceforge.run list
    python -m traceforge.run edit RUN --by NAME [--exclude ID[=REASON]] [--relation LABEL=MEANING]
                                 [--event-role TYPE=ROLE] [--vocab TERM=NAME] [--time-unit UNIT]
                                 [--unset KIND:KEY] [--clear] [--from-json FILE] [--note TEXT]
    python -m traceforge.run gate1 RUN {approve,revise,cancel} --by NAME --digest REVIEW_DIGEST [--note TEXT]
    python -m traceforge.run link RUN --provider {claude,openai,ollama,local,word-match} [--model M] [--base-url URL]
                                 [--effort E] [--no-fallbacks] [--thinking on|off] [--timeout S]
                                 [--window-chars C] [--overlap N] [--no-recall]
                                 [--limit N] [--by NAME] [--consent-by NAME]
    python -m traceforge.run show-links RUN [--episode ID] [--limit N]
    python -m traceforge.run report RUN
    python -m traceforge.run gate2 RUN {approve,revise,cancel} --by NAME --report-digest D
                                 [--family F ...] [--acknowledge-all] [--note TEXT]
    python -m traceforge.run freeze RUN [--by NAME] [--seed N]
    python -m traceforge.run describe RUN --provider {claude,openai,local,template} [--model M] [--base-url URL]
                                 [--effort E] [--no-fallbacks] [--thinking on|off] [--timeout S]
                                 [--focus ENTITY:QUANTITY ...] [--max-focus N]
                                 [--limit N] [--by NAME] [--consent-by NAME]
    python -m traceforge.run language RUN [--by NAME]
    python -m traceforge.run compose RUN [--set SET_ID] [--episode ID] [--limit N] [--json]
    python -m traceforge.run items RUN [--set SET_ID] [--max-per-episode N] [--by NAME]
    python -m traceforge.run show-items RUN ITEM_SET [--family F] [--episode ID] [--limit N]
                                 [--private] [--record] [--json]
    python -m traceforge.run request-review RUN ITEM_SET --route {designated,self} --by NAME [--reviewer EMAIL]
                                 [--per-family N | --census] [--example ID] [--expires-days D] [--out DIR]
    python -m traceforge.run worked-example RUN ITEM_SET --provider {claude,openai,ollama,local} [--model M] [--base-url URL]
                                 [--effort E] [--thinking on|off] [--timeout S] [--max-steps N]
                                 [--rerun-reason WHY] [--by NAME] [--consent-by NAME]
    python -m traceforge.run show-example RUN [--example ID]
    python -m traceforge.run review-packet RUN REVIEW [--out DIR]
    python -m traceforge.run gate3 RUN --form FILE --by NAME [--token TOKEN] [--attest] [--note TEXT]
    python -m traceforge.run show-review RUN REVIEW
    python -m traceforge.run withdraw-review RUN REVIEW --by NAME --note TEXT
    python -m traceforge.run package RUN ITEM_SET [--draft] [--by NAME] [--out DIR]
    python -m traceforge.run verify-package FOLDER
    python -m traceforge.run resubmit RUN BUNDLE --by NAME
    python -m traceforge.run reopen RUN --by NAME [--note TEXT]
    python -m traceforge.run cancel RUN --by NAME [--note TEXT]

Digests may be given as a unique prefix of at least 12 characters. Decisions
are refused unless the digest matches what is currently on record. Gate 1 takes
the review digest (the data together with its current mapping edits).

``link`` (evidence linking, between Gate 1 and the report) ties the facts of
episodes with text to the sentences that show them; the links are derived and
are audited at Gate 3. ``word-match`` needs no model. With a model, long texts
are read in windows, and a second, recall pass asks for the mentions the first
missed (``--no-recall`` skips it). A completed link set is
applied from the report on; linking after the report sends the run back to
rebuild it.

``items`` builds (or re-verifies) the QA items of the approved families; ``--set``
names the description set whose sentences annotate them (default: event
language only). ``show-items`` prints them; ``--private`` adds the reference
answers, ``--record`` prints each item's full public record (question, public
views, annotation) as JSON.

``worked-example`` has an agent review one direct question by the rubric and show
its steps, as guidance for reviewers: it is never counted, and the reviewer judges
that question too. Read it (``show-example``) before ``request-review --example``.

``request-review`` (Gate 3) samples an item set and writes the review packet
(packet.html to read, packet.json, and form.json or form.xlsx to fill in) to --out, by
default <runs>/<run>/packets/<review>. The packet holds private reference
answers: send it only to the reviewer. ``--route designated`` prints a token
once; the reviewer's filled form comes back with it (``gate3 --token``).
``--route self`` decides in place of an expert and needs ``gate3 --attest``.
``reopen`` returns a run waiting for revision to Gate 1 with the same data, so
its mapping can be corrected (e.g. after a Gate 3 mapping error).

``package`` (Stage 7) writes an item set to --out (default <runs>/<run>/packages)
as <package id>/public and <package id>/private. A final package needs the Gate 3
decision on these items and holds the families it passed; ``--draft`` packages
items not yet decided, marked as a draft in every record. Share only public/.
``verify-package`` checks a package folder (or a shared public half) against its
manifests.

``propose-plan`` (Stage 1) reads a bundle TraceForge has no reader for: an agent
proposes a reading plan, which the generic reader executes, and a run opens at
Gate 1 with it (a failed agent run opens with the best plan it tried, as a draft).
The bundle's manifest ``description`` is sent as the dataset context unless
``--blind`` (or ``--context FILE`` replaces it). By default an outside LLM sees
only shapes (``--tier shapes``): field names, types, counts, format masks and the
time axis, never measured values or text. ``show-plan`` prints the reading card;
``edit-plan`` changes the plan (``--accept-merge`` applies the card's grouping
suggestion); ``export-plan`` writes an approved plan for a manifest to name
(``"adapter": "plan:reading_plan.json"``).

``edit`` starts from the run's current edits and changes only what the flags
name (``--clear`` starts from none, ``--from-json`` replaces them with a file).
Repeatable flags: --exclude, --relation, --event-role, --vocab, --unset.
``--unset`` kinds: exclude, relation, event-role, vocab, time-unit.

Credentials come from the environment (ANTHROPIC_API_KEY or an `ant auth login`
profile, OPENAI_API_KEY); a ./.env file (or --env-file) can supply them.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from traceforge.capability import Family
from traceforge.capability.render import render_text
from traceforge.config import load_env
from traceforge.describe import DescribeOptions, Focus, LLMError
from traceforge.freeze import FreezeError, FreezeOptions, FreezePlan, SealBroken
from traceforge.freeze.render import render_plan
from traceforge.ingest import IngestError, MappingEdits, ReadingPlan, ingest, load_bundle
from traceforge.ingest.agent import ConsentRequired as ReadingConsentRequired
from traceforge.ingest.agent import CostBoundExceeded, ReadingOptions, ReadingProposal, propose, step_sentences
from traceforge.ingest.card import build_card, render_card_html, render_card_text
from traceforge.ingest.plan_reader import group_sizes
from traceforge.ingest.profile import merge_suggestion, profile_bundle
from traceforge.items import ItemLeak, ItemOptions, public_record, render_item, render_summary
from traceforge.link import PROMPT_VERSION as LINK_PROMPT_VERSION
from traceforge.link import LinkOptions
from traceforge.package import DRAFT_MARK, verify_package
from traceforge.review import ExampleOptions, FormError, ReviewOptions, Route, read_form, read_form_xlsx, render_example_text, write_packet
from traceforge.review.render import PRIVATE_WARNING
from traceforge.run import (
    Action,
    ApprovalStale,
    ConcurrentUpdate,
    ConsentRequired,
    DataChanged,
    DescribeInterrupted,
    FamilyApproval,
    LinkInterrupted,
    Gate1Request,
    Gate2Request,
    Gate3Request,
    GateError,
    InvalidTransition,
    MappingEditRequest,
    Pipeline,
    PlanEditRequest,
    RunNotFound,
    RunStore,
    next_operations,
    weaknesses,
)
from traceforge.run.models import IngestSummary, Run
from traceforge.trace.model import EventRole, TemporalRelation

MIN_PREFIX = 12


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    load_env(args.env_file)
    pipeline = Pipeline(RunStore(args.runs))
    try:
        return args.handler(pipeline, args)
    except (
        GateError,
        FormError,
        InvalidTransition,
        DataChanged,
        ApprovalStale,
        ConsentRequired,
        ReadingConsentRequired,
        CostBoundExceeded,
        DescribeInterrupted,
        LinkInterrupted,
        LLMError,
        FreezeError,
        SealBroken,
        ItemLeak,
        IngestError,
        RunNotFound,
        ConcurrentUpdate,
        ValueError,
    ) as exc:
        problems = exc.problems if isinstance(exc, (GateError, FormError)) else [str(exc)]
        print("refused:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 2


# ---------------------------------------------------------------------- commands


def _new(p: Pipeline, a) -> int:
    run = p.start(a.bundle, actor=a.by)
    _print_run(p, run)
    return 0


def _propose_plan(p: Pipeline, a) -> int:
    model = a.model or DEFAULT_MODELS.get(a.provider)
    if model is None:
        raise ValueError("--model is required for a local server")
    options = ReadingOptions(
        provider=a.provider,
        model=model,
        base_url=a.base_url,
        effort=a.effort or ({"openai": "low"}.get(a.provider)),
        thinking=None if a.thinking is None else a.thinking == "on",
        tier=a.tier,
        timeout_s=a.timeout,
        max_steps=a.max_steps,
        cost_cap_usd=a.cost_cap,
    )
    context = a.context.read_text(encoding="utf-8") if a.context else None
    bundle = load_bundle(a.bundle)
    proposal = propose(bundle, options, consent_by=a.consent_by, context=context, use_context=not a.blind)
    print("\n".join(step_sentences(proposal)))
    cost = f", ${proposal.usage.usd:.2f}" if proposal.usage.usd is not None else ""
    print(f"agent {proposal.status} in {proposal.wall_s:.0f} s ({proposal.usage.requests} requests{cost}; "
          f"{proposal.data_chars} characters of data shown, {proposal.tier} tier)")
    if proposal.plan is None:
        out = Path(a.runs) / "proposals" / f"{proposal.started_at:%Y%m%d-%H%M%S}-{proposal.digest()[:8]}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(proposal.model_dump_json(indent=2), encoding="utf-8")
        raise ValueError(f"the agent produced no plan to show at Gate 1 ({proposal.finding}); its receipt is in {out}")
    if proposal.plan_source == "best-draft":
        print(f"the agent did not finish; Gate 1 opens with the best plan it tried ({proposal.draft_errors} errors)")
    run = p.start(a.bundle, actor=a.by, plan=proposal.plan, proposal=proposal)
    _print_card(p, run)
    _print_run(p, run)
    return 0


def _reading(p: Pipeline, run: Run, profile=None):
    if run.reading_plan is None:
        raise ValueError(f"run {run.id} is read by a registry adapter; it has no reading plan")
    result = ingest(run.bundle_path, run.mapping_edits, strict_edits=False, plan=run.reading_plan)
    try:
        proposal = p.store.read_artifact(run, "reading-proposal", ReadingProposal, attempt=1)
    except FileNotFoundError:
        proposal = None
    edits = sum(e.detail.get("elements_changed", 0) for e in run.history if e.kind == "gate1:plan-edit")
    card = build_card(load_bundle(run.bundle_path), run.reading_plan, result.dataset, result.findings,
                      proposal=proposal, profile=profile, edits=edits)
    return card, proposal


def _print_card(p: Pipeline, run: Run, profile=None) -> None:
    card, _ = _reading(p, run, profile)
    print(render_card_text(card))


def _show_plan(p: Pipeline, a) -> int:
    run = p.store.load(a.run)
    card, proposal = _reading(p, run)
    if a.steps and proposal is not None:
        print("\n".join(step_sentences(proposal)))
        print()
    print(render_card_text(card))
    if a.html:
        a.html.write_text(render_card_html(card), encoding="utf-8")
        print(f"\nreading card written to {a.html}")
    print(f"\nplan digest: {run.plan_digest}\nreview digest (for gate1): {run.review_digest}")
    return 0


def _edit_plan(p: Pipeline, a) -> int:
    run = p.store.load(a.run)
    if run.reading_plan is None:
        raise ValueError(f"run {run.id} is read by a registry adapter; it has no reading plan to edit")
    if a.from_json:
        plan = ReadingPlan.model_validate_json(a.from_json.read_text(encoding="utf-8"))
    else:
        plan = run.reading_plan.model_copy(deep=True)
    wire = plan.model_dump(mode="json")
    profile = None
    if a.accept_merge:
        bundle = load_bundle(run.bundle_path)
        profile = profile_bundle(bundle)
        merge = merge_suggestion(bundle, run.reading_plan, profile, len(group_sizes(bundle, run.reading_plan)))
        if merge is None:
            raise ValueError("the reading card makes no grouping suggestion for this plan")
        wire["episodes"]["key"] = {"path": merge.key}
    if a.group_by:
        wire["episodes"]["key"] = None if a.group_by == "none" else {"path": a.group_by}
    if a.time_unit:
        wire["episodes"]["time_unit"] = None if a.time_unit == "none" else a.time_unit
    for item in a.meaning or []:
        label, meaning = _pair(item, "--meaning")
        if not wire["relations"]:
            raise ValueError("--meaning: the plan has no relations rule")
        for rule in wire["relations"]:
            rule["meaning"][label] = TemporalRelation(meaning).value
    for item in sorted(a.drop_rule or [], key=lambda x: -int(x.partition(":")[2] or 0)):
        kind, _, n = item.partition(":")
        if kind not in ("entities", "steps", "observations", "events", "relations", "outcomes") or not n.isdigit() or not 1 <= int(n) <= len(wire[kind]):
            raise ValueError(f"--drop-rule {item!r}: use KIND:N, N counting from 1 as the card numbers the rules")
        del wire[kind][int(n) - 1]
    for item in a.ignore or []:
        path, reason = _pair(item, "--ignore")
        wire["ignored"][path] = reason
    if a.cite:
        wire["cite"] = None if a.cite == "rule" else a.cite
    request = PlanEditRequest(decided_by=a.by, note=a.note, plan=ReadingPlan.model_validate(wire), base_mapping_digest=run.mapping_digest)
    run = p.edit_plan(a.run, request)
    _print_card(p, run, profile)
    _print_run(p, run)
    return 0


def _export_plan(p: Pipeline, a) -> int:
    run = p.store.load(a.run)
    if run.reading_plan is None:
        raise ValueError(f"run {run.id} is read by a registry adapter; it has no reading plan")
    from traceforge.run.models import Gate1Decision

    try:
        gate1 = p.store.read_artifact(run, "gate1", Gate1Decision)
    except FileNotFoundError:
        gate1 = None
    if gate1 is None or gate1.action is not Action.APPROVE or gate1.plan_digest != run.plan_digest:
        raise ValueError("only a plan approved at Gate 1 can be exported; approve this run's reading first")
    a.out.write_text(run.reading_plan.model_dump_json(indent=1, exclude_defaults=True), encoding="utf-8")
    print(f"approved reading plan {run.plan_digest[:16]} written to {a.out}; name it in a manifest as "
          f'"adapter": "plan:{a.out.name}" to read the same kind of data without the agent')
    return 0


def _show(p: Pipeline, a) -> int:
    _print_run(p, p.store.load(a.run), history=True)
    return 0


def _list(p: Pipeline, a) -> int:
    for run in p.store.list():
        print(f"{run.id}  {run.state.value:18} attempt {run.attempt}  {run.bundle_path}")
    return 0


_UNSET = {
    "exclude": "exclude_episodes",
    "relation": "relation_labels",
    "event-role": "event_roles",
    "vocab": "vocabulary",
}


def _edit(p: Pipeline, a) -> int:
    run = p.store.load(a.run)
    if a.from_json:
        edits = MappingEdits.model_validate_json(a.from_json.read_text(encoding="utf-8"))
    else:
        edits = MappingEdits() if a.clear else run.mapping_edits.model_copy(deep=True)
    for item in a.unset or []:
        kind, _, key = item.partition(":")
        if kind == "time-unit":
            edits.time_unit = None
        elif kind in _UNSET and key:
            if getattr(edits, _UNSET[kind]).pop(key, None) is None:
                raise ValueError(f"--unset {item}: there is no such edit")
        else:
            raise ValueError(f"--unset {item!r}: use KIND:KEY with KIND one of {', '.join([*_UNSET, 'time-unit'])}")
    for item in a.exclude or []:
        eid, _, reason = item.partition("=")
        edits.exclude_episodes[eid] = reason
    for item in a.relation or []:
        label, meaning = _pair(item, "--relation")
        edits.relation_labels[label] = TemporalRelation(meaning)
    for item in a.event_role or []:
        etype, role = _pair(item, "--event-role")
        edits.event_roles[etype] = EventRole(role)
    for item in a.vocab or []:
        term, name = _pair(item, "--vocab")
        edits.vocabulary[term] = name
    if a.time_unit:
        edits.time_unit = a.time_unit
    request = MappingEditRequest(decided_by=a.by, note=a.note, edits=edits, base_mapping_digest=run.mapping_digest)
    _print_run(p, p.edit_mapping(a.run, request))
    return 0


def _pair(item: str, flag: str) -> tuple[str, str]:
    key, sep, value = item.partition("=")
    if not sep or not key or not value:
        raise ValueError(f"{flag} {item!r}: expected KEY=VALUE")
    return key, value


def _gate1(p: Pipeline, a) -> int:
    run = p.store.load(a.run)
    request = Gate1Request(
        action=Action(a.action), decided_by=a.by, note=a.note, review_digest=_expand(a.digest, run.review_digest)
    )
    _print_run(p, p.gate1(a.run, request))
    return 0


def _report(p: Pipeline, a) -> int:
    run = p.store.load(a.run)
    if run.report_digest is None:
        run, report, digest = p.build_report(a.run)
    else:
        report, digest = p.report(a.run)
    print(render_text(report))
    print(f"report digest: {digest}")
    print(f"next: {', '.join(next_operations(run.state))}")
    return 0


def _gate2(p: Pipeline, a) -> int:
    run = p.store.load(a.run)
    report, digest = p.report(a.run)
    families = []
    verdicts = {v.family: v for v in report.families}
    for name in a.family or []:
        fam = Family(name)
        verdict = verdicts[fam]
        approval = FamilyApproval(family=fam)
        if a.acknowledge_all:
            weak = weaknesses(verdict)
            approval = FamilyApproval(
                family=fam, acknowledged_weaknesses=[w.id for w in weak], acknowledged_caveats=bool(verdict.caveats)
            )
            for w in weak:
                print(f"acknowledging {fam.value} weakness: {w.id} ({w.description})")
            for c in verdict.caveats:
                print(f"acknowledging {fam.value} caveat: {c}")
        families.append(approval)
    request = Gate2Request(
        action=Action(a.action),
        decided_by=a.by,
        note=a.note,
        report_digest=_expand(a.report_digest, run.report_digest),
        families=families,
    )
    run = p.gate2(a.run, request)
    _print_run(p, run)
    return 0


def _freeze(p: Pipeline, a) -> int:
    run = p.freeze(a.run, actor=a.by, options=FreezeOptions(seed=a.seed))
    _print_run(p, run)
    return 0


# Defaults: Claude per the Anthropic model guidance; OpenAI as SimPhysQA's annotation stage used it.
DEFAULT_MODELS = {"claude": "claude-opus-5-5", "openai": "gpt-5.6-sol", "ollama": "gpt-oss:120b-cloud", "template": "template-v1"}
DEFAULT_EFFORT = {"claude": "medium", "openai": "medium"}


def _describe(p: Pipeline, a) -> int:
    model = a.model or DEFAULT_MODELS.get(a.provider)
    if not model:
        raise ValueError("--model is required for a local server")
    focus = [Focus(entity=e, quantity=q) for e, _, q in (f.partition(":") for f in a.focus)] if a.focus else None
    options = DescribeOptions(
        provider=a.provider,
        model=model,
        base_url=a.base_url,
        effort=a.effort or DEFAULT_EFFORT.get(a.provider),
        refusal_fallbacks=not a.no_fallbacks,
        thinking=None if a.thinking is None else a.thinking == "on",
        timeout_s=a.timeout,
        focus=focus,
        max_focus=a.max_focus,
        limit=a.limit,
        cost_cap_usd=a.cost_cap,
    )
    run, described = p.describe(a.run, options, actor=a.by, consent_by=a.consent_by)
    _print_run(p, run)
    return 0


def _link(p: Pipeline, a) -> int:
    model = a.model or {**DEFAULT_MODELS, "word-match": "word-match-v1"}.get(a.provider)
    if model is None:
        raise ValueError("--model is required for a local server")
    options = LinkOptions(
        provider=a.provider,
        model=model,
        base_url=a.base_url,
        effort=a.effort or DEFAULT_EFFORT.get(a.provider),
        refusal_fallbacks=not a.no_fallbacks,
        thinking=None if a.thinking is None else a.thinking == "on",
        timeout_s=a.timeout,
        window_chars=a.window_chars,
        overlap=a.overlap,
        recall=not a.no_recall,
        limit=a.limit,
        cost_cap_usd=a.cost_cap,
    )
    run, links = p.link(a.run, options, actor=a.by, consent_by=a.consent_by)
    c = links.counts()
    print(f"link set {options.set_id(LINK_PROMPT_VERSION)} ({options.label()}): {len(links.episodes)} episodes done")
    if links.usd is not None:
        print(f"  cost so far: ${links.usd:.2f}")
    print(f"  {c['linked']} of {c['targets']} facts without evidence now linked; {c['links']} links "
          f"({c['by_model']} by the model, {c['by_recall']} by the recall pass, {c['by_word_match']} by matching names); "
          f"{c['dropped']} refused entries")
    print(f"  episodes: {c['accepted']} accepted ({c['repaired']} after a repair), {c['rejected']} rejected, {c['skipped']} skipped; "
          f"{c['windowed']} read in windows; recall pass done for {c['recall_done']}, incomplete for {c['recall_incomplete']}")
    _print_run(p, run)
    return 0


def _show_links(p: Pipeline, a) -> int:
    links = p.links(a.run)
    if links is None:
        raise ValueError(f"run {a.run} has no completed link set yet; run link first")
    run = p.store.load(a.run)
    dataset = p._reread_result(run, run.mapping_edits, linked=False)[0].dataset
    shown = 0
    for eid, linked in links.episodes.items():
        if (a.episode and eid != a.episode) or not linked.links or shown >= a.limit:
            continue
        shown += 1
        print(f"episode {eid}: {linked.linked} of {linked.targets} facts linked ({linked.status})")
        for link in linked.links:
            text = dataset.sources[link.source_id].text[link.start : link.end]
            print(f"  {link.fact}  [S{link.sentence}, {link.by}]  {text[:160]}")
    return 0


def _language(p: Pipeline, a) -> int:
    run, layer = p.language(a.run, actor=a.by)
    counts: dict[str, int] = {}
    for episode in layer.episodes.values():
        for claim in episode.claims():
            counts[claim.kind] = counts.get(claim.kind, 0) + 1
    print(f"event language ({layer.version}) for {len(layer.episodes)} episodes: {counts}")
    _print_run(p, run)
    return 0


def _compose(p: Pipeline, a) -> int:
    composed = p.composed(a.run, a.set)
    if a.episode and a.episode not in composed:
        raise ValueError(f"no episode {a.episode} in this run")
    chosen = [composed[a.episode]] if a.episode else list(composed.values())[: a.limit]
    if a.json:
        print(json.dumps([c.model_dump(mode="json") for c in chosen], indent=2))
        return 0
    for c in chosen:
        status = f" (description {c.description_status})" if c.description_status else ""
        print(f"== {c.episode_id}{status}")
        for sentence in ([c.summary] if c.summary else []) + c.units:
            print(f"  [{sentence.unit_id or 'summary'}] {sentence.text}")
    return 0


def _items(p: Pipeline, a) -> int:
    options = ItemOptions(max_per_episode=a.max_per_episode)
    run, items = p.items(a.run, a.set, options, actor=a.by)
    print(f"item set {options.set_id(a.set)}: {render_summary(items)}")
    _print_run(p, run)
    return 0


def _show_items(p: Pipeline, a) -> int:
    items = p.item_set(a.run, a.item_set)
    chosen = [i for i in items.items if (not a.family or i.family.value == a.family) and (not a.episode or a.episode in i.public.context_episode_ids)]
    chosen = chosen[: a.limit]
    if a.record:
        _, views = p.frozen(a.run)
        composed = p.composed(a.run, items.description_set)
        print(json.dumps([public_record(i, views, composed) for i in chosen], indent=2))
        return 0
    if a.json:
        print(json.dumps([i.model_dump(mode="json", exclude=None if a.private else {"private"}) for i in chosen], indent=2))
        return 0
    print(render_summary(items))
    for i in chosen:
        print(render_item(i, private=a.private))
    return 0


_ROUTES = {"designated": Route.DESIGNATED, "self": Route.SELF_ATTESTED}


def _packet_folder(p: Pipeline, run_id: str, review_id: str, out: Path | None) -> Path:
    return out if out is not None else p.store.root / run_id / "packets" / review_id


def _request_review(p: Pipeline, a) -> int:
    options = ReviewOptions(per_family=a.per_family, census=a.census)
    run, review, packet, token = p.request_review(
        a.run, a.item_set, _ROUTES[a.route], a.by, reviewer=a.reviewer, options=options, expires_days=a.expires_days, example=a.example
    )
    files = write_packet(packet, _packet_folder(p, run.id, review.review_id, a.out))
    print(f"review {review.review_id} of item set {review.item_set_id} ({review.route.value}):")
    for s in review.samples:
        print(f"  {s.family.value:15} {len(s.sampled):3} of {s.population} items sampled ({s.episodes} episodes)")
    print(f"  packet digest: {review.packet_digest}")
    print(f"  packet written to {files[0].parent}")
    print(f"  {PRIVATE_WARNING}")
    if token:
        print(f"  reviewer: {review.reviewer}; the link expires {review.expires_at:%Y-%m-%d %H:%M} UTC")
        print(f"  token (shown once, not stored; send it to the reviewer with the packet): {token}")
    else:
        print("  self-attested: decide with `gate3 --attest` once form.json or form.xlsx is filled in")
    _print_run(p, run)
    return 0


def _worked_example(p: Pipeline, a) -> int:
    model = a.model or DEFAULT_MODELS.get(a.provider)
    if model is None:
        raise ValueError("--model is required for a local server")
    options = ExampleOptions(
        provider=a.provider,
        model=model,
        base_url=a.base_url,
        effort=a.effort or DEFAULT_EFFORT.get(a.provider),
        thinking=None if a.thinking is None else a.thinking == "on",
        timeout_s=a.timeout,
        max_steps=a.max_steps,
    )
    run, example_id, example = p.worked_example(a.run, a.item_set, options, actor=a.by, consent_by=a.consent_by, rerun_reason=a.rerun_reason,
                                                cost_cap_usd=a.cost_cap)
    print(f"worked example {example_id}:")
    print(render_example_text(example))
    print(f"read it before using it; a packet shows it with: request-review ... --example {example_id}" if example.status == "finished" else "it failed, so no packet can show it")
    return 0


def _show_example(p: Pipeline, a) -> int:
    examples = p.worked_examples(a.run)
    if a.example and a.example not in examples:
        raise ValueError(f"run {a.run} has no worked example {a.example}; it has {', '.join(examples) or 'none'}")
    for eid, example in examples.items():
        if not a.example or a.example == eid:
            print(f"worked example {eid}:")
            print(render_example_text(example))
    return 0


def _review_packet(p: Pipeline, a) -> int:
    review, packet = p.review(a.run, a.review)
    files = write_packet(packet, _packet_folder(p, a.run, review.review_id, a.out))
    print(f"packet of {review.review_id} written to {files[0].parent}")
    print(f"  {PRIVATE_WARNING}")
    return 0


def _gate3(p: Pipeline, a) -> int:
    form = read_form_xlsx(a.form) if a.form.suffix.lower() == ".xlsx" else json.loads(a.form.read_text(encoding="utf-8"))
    review_id, packet_digest, judgments = read_form(form)
    request = Gate3Request(
        decided_by=a.by,
        note=a.note,
        review_id=review_id,
        packet_digest=packet_digest,
        judgments=judgments,
        token=a.token,
        attestation=a.attest,
    )
    run, decision = p.gate3(a.run, request)
    _print_decision(decision)
    _print_run(p, run)
    return 0


def _show_review(p: Pipeline, a) -> int:
    run = p.store.load(a.run)
    record = run.reviews.get(a.review)
    if record is None:
        raise ValueError(f"run {run.id} has no review {a.review}; it has {', '.join(run.reviews) or 'none'}")
    if record.status == "decided":
        _print_decision(p.gate3_decision(a.run, a.review))
        return 0
    review, _ = p.review(a.run, a.review)
    print(f"review {review.review_id} of item set {review.item_set_id}: {record.status} ({review.route.value}, reviewer {review.reviewer})")
    for s in review.samples:
        print(f"  {s.family.value:15} {len(s.sampled):3} of {s.population} items sampled")
    return 0


def _print_decision(d) -> None:
    print(f"Gate 3 decision on {d.review_id} ({d.route.value}, decided by {d.decided_by}): {d.outcome}")
    if d.attestation:
        print(f"  attested: {d.attestation}")
    for f in d.families:
        print(f"  {f.family.value:15} {f.outcome:10} {f.reason}")
    if d.mapping_errors:
        print(f"  mapping errors on {', '.join(d.mapping_errors)}: the run goes back to Gate 1 (use `reopen` to fix the mapping)")


def _package(p: Pipeline, a) -> int:
    run, package, folder = p.package(a.run, a.item_set, parent=a.out, draft=a.draft, actor=a.by)
    print(f"{package.status} package {package.package_id} of item set {a.item_set}, written to {folder}")
    if package.status == "draft":
        print(f"  {DRAFT_MARK}")
    for family, n in package.families.items():
        print(f"  {family:15} {n:5} items")
    for family, why in package.left_out.items():
        print(f"  {family:15} left out: {why}")
    for split, row in package.splits.items():
        print(f"  split {split}: {row['items']} items, {row['episodes']} episodes, {row['alternatives']} matched alternatives")
    print("  share only public/; private/ holds the reference answers, held-back data and who decided what")
    _print_run(p, run)
    return 0


def _verify_package(p: Pipeline, a) -> int:
    problems = verify_package(a.folder)
    if problems:
        print(f"{a.folder}: {len(problems)} problems", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    halves = [h for h in ("public", "private") if (a.folder / h / "manifest.json").is_file()]
    print(f"{a.folder}: every file matches its manifest ({' and '.join(halves)})")
    return 0


def _withdraw_review(p: Pipeline, a) -> int:
    _print_run(p, p.withdraw_review(a.run, a.review, a.by, a.note))
    return 0


def _resubmit(p: Pipeline, a) -> int:
    _print_run(p, p.resubmit(a.run, a.bundle, actor=a.by))
    return 0


def _reopen(p: Pipeline, a) -> int:
    _print_run(p, p.reopen(a.run, a.by, note=a.note))
    return 0


def _cancel(p: Pipeline, a) -> int:
    _print_run(p, p.cancel(a.run, actor=a.by, note=a.note))
    return 0


# ---------------------------------------------------------------------- helpers


def _expand(given: str, actual: str | None) -> str:
    """Expand a prefix of the digest on record. A mismatch is refused here with a
    CLI-specific hint; the gate itself still checks the full digest."""
    if actual and len(given) >= MIN_PREFIX and actual.startswith(given):
        return actual
    if len(given) < MIN_PREFIX:
        raise ValueError(f"digest {given!r} is too short; give at least {MIN_PREFIX} characters")
    raise ValueError(
        f"digest {given[:MIN_PREFIX]}... does not match the one on record; it may be mistyped, "
        "or the run moved on since you looked (run `show` again)"
    )


def _print_run(p: Pipeline, run: Run, history: bool = False) -> None:
    print(f"run {run.id}: {run.state.value} (attempt {run.attempt})")
    print(f"  bundle: {run.bundle_path}")
    print(f"  data digest: {run.source_digest}")
    if run.link_set:
        print(f"  evidence links: {run.link_set} ({run.link_sets.get(run.link_set)})")
    if run.report_digest:
        print(f"  report digest: {run.report_digest}")
    if run.language_digest:
        print(f"  event language digest: {run.language_digest}")
    for item_set_id, digest in run.item_sets.items():
        print(f"  item set {item_set_id}: digest {digest[:16]}")
    for review_id, r in run.reviews.items():
        outcome = f": {r.outcome} {r.families}" if r.outcome else ""
        print(f"  {review_id} of {r.item_set} ({r.route.value}): {r.status}{outcome}")
    for package_id, k in run.packages.items():
        print(f"  {package_id} of {k.item_set}: {k.status}, {k.items} items" + (f", after {k.review_id}" if k.review_id else ""))
    if run.reading_plan is not None:
        print(f"  reading plan: {run.plan_digest[:16]} (show-plan for the reading card)")
    if not run.mapping_edits.is_empty():
        print(f"  mapping edits: {run.mapping_edits.model_dump_json(exclude_defaults=True)}")
    if p.store.has_artifact(run, "ingest") and run.state.value == "ingested":
        summary = p.store.read_artifact(run, "ingest", IngestSummary)
        print(f"  review digest (for gate1): {run.review_digest}")
        print(f"  {summary.episodes} episodes from {summary.dataset_id} ({summary.adapter} adapter)")
        for f in summary.findings:
            print(f"    {f.severity.value:7} {f.code}{' [' + f.episode_id + ']' if f.episode_id else ''}: {f.message}")
    for set_id, d in p.descriptions(run.id).items():
        status = {s: sum(e.status == s for e in d.episodes.values()) for s in ("accepted", "rejected", "skipped")}
        repaired = sum(e.repaired and e.status == "accepted" for e in d.episodes.values())
        print(f"  {set_id} ({d.options.label()}): {status}, {repaired} accepted after repair")
        for e in [e for e in d.episodes.values() if e.status == "rejected"][:3]:
            print(f"    rejected {e.episode_id}: {e.attempts[-1].finding}")
        for c in d.consent:
            print(f"    data sent to {c['destination']} with consent of {c['by']} at {c['at']}")
    if run.state.value == "frozen":
        plan = render_plan(p.store.read_artifact(run, "freeze", FreezePlan))
        print("\n".join("  " + line for line in plan.splitlines()))
    if history:
        for e in run.history:
            who = f" by {e.actor}" if e.actor else ""
            print(f"  {e.at:%Y-%m-%d %H:%M:%S} #{e.attempt} {e.kind}{who} {e.detail or ''}")
    nxt = next_operations(run.state)
    print(f"  next: {', '.join(nxt) if nxt else 'nothing; the run is finished'}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m traceforge.run")
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="run storage folder (default: ./runs)")
    parser.add_argument("--env-file", type=Path, default=Path(".env"), help="credentials file (default: ./.env)")
    sub = parser.add_subparsers(required=True)

    def cmd(name, handler, *args):
        sp = sub.add_parser(name)
        sp.set_defaults(handler=handler)
        for flags, kwargs in args:
            sp.add_argument(*flags, **kwargs)
        return sp

    run_arg = (("run",), {})
    by = (("--by",), {"required": True, "help": "who is deciding"})
    note = (("--note",), {})
    actions = (("action",), {"choices": [a.value for a in Action]})
    many = {"action": "append"}
    cmd("new", _new, (("bundle",), {"type": Path}), (("--by",), {}))
    cmd(
        "propose-plan",
        _propose_plan,
        (("bundle",), {"type": Path}),
        (("--provider",), {"required": True, "choices": ["claude", "openai", "ollama", "local"]}),
        (("--model",), {"help": "default: claude-opus-5-5 (claude), gpt-5.6-sol (openai), gpt-oss:120b-cloud (ollama); required for local"}),
        (("--base-url",), {"help": "local server, e.g. http://localhost:8000"}),
        (("--effort",), {"choices": ["low", "medium", "high", "xhigh", "max"], "help": "default: low for OpenAI"}),
        (("--thinking",), {"choices": ["on", "off"]}),
        (("--timeout",), {"type": float, "default": 600.0}),
        (("--tier",), {"choices": ["shapes", "samples", "local"], "help": "what the LLM may see (default: shapes, or local for a local LLM)"}),
        (("--max-steps",), {"type": int, "default": ReadingOptions.model_fields["max_steps"].default}),
        (("--cost-cap",), {"type": float, "default": ReadingOptions.model_fields["cost_cap_usd"].default, "help": "USD; the run is refused if its worst case is above it"}),
        (("--context",), {"type": Path, "help": "a text file with the dataset context (replaces the manifest description)"}),
        (("--blind",), {"action": "store_true", "help": "send no dataset name or description"}),
        (("--by",), {}),
        (("--consent-by",), {"help": "who agrees to send the bundle's shapes (or samples) off this machine"}),
    )
    cmd("show-plan", _show_plan, run_arg, (("--html",), {"type": Path, "help": "also write the card as a web page"}),
        (("--steps",), {"action": "store_true", "help": "also print the agent's steps"}))
    cmd(
        "edit-plan",
        _edit_plan,
        run_arg,
        by,
        (("--from-json",), {"type": Path, "help": "replace the plan with this file"}),
        (("--accept-merge",), {"action": "store_true", "help": "apply the card's grouping suggestion"}),
        (("--group-by",), {"metavar": "PATH|none"}),
        (("--time-unit",), {"metavar": "UNIT|none"}),
        (("--meaning",), {**many, "metavar": "LABEL=MEANING", "help": ", ".join(r.value for r in TemporalRelation)}),
        (("--drop-rule",), {**many, "metavar": "KIND:N"}),
        (("--ignore",), {**many, "metavar": "PATH=REASON"}),
        (("--cite",), {"choices": ["evidence", "origin", "rule"], "help": "a person's override of TraceForge's rule"}),
        note,
    )
    cmd("export-plan", _export_plan, run_arg, (("--out",), {"type": Path, "required": True}))
    cmd("show", _show, run_arg)
    cmd("list", _list)
    cmd(
        "edit",
        _edit,
        run_arg,
        by,
        (("--exclude",), {**many, "metavar": "ID[=REASON]"}),
        (("--relation",), {**many, "metavar": "LABEL=MEANING", "help": ", ".join(r.value for r in TemporalRelation)}),
        (("--event-role",), {**many, "metavar": "TYPE=ROLE", "help": ", ".join(r.value for r in EventRole)}),
        (("--vocab",), {**many, "metavar": "TERM=NAME"}),
        (("--time-unit",), {}),
        (("--unset",), {**many, "metavar": "KIND:KEY"}),
        (("--clear",), {"action": "store_true"}),
        (("--from-json",), {"type": Path}),
        note,
    )
    cmd("gate1", _gate1, run_arg, actions, by, (("--digest",), {"required": True, "help": "review digest"}), note)
    cmd(
        "link",
        _link,
        run_arg,
        (("--provider",), {"required": True, "choices": ["claude", "openai", "ollama", "local", "word-match"]}),
        (("--model",), {"help": "default: claude-opus-5-5 (claude), gpt-5.6-sol (openai), gpt-oss:120b-cloud (ollama); required for local"}),
        (("--base-url",), {"help": "local server, e.g. http://localhost:8000"}),
        (("--effort",), {"choices": ["low", "medium", "high", "xhigh", "max"]}),
        (("--no-fallbacks",), {"action": "store_true"}),
        (("--thinking",), {"choices": ["on", "off"]}),
        (("--timeout",), {"type": float, "default": 600.0}),
        (("--window-chars",), {"type": int, "default": 20000, "help": "read longer texts in windows of this many characters"}),
        (("--overlap",), {"type": int, "default": 3, "help": "sentences each window repeats from the one before"}),
        (("--no-recall",), {"action": "store_true", "help": "skip the second pass that looks for missed mentions"}),
        (("--limit",), {"type": int, "help": "link at most N more episodes in this call"}),
        (("--cost-cap",), {"type": float, "help": "USD: stop before the recorded spend passes this (OpenAI's recorded price; a local server is free)"}),
        (("--by",), {}),
        (("--consent-by",), {"help": "who agrees to send the texts off this machine"}),
    )
    cmd("show-links", _show_links, run_arg, (("--episode",), {}), (("--limit",), {"type": int, "default": 3}))
    cmd("report", _report, run_arg)
    cmd(
        "gate2",
        _gate2,
        run_arg,
        actions,
        by,
        (("--report-digest",), {"required": True}),
        (("--family",), {"action": "append", "choices": [f.value for f in Family]}),
        (("--acknowledge-all",), {"action": "store_true", "help": "accept every weakness and caveat of the chosen families"}),
        note,
    )
    cmd("freeze", _freeze, run_arg, (("--by",), {}), (("--seed",), {"type": int, "default": 0}))
    cmd(
        "describe",
        _describe,
        run_arg,
        (("--provider",), {"required": True, "choices": ["claude", "openai", "ollama", "local", "template"]}),
        (("--model",), {"help": "default: claude-opus-5-5 (claude), gpt-5.6-sol (openai), gpt-oss:120b-cloud (ollama); required for local"}),
        (("--base-url",), {"help": "local server, e.g. http://localhost:8000"}),
        (("--effort",), {"choices": ["low", "medium", "high", "xhigh", "max"]}),
        (("--no-fallbacks",), {"action": "store_true", "help": "turn off Claude's server-side refusal fallbacks"}),
        (("--thinking",), {"choices": ["on", "off"], "help": "local servers and Ollama: reasoning phase on/off (default: the model's)"}),
        (("--timeout",), {"type": float, "default": 600.0, "help": "seconds per request (default 600)"}),
        (("--focus",), {"action": "append", "metavar": "ENTITY:QUANTITY"}),
        (("--max-focus",), {"type": int, "default": 1}),
        (("--limit",), {"type": int, "help": "describe at most N more episodes in this call"}),
        (("--cost-cap",), {"type": float, "help": "USD: stop before the recorded spend passes this (OpenAI's recorded price; a local server is free)"}),
        (("--by",), {}),
        (("--consent-by",), {"help": "who agrees to send the public views off this machine"}),
    )
    cmd("language", _language, run_arg, (("--by",), {}))
    cmd(
        "compose",
        _compose,
        run_arg,
        (("--set",), {"help": "description set id to join with the event language"}),
        (("--episode",), {}),
        (("--limit",), {"type": int, "default": 3, "help": "episodes to print (default 3)"}),
        (("--json",), {"action": "store_true"}),
    )
    cmd(
        "items",
        _items,
        run_arg,
        (("--set",), {"help": "description set id whose sentences annotate the items"}),
        (("--max-per-episode",), {"type": int, "default": 1, "help": "items per family per episode (default 1)"}),
        (("--by",), {}),
    )
    cmd(
        "show-items",
        _show_items,
        run_arg,
        (("item_set",), {}),
        (("--family",), {"choices": [f.value for f in Family]}),
        (("--episode",), {}),
        (("--limit",), {"type": int, "default": 5, "help": "items to print (default 5)"}),
        (("--private",), {"action": "store_true", "help": "include reference answers"}),
        (("--record",), {"action": "store_true", "help": "full public records as JSON"}),
        (("--json",), {"action": "store_true"}),
    )
    cmd(
        "request-review",
        _request_review,
        run_arg,
        (("item_set",), {}),
        (("--route",), {"required": True, "choices": list(_ROUTES), "help": "designated: send to a reviewer; self: decide in place of an expert"}),
        by,
        (("--reviewer",), {"help": "designated route: the reviewer's email address"}),
        (("--per-family",), {"type": int, "default": ReviewOptions().per_family, "help": "items sampled per family (default 10)"}),
        (("--census",), {"action": "store_true", "help": "review every item instead of a sample"}),
        (("--example",), {"help": "a finished worked example of these items for the packet to show"}),
        (("--expires-days",), {"type": float, "default": 14.0, "help": "designated route: days the token stays valid (default 14)"}),
        (("--out",), {"type": Path, "help": "packet folder (default: <runs>/<run>/packets/<review>)"}),
    )
    cmd(
        "worked-example",
        _worked_example,
        run_arg,
        (("item_set",), {}),
        (("--provider",), {"required": True, "choices": ["claude", "openai", "ollama", "local"]}),
        (("--model",), {"help": "default: claude-opus-5-5 (claude), gpt-5.6-sol (openai), gpt-oss:120b-cloud (ollama); required for local"}),
        (("--base-url",), {"help": "local server, e.g. http://localhost:8000"}),
        (("--effort",), {"choices": ["low", "medium", "high", "xhigh", "max"]}),
        (("--thinking",), {"choices": ["on", "off"]}),
        (("--timeout",), {"type": float, "default": 600.0}),
        (("--max-steps",), {"type": int, "default": ExampleOptions.model_fields["max_steps"].default}),
        (("--rerun-reason",), {"help": "why these items need another worked example, such as a factual mistake in the first"}),
        (("--cost-cap",), {"type": float, "help": "USD: stop before the recorded spend passes this (OpenAI's recorded price; a local server is free)"}),
        (("--by",), {}),
        (("--consent-by",), {"help": "who agrees to send the question, its private answer and its source text off this machine"}),
    )
    cmd("show-example", _show_example, run_arg, (("--example",), {}))
    cmd("review-packet", _review_packet, run_arg, (("review",), {}), (("--out",), {"type": Path}))
    cmd(
        "gate3",
        _gate3,
        run_arg,
        (("--form",), {"type": Path, "required": True, "help": "the packet's form.json or form.xlsx, filled in"}),
        by,
        (("--token",), {"help": "designated route: the token sent with the packet"}),
        (("--attest",), {"action": "store_true", "help": "self-attested route: I am taking this decision in place of an expert"}),
        note,
    )
    cmd("show-review", _show_review, run_arg, (("review",), {}))
    cmd("withdraw-review", _withdraw_review, run_arg, (("review",), {}), by, (("--note",), {"required": True}))
    cmd(
        "package",
        _package,
        run_arg,
        (("item_set",), {}),
        (("--draft",), {"action": "store_true", "help": "package items Gate 3 has not decided yet, marked as a draft"}),
        (("--by",), {}),
        (("--out",), {"type": Path, "help": "folder to write the package into (default: <runs>/<run>/packages)"}),
    )
    cmd("verify-package", _verify_package, (("folder",), {"type": Path}))
    cmd("resubmit", _resubmit, run_arg, (("bundle",), {"type": Path}), by)
    cmd("reopen", _reopen, run_arg, by, note)
    cmd("cancel", _cancel, run_arg, by, note)
    return parser


if __name__ == "__main__":
    sys.exit(main())
