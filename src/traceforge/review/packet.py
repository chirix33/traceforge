"""Draw the Gate 3 sample from an item set and build the packet a reviewer judges.

Sampling follows SimPhysQA's audit preview: one item per host episode, chosen
at random, then a shuffle; the first ``per_family`` are reviewed. A census
review takes every item instead. The seed is
the item set's digest, so whoever requests the review cannot pick the sample
(by choosing a seed, or by withdrawing and asking again), while different
items -- a regeneration -- get a fresh one. Each family is drawn with its own
generator, so adding a family never changes another family's sample.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from typing import Any

from traceforge.capability.contracts import Family
from traceforge.freeze.boundary import fact_index
from traceforge.freeze.models import EpisodeFreeze, FreezePlan, PublicView
from traceforge.items.models import FactRef, Item, ItemSet
from traceforge.language.build import event_names
from traceforge.language.models import ComposedEpisode
from traceforge.link.linker import split_sentences
from traceforge.review.models import (
    AuditSentence,
    ExampleView,
    Excerpt,
    FamilySample,
    PacketEpisode,
    PacketFact,
    PacketItem,
    ReviewOptions,
    ReviewPacket,
    SentenceFact,
    TextAudit,
)
from traceforge.review.rubric import RUBRIC_VERSION
from traceforge.trace.display import number
from traceforge.trace.model import Episode, FileOrigin, Pointer, Provenance, Source, TraceDataset
from traceforge.trace.timeline import step_time
from traceforge.trace.validate import json_pointer_get

NO_EXAMPLE = "These items have no direct question, so this packet has no worked example."
EXCERPT_CHARS = 400
CONTEXT_CHARS = 80


def draw_sample(items: ItemSet, options: ReviewOptions, seed: str) -> list[FamilySample]:
    by_family: dict = defaultdict(lambda: defaultdict(list))
    for item in items.items:
        by_family[item.family][item.episode_id].append(item.item_id)
    samples = []
    for family in sorted(by_family, key=lambda f: list(type(f)).index(f)):
        episodes = by_family[family]
        if options.census:  # every item, in the item set's order
            sampled = [i.item_id for i in items.items if i.family is family]
        else:
            rng = random.Random(f"{seed}:{family.value}")
            candidates = [rng.choice(sorted(episodes[eid])) for eid in sorted(episodes)]
            rng.shuffle(candidates)
            sampled = candidates[: options.per_family]
        samples.append(
            FamilySample(
                family=family,
                population=sum(len(v) for v in episodes.values()),
                episodes=len(episodes),
                sampled=sampled,
            )
        )
    return samples


def _cut(text: str) -> str:
    return text if len(text) <= EXCERPT_CHARS else text[: EXCERPT_CHARS - 3] + "..."


def _sentences(pointer: Pointer, text: str) -> str:
    """A span as the sentences it covers, numbered as in the packet's text tables."""
    hit = [n for n, (a, b) in enumerate(split_sentences(text), 1) if pointer.start < b and pointer.end > a]
    if not hit:
        return f"characters {pointer.start}-{pointer.end}"
    return f"sentence {hit[0]}" if len(hit) == 1 else f"sentences {hit[0]}-{hit[-1]}"


def _position(origin: FileOrigin, index: int | None = None) -> str:
    """A file, and the row a table row or single-row record has in it."""
    parts = [origin.path] + ([f"sheet {origin.sheet}"] if origin.sheet else [])
    if origin.rows and origin.unit:
        position = origin.rows[index or 0] if index is None or 0 <= index < len(origin.rows) else None
        if position is not None:
            parts.append(f"{origin.unit} {position}")
    return ", ".join(parts)


def where_in_files(pointer: Pointer, src: Source | None) -> str | None:
    """Where a pointer points, in the source's own files; None if the source does not say."""
    if src is None or not src.origins:
        return None
    if pointer.kind == "text_span":
        return f"{src.origins[0].path}, {_sentences(pointer, src.text)}" if src.text is not None else src.origins[0].path
    if pointer.kind == "table_cell":
        return _position(src.origins[0], pointer.row) + (f", column {pointer.column}" if pointer.column else "")
    # a merged record: the file that supplied this top-level key, or the one holding the remaining keys
    key = (pointer.path or "").split("/")[1] if (pointer.path or "").count("/") else ""
    origin = next((o for o in src.origins if key in o.keys), None) or next((o for o in src.origins if not o.keys), src.origins[0])
    return f"{_position(origin)}, at {pointer.path}"


def excerpt(pointer: Pointer, sources: dict[str, Source]) -> Excerpt:
    """What a pointer points at, for a reviewer to compare with the fact. Never raises:
    ingest validated every pointer, but a reviewer should see a broken one, not a crash.
    A link TraceForge placed says so, since the reviewer audits it too."""
    src = sources.get(pointer.source_id)
    where = where_in_files(pointer, src)
    if pointer.kind == "text_span":
        internal = f"{pointer.source_id} characters {pointer.start}-{pointer.end}"
        derived = pointer.provenance is Provenance.DERIVED
        label = (where or internal) + (" (linked by TraceForge: check that this sentence shows the fact)" if derived else "")

        def made(text: str) -> Excerpt:
            return Excerpt(kind=pointer.kind, pointer=label, internal=internal, derived=derived, text=text)

        if src is None or src.text is None:
            return made("(source text not available)")
        text = src.text
        before = text[max(0, pointer.start - CONTEXT_CHARS) : pointer.start]
        after = text[pointer.end : pointer.end + CONTEXT_CHARS]
        return made(f"...{before}[[{_cut(text[pointer.start : pointer.end])}]]{after}...")
    if pointer.kind == "json_pointer":
        internal = f"{pointer.source_id} {pointer.path}"

        def made(text: str) -> Excerpt:
            return Excerpt(kind=pointer.kind, pointer=where or internal, internal=internal, text=text)

        try:
            return made(_cut(json.dumps(json_pointer_get(src.data, pointer.path), default=str)))
        except (AttributeError, KeyError, IndexError, ValueError):
            return made("(pointer does not resolve)")
    internal = f"{pointer.source_id} row {pointer.row}" + (f" column {pointer.column}" if pointer.column else "")

    def made(text: str) -> Excerpt:
        return Excerpt(kind=pointer.kind, pointer=where or internal, internal=internal, text=text)

    rows = src.data if src is not None and isinstance(src.data, list) else None
    if rows is None or pointer.row is None or not 0 <= pointer.row < len(rows):
        return made("(cell not available)")
    row = rows[pointer.row]
    cell = row.get(pointer.column) if pointer.column and isinstance(row, dict) else row
    return made(_cut(json.dumps(cell, default=str)))


def _roles(item: Item) -> list[tuple[FactRef, str]]:
    p, r = item.public, item.private
    return [
        *((f, "binding") for f in p.bindings),
        *((d.fact, "disclosed") for d in p.disclosed),
        *((s.fact, "supplied") for s in p.supplied),
        *((f, "answer") for f in r.answer_facts),
        *((f, "answer") for c in r.completions for f in c.answer_facts),
        *((f, "claim") for c in r.claims for f in c.bindings),
    ]


def fact_labels(ep: Episode, vocabulary: dict[str, str]) -> dict[str, str]:
    """A readable name for every fact of an episode, by key, for reviewers."""
    names = event_names(ep, vocabulary)
    steps = {s.id: s for s in ep.steps}

    def when(step_id: str) -> str:
        step = steps.get(step_id)
        if step is None:
            return f"step {step_id}"
        t = step_time(ep, step)
        if t is not None:
            return f"t={number(t)}"
        return step.timestamp.isoformat() if step.timestamp is not None else f"step {step.index}"

    out = {}
    for key, fact in fact_index(ep).items():
        kind = key.partition(":")[0]
        if kind == "event":
            out[key] = names.get(fact.id, key)
        elif kind == "relation":
            out[key] = f"{names.get(fact.source_id, fact.source_id)} {fact.relation.value} {names.get(fact.target_id, fact.target_id)}"
        elif kind == "observation":
            out[key] = f"{fact.quantity} of {fact.entity_id}" + (f" at {when(fact.step_id)}" if fact.step_id else "")
        elif kind == "outcome":
            out[key] = fact.name
        else:
            out[key] = key
    return out


def _facts(
    item: Item, dataset: TraceDataset, indexes: dict[str, dict[str, Any]], public: dict[str, set[str]], labels: dict[str, dict[str, str]]
) -> list[PacketFact]:
    roles: dict[str, list[str]] = {}
    refs: dict[str, FactRef] = {}
    for ref, role in _roles(item):
        key = str(ref)
        refs.setdefault(key, ref)
        if role not in roles.setdefault(key, []):
            roles[key].append(role)
    out = []
    for key, ref in refs.items():
        fact = indexes[ref.episode_id].get(ref.key)
        pointers = [*([fact.origin] if getattr(fact, "origin", None) else []), *getattr(fact, "evidence", [])]
        if ref.key in public.get(ref.episode_id, set()):
            visibility = "public"
        elif {"disclosed", "supplied"} & set(roles[key]):
            visibility = "disclosed"
        else:
            visibility = "private"
        out.append(
            PacketFact(
                ref=key,
                name=labels[ref.episode_id].get(ref.key, ref.key),
                roles=roles[key],
                visibility=visibility,
                provenance=getattr(getattr(fact, "provenance", None), "value", None),
                content=fact.model_dump(mode="json", exclude={"origin", "evidence"}) if fact is not None else {},
                evidence=[excerpt(p, dataset.sources) for p in pointers],
            )
        )
    return out


def _cut_check(ep: Episode, frozen: EpisodeFreeze, view: PublicView, dataset: TraceDataset) -> tuple[list[SentenceFact], list[TextAudit]]:
    """What the cutoff holds back, and each text of the episode in full with where its public
    part ends and the facts each sentence is tied to (see ``TextAudit``)."""
    index = fact_index(ep)
    private = set(index) - set(fact_index(view.episode))
    labels = fact_labels(ep, dataset.vocabulary)

    def label(key: str) -> str:
        return labels.get(key, key)

    held_back = [SentenceFact(key=k, name=label(k), held_back=True, linked=False) for k in index if k in private]
    audits = []
    for policy in frozen.texts:
        source = dataset.sources[policy.source_id]
        text = source.text or ""
        public_end = {"full": len(text), "truncated": policy.cut_at or 0, "withheld": 0}[policy.shown]
        spans = [
            (key, p)
            for key, fact in index.items()
            for p in getattr(fact, "evidence", [])
            if p.kind == "text_span" and p.source_id == policy.source_id
        ]
        sentences = []
        for n, (a, b) in enumerate(split_sentences(text), 1):
            tied: dict[str, list[Pointer]] = {}
            for key, p in spans:
                if p.start < b and p.end > a:
                    tied.setdefault(key, []).append(p)
            facts = [
                SentenceFact(key=k, name=label(k), held_back=k in private, linked=all(p.provenance is Provenance.DERIVED for p in ps))
                for k, ps in tied.items()
            ]
            shown = "yes" if b <= public_end else "partly" if a < public_end else "no"
            sentences.append(AuditSentence(n=n, text=text[a:b], shown=shown, facts=facts))
        file = source.origins[0].path if source.origins else None
        audits.append(TextAudit(source_id=policy.source_id, file=file, shown=policy.shown, sentences=sentences))
    return held_back, audits


def build_packet(
    review_id: str,
    items: ItemSet,
    samples: list[FamilySample],
    dataset: TraceDataset,
    plan: FreezePlan,
    views: dict[str, PublicView],
    composed: dict[str, ComposedEpisode],
    example: ExampleView | None = None,
) -> ReviewPacket:
    by_id = {i.item_id: i for i in items.items}
    chosen = [by_id[item_id] for s in samples for item_id in s.sampled]
    episodes = {e.id: e for e in dataset.episodes}
    cutoffs = {e.episode_id: e.cutoff for e in plan.episodes}
    wanted = {f.episode_id for i in chosen for f, _ in _roles(i)}
    indexes = {eid: fact_index(episodes[eid]) for eid in sorted(wanted)}
    labels = {eid: fact_labels(episodes[eid], dataset.vocabulary) for eid in sorted(wanted)}
    public = {eid: set(fact_index(v.episode)) for eid, v in views.items()}
    frozen = {e.episode_id: e for e in plan.episodes}
    context_ids = sorted({eid for i in chosen for eid in i.public.context_episode_ids})
    checks = {eid: _cut_check(episodes[eid], frozen[eid], views[eid], dataset) for eid in context_ids}
    packet_items = [
        PacketItem(
            position=n,
            item=item,
            facts=_facts(item, dataset, indexes, public, labels),
            context=[
                PacketEpisode(
                    episode_id=eid,
                    cutoff=cutoffs[eid],
                    annotation=composed[eid],
                    episode=views[eid].episode.model_dump(mode="json"),
                    texts=views[eid].texts,
                    held_back=checks[eid][0],
                    text_audit=checks[eid][1],
                )
                for eid in item.public.context_episode_ids
            ],
        )
        for n, item in enumerate(chosen, 1)
    ]
    no_example = NO_EXAMPLE if example is None and not any(i.family is Family.DIRECT for i in items.items) else None
    return ReviewPacket(
        rubric_version=RUBRIC_VERSION,
        review_id=review_id,
        items=packet_items,
        usage_notes=plan.usage_notes,
        worked_example=example,
        no_example=no_example,
    )
