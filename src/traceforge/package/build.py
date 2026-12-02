"""Stage 7: package an item set as a public half and a private half, with receipts and a datasheet.

What goes in. A final package holds the families Gate 3 passed, minus the items
the reviewer judged material errors, and only when that decision was made on
these very items (the item set's current digest). A draft (G4) holds every
family of items that have no decision yet, and says so in every record.

What goes where. The public half has what a model under test may see: each
question with how to answer it, and each episode's frozen public view, public
text and annotation. Everything else is private: reference answers, what each
episode's cutoff held back, matched alternatives, how each item was derived,
item notes (a note can name what a clarification leaves out), the builder rule
(``kind`` names the withheld selector), and every person's name, address and
note. The datasheet is written from the public receipts only.

Evidence pointers. A public fact can point to places in its text that the
public half cuts or withholds (a public event the report mentions again later).
Such a pointer would say where the hidden text mentions the fact, and would
lead nowhere in the public text, so the public record leaves it out and the
held-back record keeps it (``hidden_evidence``, by fact key).

Checks. Every packaged episode's public view and held-back record must
together be exactly its facts, with nothing in both; matched alternatives
must be wholly sealed. A failure is a bug and nothing is written.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from traceforge import __version__, code_sha256
from traceforge.capability.contracts import Family
from traceforge.freeze.boundary import fact_index, relation_key
from traceforge.fsutil import retry_while_busy
from traceforge.items.models import FactRef, Item
from traceforge.package.datasheet import render_datasheet
from traceforge.package.models import EARLIER_PACKAGE_VERSIONS, DRAFT_MARK, FINAL_MARK, PACKAGE_VERSION, Package
from traceforge.review.models import MATERIAL_ERROR_LIMIT

if TYPE_CHECKING:
    from traceforge.capability.report import CapabilityReport
    from traceforge.describe.models import DescriptionSet
    from traceforge.freeze.models import FreezePlan, PrivateSeal, PublicView
    from traceforge.ingest.manifest import Manifest
    from traceforge.items.models import ItemSet
    from traceforge.language.models import ComposedEpisode
    from traceforge.link.models import LinkSet
    from traceforge.review.example import WorkedExample
    from traceforge.review.models import ReviewRequest
    from traceforge.run.models import Gate1Decision, Gate2Decision, Gate3Decision, IngestSummary, ReviewRecord, RunEvent
    from traceforge.trace.model import Episode, TraceDataset

_SPLIT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_KINDS = ("steps", "observations", "events", "relations", "outcomes")


class PackageError(ValueError):
    """The run cannot be packaged as asked, or a package fails its checks."""


@dataclass(frozen=True)
class ReviewHistory:
    """One Gate 3 review of the item set, with how it ended."""

    review: ReviewRequest
    record: ReviewRecord
    decision: Gate3Decision | None
    withdrawn: RunEvent | None
    example: WorkedExample | None = None  # the worked example its packet showed


@dataclass(frozen=True)
class PackageInputs:
    run_id: str
    attempt: int
    draft: bool
    manifest: Manifest
    dataset: TraceDataset
    plan: FreezePlan
    seal: PrivateSeal
    views: dict[str, PublicView]
    composed: dict[str, ComposedEpisode]
    item_set_id: str
    items: ItemSet
    ingest: IngestSummary
    gate1: Gate1Decision
    report: CapabilityReport
    report_digest: str
    gate2: Gate2Decision
    language_version: str
    language_digest: str
    links: LinkSet | None  # evidence links the data was read with (G2)
    link_set_id: str | None
    described: DescriptionSet | None
    reviews: list[ReviewHistory]  # every review of this item set id in this attempt, oldest first
    decided: ReviewHistory | None  # the review that decided these items (final packages only)
    worked_examples: dict[str, Any] = field(default_factory=dict)  # every worked example made, reruns included


# ---------------------------------------------------------------------------- build


def build_package(x: PackageInputs) -> Package:
    digest = x.items.digest()
    decision = x.decided.decision if x.decided else None
    if x.draft and decision is not None:
        raise PackageError("these items have a Gate 3 decision; make the final package instead of a draft")
    if not x.draft:
        if decision is None:
            raise PackageError("a final package needs the Gate 3 decision on these items")
        if (decision.item_set_id, decision.item_set_digest) != (x.item_set_id, digest):
            raise PackageError(f"the Gate 3 decision {decision.review_id} was made on other items than {x.item_set_id} holds now")
        if decision.outcome != "packageable":
            raise PackageError(f"the Gate 3 decision {decision.review_id} is {decision.outcome}; nothing can be packaged from it")
    status = "draft" if x.draft else "final"
    mark = DRAFT_MARK if x.draft else FINAL_MARK

    chosen = _chosen(x.items, decision)
    if not chosen:
        raise PackageError(f"item set {x.item_set_id} has no items to package")
    by_split: dict[str, list[Item]] = {}
    for item in chosen:
        if not _SPLIT.match(item.split):
            raise PackageError(f"split name {item.split!r} cannot be a folder name")
        by_split.setdefault(item.split, []).append(item)
    if len({s.casefold() for s in by_split}) != len(by_split):  # one folder on Windows and macOS
        raise PackageError(f"split names differ only in case: {sorted(by_split)}")

    frozen = {e.episode_id: e for e in x.plan.episodes}
    order = {e.episode_id: n for n, e in enumerate(x.plan.episodes)}
    episodes = {e.id: e for e in x.dataset.episodes}
    sealed = {s.episode_id: set(s.private_keys) for s in x.seal.episodes}
    judgments = {j.item_id: j for j in decision.judgments} if decision else {}

    files: dict[str, bytes] = {}
    splits: dict[str, dict[str, int]] = {}
    with_text = 0  # packaged episodes whose public view carries source text
    for split in sorted(by_split):
        rows = by_split[split]
        context = sorted({eid for i in rows for eid in i.public.context_episode_ids}, key=order.__getitem__)
        if any(frozen[eid].split != split for eid in context):
            raise PackageError(f"an item of split {split} uses an episode of another split")
        alternatives = sorted({r.episode_id for i in rows for r in _refs(i) if r.episode_id in x.plan.reserved})
        shown = {e: _split_evidence(x.views[e]) for e in context}  # (public episode, pointers into hidden text)
        files[f"public/{split}/items.jsonl"] = _jsonl(_public_item(i, mark) for i in rows)
        files[f"public/{split}/episodes.jsonl"] = _jsonl(
            _public_episode(frozen[e], x.views[e], shown[e][0], x.composed[e], mark) for e in context
        )
        files[f"private/{split}/references.jsonl"] = _jsonl(_reference(i, judgments.get(i.item_id), decision, mark) for i in rows)
        files[f"private/{split}/held_back.jsonl"] = _jsonl(
            _held_back(episodes[e], sealed.get(e, set()), x.views[e], shown[e][1], x.dataset, split, mark) for e in context
        )
        if alternatives:
            files[f"private/{split}/alternatives.jsonl"] = _jsonl(
                _alternative(episodes[a], x.plan.reserved[a], sealed.get(a, set()), x.dataset, split, mark) for a in alternatives
            )
        splits[split] = {"items": len(rows), "episodes": len(context), "alternatives": len(alternatives)}
        with_text += sum(bool(x.views[e].texts) for e in context)

    families = {f.value: n for f in Family if (n := sum(i.family is f for i in chosen))}
    left_out = _left_out(x, decision, set(families))
    receipts = _public_receipts(x, status, mark, chosen, families, left_out, splits, with_text)
    files["public/identity.json"] = _json(_identity(x, status, decision, families))
    files["public/receipts.json"] = _json(receipts)
    files["public/capability-report.json"] = _json(x.report.model_dump(mode="json"))
    files["public/datasheet.md"] = render_datasheet(receipts).encode("utf-8")
    files["private/receipts.json"] = _json(_private_receipts(x, decision, mark))

    package_id = ("draft-" if x.draft else "package-") + _content_digest(files)[:12]
    public = _manifest(package_id, "public", status, files, None)
    files["public/manifest.json"] = public
    files["private/manifest.json"] = _manifest(package_id, "private", status, files, _sha(public))
    return Package(package_id=package_id, status=status, files=files, families=families, left_out=left_out, splits=splits)


def _chosen(items: ItemSet, decision: Gate3Decision | None) -> list[Item]:
    if decision is None:
        return list(items.items)
    results = {f.family: f for f in decision.families}
    if set(results) != {i.family for i in items.items}:
        raise PackageError(f"the Gate 3 decision {decision.review_id} does not cover exactly the item set's families")
    ids = {i.item_id for i in items.items}
    dropped = {i for r in results.values() for i in r.dropped}
    if dropped - ids:
        raise PackageError(f"the Gate 3 decision drops items the item set does not hold: {sorted(dropped - ids)[:3]}")
    passed = {f for f, r in results.items() if r.outcome == "passed"}
    return [i for i in items.items if i.family in passed and i.item_id not in dropped]


def _refs(item: Item) -> list[FactRef]:
    p, r = item.public, item.private
    return [
        *p.bindings,
        *(d.fact for d in p.disclosed),
        *(s.fact for s in p.supplied),
        *r.answer_facts,
        *(f for c in r.claims for f in c.bindings),
        *(f for c in r.completions for f in c.answer_facts),
    ]


# ---------------------------------------------------------------------------- records


def _public_item(item: Item, mark: str) -> dict[str, Any]:
    q = item.quality
    return {
        "item_id": item.item_id,
        "family": item.family.value,
        "split": item.split,
        **item.public.model_dump(mode="json"),
        # episode-level: the evidence check's verdict, as approved at Gate 2
        "quality": {"family_status": q.family_status.value, "weaknesses": q.weaknesses, "caveats": q.caveats},
        "package_status": mark,
    }


def _split_evidence(view: PublicView) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """The public view's episode as a record without the text spans that point past its public
    text, and those spans by fact key (see the module notes)."""
    shown = {sid: len(text) for sid, text in view.texts.items()}

    def hidden(p) -> bool:
        return p.kind == "text_span" and (p.source_id not in shown or p.end > shown[p.source_id])

    ep = view.episode.model_copy(deep=True)
    moved: dict[str, list[dict[str, Any]]] = {}
    for key, fact in fact_index(ep).items():
        evidence = getattr(fact, "evidence", None) or []
        if any(hidden(p) for p in evidence):
            moved[key] = [p.model_dump(mode="json") for p in evidence if hidden(p)]
            fact.evidence = [p for p in evidence if not hidden(p)]
    return ep.model_dump(mode="json"), moved


def _public_episode(frozen, view: PublicView, episode: dict[str, Any], composed: ComposedEpisode, mark: str) -> dict[str, Any]:
    return {
        "episode_id": frozen.episode_id,
        "split": frozen.split,
        "cutoff": frozen.cutoff.model_dump(mode="json"),
        "texts_shown": [{"source_id": t.source_id, "shown": t.shown, "cut_at": t.cut_at} for t in frozen.texts],
        "episode": episode,  # the public view, without pointers into hidden text
        "texts": view.texts,
        "annotation": composed.model_dump(mode="json"),
        "package_status": mark,
    }


def _reference(item: Item, judgment, decision: Gate3Decision | None, mark: str) -> dict[str, Any]:
    review = {"review_id": decision.review_id, **judgment.model_dump(mode="json")} if judgment is not None else None
    return {
        "item_id": item.item_id,
        "family": item.family.value,
        "kind": item.kind,
        "episode_id": item.episode_id,
        "split": item.split,
        "private": item.private.model_dump(mode="json"),
        "quality": item.quality.model_dump(mode="json"),
        "review": review,  # the reviewer's judgment, when the item was in the Gate 3 sample
        "package_status": mark,
    }


def _held_back(
    ep: Episode, keys: set[str], view: PublicView, hidden: dict[str, list], dataset: TraceDataset, split: str, mark: str
) -> dict[str, Any]:
    full = fact_index(ep)
    shown = fact_index(view.episode)
    if set(shown) & keys or set(shown) | keys != set(full) or any(shown[k] != full[k] for k in shown):
        raise PackageError(f"episode {ep.id}: its public view and its sealed facts do not add up to the episode")
    record: dict[str, Any] = {"episode_id": ep.id, "split": split, **_facts(ep, keys)}
    record["hidden_evidence"] = hidden  # public facts' pointers into cut or withheld text, by fact key
    record["source_ids"] = ep.source_ids  # the public view leaves these out: raw sources may hold private truth
    record["variant_of"] = ep.variant_of.model_dump(mode="json") if ep.variant_of else None
    record["texts"] = {
        sid: text for sid in ep.source_ids if (text := _text(dataset, sid)) is not None and view.texts.get(sid) != text
    }  # full text wherever the public text was cut or withheld
    record["package_status"] = mark
    return record


def _alternative(ep: Episode, base: str, keys: set[str], dataset: TraceDataset, split: str, mark: str) -> dict[str, Any]:
    if keys != set(fact_index(ep)):
        raise PackageError(f"matched alternative {ep.id} is not wholly sealed")
    return {
        "episode_id": ep.id,
        "alternative_of": base,
        "split": split,  # its base episode's split
        "episode": ep.model_dump(mode="json"),
        "texts": {sid: text for sid in ep.source_ids if (text := _text(dataset, sid)) is not None},
        "package_status": mark,
    }


def _facts(ep: Episode, keys: set[str]) -> dict[str, list]:
    def kept(prefix: str, rows, key=lambda x: x.id):
        return [r.model_dump(mode="json") for r in rows if f"{prefix}:{key(r)}" in keys]

    return {
        "steps": kept("step", ep.steps),
        "observations": kept("observation", ep.observations),
        "events": kept("event", ep.events),
        "relations": kept("relation", ep.relations, relation_key),
        "outcomes": kept("outcome", ep.outcomes),
    }


def _text(dataset: TraceDataset, source_id: str) -> str | None:
    src = dataset.sources.get(source_id)
    return src.text if src is not None else None


# ---------------------------------------------------------------------------- what is left out


def _left_out(x: PackageInputs, decision: Gate3Decision | None, packaged: set[str]) -> dict[str, str]:
    verdicts = {v.family: v for v in x.report.families}
    approved = {a.family for a in x.gate2.approved}
    built = {i.family for i in x.items.items}
    results = {f.family: f for f in decision.families} if decision else {}
    skipped = Counter(s.family for s in x.items.skipped)
    dropped_at_freeze = {f.family: len(f.dropped) for f in x.plan.families}
    out: dict[str, str] = {}
    for family in Family:
        if family.value in packaged:
            continue
        if family in x.gate2.unavailable:
            out[family.value] = f"not supported by the data: {verdicts[family].summary}"
        elif family in x.gate2.declined or family not in approved:
            out[family.value] = "declined at Gate 2"
        elif family not in built:
            why = [f"{skipped[family]} episodes yielded no item"] if skipped[family] else []
            if dropped_at_freeze.get(family):
                why.append(f"{dropped_at_freeze[family]} episodes were unusable after the freeze cut")
            out[family.value] = "approved at Gate 2, but no item could be built" + (f" ({'; '.join(why)})" if why else "")
        elif family in results and results[family].outcome != "passed":
            r = results[family]
            out[family.value] = f"{r.outcome} at Gate 3: {r.reason}"
    return out


# ---------------------------------------------------------------------------- receipts


def error_interval(errors: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval for an error rate seen as ``errors`` in ``n``.

    It treats the sample as draws with replacement, which slightly overstates the
    uncertainty when a sample is a large share of a small family."""
    if not 0 <= errors <= n or n == 0:
        raise ValueError("need 0 <= errors <= n and n > 0")
    tail = (1 - confidence) / 2

    def at_most(k: int, p: float) -> float:
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))

    def solve(f, rising: bool) -> float:  # the p in (0, 1) where f(p) = tail
        lo, hi = 0.0, 1.0
        for _ in range(100):
            mid = (lo + hi) / 2
            if (f(mid) < tail) == rising:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    lower = 0.0 if errors == 0 else solve(lambda p: 1 - at_most(errors - 1, p), rising=True)
    upper = 1.0 if errors == n else solve(lambda p: at_most(errors, p), rising=False)
    return lower, upper


def _when(value) -> str | None:
    return value.isoformat() if value is not None else None


def _edit_counts(edits) -> dict[str, int]:
    counts = {name: len(value) for name, value in edits if isinstance(value, dict) and value}
    if edits.time_unit is not None:
        counts["time_unit"] = 1
    return counts


def _annotation(described: DescriptionSet | None) -> dict[str, Any] | None:
    if described is None:
        return None
    o = described.options
    episodes = list(described.episodes.values())
    usage: Counter[str] = Counter()
    for d in episodes:
        for a in d.attempts:
            usage.update({k: v for k, v in a.usage.items() if isinstance(v, int) and not isinstance(v, bool)})
    return {
        "provider": o.provider,
        "model": o.model,
        "label": o.label(),
        "effort": o.effort,
        "thinking": o.thinking,
        "settings": o.model_dump(mode="json", exclude={"limit", "timeout_s", "base_url"}),
        "prompt_version": described.prompt_version,
        "schema_sha256": described.schema_sha256,
        "served_models": sorted({a.served_model for d in episodes for a in d.attempts if a.served_model}),
        "episodes": {s: sum(d.status == s for d in episodes) for s in ("accepted", "rejected", "skipped")},
        "repaired": sum(d.repaired and d.status == "accepted" for d in episodes),
        "requests": sum(len(d.attempts) for d in episodes),
        "usage": dict(sorted(usage.items())),
        "sent_off_machine": [{k: c[k] for k in ("at", "provider", "model", "destination")} for c in described.consent],
    }


def _links(links: LinkSet | None, link_set_id: str | None) -> dict[str, Any] | None:
    if links is None:
        return None
    o = links.options
    attempts = [a for e in links.episodes.values() for a in e.attempts]
    usage: Counter[str] = Counter()
    for a in attempts:
        usage.update({k: v for k, v in a.usage.items() if isinstance(v, int) and not isinstance(v, bool)})
    return {
        "link_set": link_set_id,
        "version": links.version,
        "provider": o.provider,
        "model": o.model,
        "label": o.label(),
        "prompt_version": links.prompt_version,
        "schema_sha256": links.schema_sha256,
        "window_chars": o.window_chars,
        "overlap": o.overlap,
        "recall_pass": o.recall,
        "served_models": sorted({a.served_model for a in attempts if a.served_model}),
        "counts": links.counts(),
        "requests": len(attempts),
        "usage": dict(sorted(usage.items())),
        "sent_off_machine": [{k: c[k] for k in ("at", "provider", "model", "destination")} for c in links.consent],
    }


def _gate3_public(x: PackageInputs, decision: Gate3Decision | None) -> dict[str, Any]:
    digest = x.items.digest()
    reviews = [
        {
            "review_id": h.review.review_id,
            "route": h.review.route.value,
            "status": h.record.status,
            "of_these_items": h.review.item_set_digest == digest,  # False: items since rebuilt under the same id
            "requested_at": _when(h.review.requested_at),
            "per_family": h.review.options.per_family,
            "sampled": {s.family.value: len(s.sampled) for s in h.review.samples},
            "outcome": h.record.outcome,
            "families": h.record.families,
            "worked_example_shown": h.example is not None,
        }
        for h in x.reviews
    ]
    if decision is None:
        open_ = any(h.record.status == "open" and h.review.item_set_digest == digest for h in x.reviews)
        return {"status": "under review" if open_ else "not reviewed", "reviews": reviews}
    review = x.decided.review
    return {
        "status": "decided",
        "route": decision.route.value,
        "attestation": decision.attestation,
        "review_id": decision.review_id,
        "rubric_version": decision.rubric_version,
        "decided_at": _when(decision.decided_at),
        "per_family": review.options.per_family,
        # never which LLM: reviewers are blind to it, and the private receipts name it
        "worked_example": {"shown": True, "left_this_machine": bool(x.decided.example.consent)} if x.decided.example else None,
        "material_error_limit": str(MATERIAL_ERROR_LIMIT),
        "outcome": decision.outcome,
        "families": [
            {
                "family": f.family.value,
                "population": f.population,
                "sampled": f.sampled,
                "material_errors": f.material_errors,
                "error_rate": f.error_rate,
                "error_rate_95ci": [round(v, 4) for v in error_interval(f.material_errors, f.sampled)],
                "outcome": f.outcome,
                "dropped": len(f.dropped),
                "reason": f.reason,
            }
            for f in decision.families
        ],
        "reviews": reviews,
    }


def _public_receipts(x: PackageInputs, status, mark, chosen, families, left_out, splits, with_text: int) -> dict[str, Any]:
    m, g1, g2, plan = x.manifest, x.gate1, x.gate2, x.plan
    decision = x.decided.decision if x.decided else None
    evidence: dict[str, Counter] = {}
    for item in chosen:
        evidence.setdefault(item.family.value, Counter())[item.quality.answer_evidence] += 1
    return {
        "package": {
            "version": PACKAGE_VERSION,
            "status": status,
            "mark": mark,
            "traceforge_version": __version__,
            "code_sha256": code_sha256(),
            "run_id": x.run_id,
            "attempt": x.attempt,
        },
        "dataset": {
            "dataset_id": x.dataset.dataset_id,
            "domain": x.dataset.domain,
            "adapter": x.dataset.adapter,
            "schema_version": x.dataset.schema_version,
            "source_digest": x.ingest.source_digest,
            "description": m.description,
            "license": m.license,
            "source_url": m.source_url,
            "episodes": x.ingest.episodes,
            "ingest_findings": {s: sum(f.severity.value == s for f in x.ingest.findings) for s in ("error", "warning", "info")},
        },
        "gate1": {
            "action": g1.action.value,
            "decided_at": _when(g1.decided_at),
            "review_digest": g1.review_digest,
            "mapping_edits": _edit_counts(g1.mapping_edits),
            "warnings_shown": g1.warnings_shown,
        },
        "capability_report": {"digest": x.report_digest, "checker_version": x.report.checker_version},
        "gate2": {
            "action": g2.action.value,
            "decided_at": _when(g2.decided_at),
            "report_digest": g2.report_digest,
            "approved": [
                {
                    "family": a.family.value,
                    "status": a.status.value,
                    "episodes": len(a.eligible_episode_ids),
                    "weaknesses": [w.model_dump(mode="json") for w in a.weaknesses],
                    "caveats": a.caveats,
                }
                for a in g2.approved
            ],
            "declined": [f.value for f in g2.declined],
            "unavailable": [f.value for f in g2.unavailable],
        },
        "freeze": {
            "version": plan.version,
            "seal": plan.seal,
            "options": plan.options.model_dump(mode="json"),
            "episodes": len(plan.episodes),
            "splits": dict(sorted(Counter(e.split for e in plan.episodes).items())),
            "split_origin": dict(sorted(Counter(e.split_origin for e in plan.episodes).items())),
            "cutoffs": dict(sorted(Counter(e.cutoff.rule.value for e in plan.episodes).items())),
            "texts": dict(sorted(Counter(t.shown for e in plan.episodes for t in e.texts).items())),
            "reserved_alternatives": len(plan.reserved),
            "families": [
                {"family": f.family.value, "episodes": len(f.episode_ids), "dropped": f.dropped, "mode": f.mode} for f in plan.families
            ],
            "usage_notes": plan.usage_notes,
        },
        "evidence_links": _links(x.links, x.link_set_id),
        "annotation": _annotation(x.described),
        "event_language": {"version": x.language_version, "digest": x.language_digest},
        "items": {
            "item_set": x.item_set_id,
            "version": x.items.version,
            "digest": x.items.digest(),
            "description_set": x.items.description_set,
            "options": x.items.options.model_dump(mode="json"),
            "built": x.items.counts(),
        },
        "gate3": _gate3_public(x, decision),
        "contents": {
            "families": {
                f: {"items": n, "splits": dict(sorted(Counter(i.split for i in chosen if i.family.value == f).items()))}
                for f, n in families.items()
            },
            "splits": splits,
            "answer_evidence": {f: dict(sorted(c.items())) for f, c in evidence.items()},
            "episodes_with_text": with_text,
            "left_out": left_out,
        },
    }


def _private_receipts(x: PackageInputs, decision: Gate3Decision | None, mark: str) -> dict[str, Any]:
    reviews = []
    for h in x.reviews:
        d, w = h.decision, h.withdrawn
        reviews.append(
            {
                "review_id": h.review.review_id,
                "route": h.review.route.value,
                "status": h.record.status,
                "item_set_digest": h.review.item_set_digest,
                "reviewer": h.review.reviewer,
                "requested_by": h.review.requested_by,
                "requested_at": _when(h.review.requested_at),
                "expires_at": _when(h.review.expires_at),
                "packet_digest": h.review.packet_digest,
                "worked_example": h.review.worked_example,
                "withdrawn": {"by": w.actor, "at": _when(w.at), "note": w.detail.get("note")} if w else None,
                "decision": {
                    "decided_by": d.decided_by,
                    "reviewer": d.reviewer,
                    "attestation": d.attestation,
                    "decided_at": _when(d.decided_at),
                    "note": d.note,
                    "outcome": d.outcome,
                }
                if d
                else None,
            }
        )
    return {
        "package_status": mark,
        "gate1": {"decided_by": x.gate1.decided_by, "note": x.gate1.note, "mapping_edits": x.gate1.mapping_edits.model_dump(mode="json")},
        "gate2": {"decided_by": x.gate2.decided_by, "note": x.gate2.note},
        "annotation_consent": list(x.described.consent) if x.described else [],
        "evidence_link_consent": list(x.links.consent) if x.links else [],
        "reviews": reviews,
        "worked_examples": x.worked_examples,
        "worked_example_consent": [c for h in x.reviews if h.example for c in h.example.consent],
        "gate3": {
            "review_id": decision.review_id,
            "judgments": [j.model_dump(mode="json") for j in decision.judgments],
            "dropped": {f.family.value: f.dropped for f in decision.families if f.dropped},
            "mapping_errors": decision.mapping_errors,
        }
        if decision
        else None,
        "items_skipped": [s.model_dump(mode="json") for s in x.items.skipped],
    }


# ---------------------------------------------------------------------------- bytes, manifests


def _line(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _jsonl(rows) -> bytes:
    return b"".join(_line(r) for r in rows)


def _json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# what a package id does not cover: the manifests, and the files that record when and by which run it was made
_NOT_IN_ID = ("/manifest.json", "/receipts.json", "/datasheet.md")


def _content_digest(files: dict[str, bytes], version: str = PACKAGE_VERSION) -> str:
    """What a package id names: every content file and the identity file, but not the receipts and
    datasheet (run id, decision times), so the same content gets the same id from any run."""
    if version in EARLIER_PACKAGE_VERSIONS:  # 0.2.0 named every file but the manifests
        listing = [[path, _sha(data)] for path, data in sorted(files.items()) if not path.endswith("/manifest.json")]
    else:
        listing = [[path, _sha(data)] for path, data in sorted(files.items()) if not path.endswith(_NOT_IN_ID)]
    return _sha(json.dumps([version, listing]).encode())


def _identity(x: PackageInputs, status: str, decision, families: dict[str, int]) -> dict[str, Any]:
    """The package's content identity: what it was made from and what was decided, without the run,
    the times or anyone's name (those are in the receipts)."""
    judged = None
    if decision is not None:
        judged = {
            "route": decision.route.value,
            "rubric_version": decision.rubric_version,
            "outcome": decision.outcome,
            "families": {f.family.value: {"outcome": f.outcome, "dropped": sorted(f.dropped)} for f in decision.families},
            "judgments_sha256": _sha(json.dumps(sorted((j.model_dump(mode="json") for j in decision.judgments), key=lambda j: j["item_id"]),
                                                sort_keys=True).encode()),
        }
    return {
        "package_version": PACKAGE_VERSION,
        "status": status,
        "dataset": {"dataset_id": x.dataset.dataset_id, "source_digest": x.ingest.source_digest},
        "gate1_review_digest": x.gate1.review_digest,
        "capability_report_digest": x.report_digest,
        "gate2_approved": sorted(a.family.value for a in x.gate2.approved),
        "freeze_seal": x.plan.seal,
        "event_language_digest": x.language_digest,
        "evidence_links": x.link_set_id,
        "items": {"set": x.item_set_id, "digest": x.items.digest(), "description_set": x.items.description_set},
        "families": families,
        "gate3": judged,
    }


def _manifest(package_id: str, half: str, status: str, files: dict[str, bytes], public_manifest: str | None) -> bytes:
    prefix = f"{half}/"
    body = {
        "manifest_version": PACKAGE_VERSION,
        "package_id": package_id,
        "half": half,
        "status": status,
        "files": {p.removeprefix(prefix): _sha(d) for p, d in sorted(files.items()) if p.startswith(prefix)},
    }
    if public_manifest is not None:
        body["public_manifest_sha256"] = public_manifest
    return _json(body)


# ---------------------------------------------------------------------------- disk


def write_package(package: Package, parent: Path) -> Path:
    """Write the package to ``parent/<package id>``; never over an existing folder."""
    folder = Path(parent) / package.package_id
    if folder.exists():
        raise PackageError(f"{folder} already exists; packages are never overwritten")
    tmp = folder.with_name(f".{package.package_id}.partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    for path, data in package.files.items():
        target = tmp / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    retry_while_busy(lambda: os.replace(tmp, folder))
    return folder


def verify_package(folder: Path) -> list[str]:
    """Problems with a package folder on disk: files missing, extra or changed since it was made.
    A folder holding only the public half (as shared) is checked on its own."""
    folder = Path(folder)
    problems: list[str] = []
    manifests: dict[str, dict] = {}
    raw: dict[str, bytes] = {}
    for half in ("public", "private"):
        path = folder / half / "manifest.json"
        if not path.is_file():
            continue
        raw[half] = path.read_bytes()
        try:
            manifest = json.loads(raw[half])
        except ValueError:
            problems.append(f"{half}/manifest.json is not JSON")
            continue
        if not isinstance(manifest, dict) or manifest.get("manifest_version") not in (PACKAGE_VERSION, *EARLIER_PACKAGE_VERSIONS) or manifest.get("half") != half:
            problems.append(f"{half}/manifest.json is not a {PACKAGE_VERSION} {half} manifest")
            continue
        listed = manifest.get("files")
        if not isinstance(listed, dict) or not all(isinstance(v, str) for v in listed.values()):
            problems.append(f"{half}/manifest.json does not list its files as name -> sha256")
            continue
        manifests[half] = manifest
        present = {p.relative_to(folder / half).as_posix() for p in (folder / half).rglob("*") if p.is_file()} - {"manifest.json"}
        for name in sorted(set(listed) - present):
            problems.append(f"{half}/{name} is missing")
        for name in sorted(present - set(listed)):
            problems.append(f"{half}/{name} is not in the manifest")
        for name in sorted(set(listed) & present):
            if _sha((folder / half / name).read_bytes()) != listed[name]:
                problems.append(f"{half}/{name} changed since the package was made")
    if not raw:
        return [f"{folder} holds no package (no public/ or private/ manifest)"]
    if set(manifests) == {"public", "private"}:
        pub, priv = manifests["public"], manifests["private"]
        if (pub.get("package_id"), pub.get("status")) != (priv.get("package_id"), priv.get("status")):
            problems.append("the public and private halves belong to different packages")
        if priv.get("public_manifest_sha256") != _sha(raw["public"]):
            problems.append("the public manifest is not the one the private half was made with")
        if not problems:
            files = {f"{h}/{name}": (folder / h / name).read_bytes() for h, m in manifests.items() for name in m["files"]}
            prefix = "draft-" if pub.get("status") == "draft" else "package-"
            if pub.get("package_id") != prefix + _content_digest(files, pub.get("manifest_version"))[:12]:
                problems.append("the package id does not match the package's contents")
    return problems

