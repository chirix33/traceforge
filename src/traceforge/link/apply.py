"""Put a link set's links on the facts, as derived evidence pointers.

A run re-reads its bundle at every stage; the links are applied after each read,
like Gate 1's mapping edits, so every later stage (report, freeze, items,
review, package) sees the same evidence and the freeze seal covers it.
"""

from __future__ import annotations

from traceforge.freeze.boundary import fact_index
from traceforge.link.models import LinkSet
from traceforge.trace.model import Pointer, Provenance, TraceDataset


class LinkMismatch(ValueError):
    """A link set does not fit the data it is applied to."""


def apply_links(dataset: TraceDataset, links: LinkSet, mapping_digest: str) -> TraceDataset:
    """Add each link to its fact's evidence (in place) and return the dataset."""
    if (links.source_digest, links.mapping_digest) != (dataset.source_digest, mapping_digest):
        raise LinkMismatch("the link set was made for other data or another mapping")
    episodes = {e.id: e for e in dataset.episodes}
    for eid, linked in links.episodes.items():
        ep = episodes.get(eid)
        if ep is None:
            raise LinkMismatch(f"the link set links episode {eid}, which the data does not have")
        index = fact_index(ep)
        for link in linked.links:
            fact = index.get(link.fact)
            src = dataset.sources.get(link.source_id)
            if fact is None or link.source_id not in ep.source_ids or src is None or src.text is None:
                raise LinkMismatch(f"{eid}: link to {link.fact} in {link.source_id} does not fit the data")
            if not 0 <= link.start < link.end <= len(src.text):
                raise LinkMismatch(f"{eid}: link to {link.fact} lies outside the text of {link.source_id}")
            pointer = Pointer(source_id=link.source_id, kind="text_span", start=link.start, end=link.end, provenance=Provenance.DERIVED)
            if not any((p.source_id, p.kind, p.start, p.end) == (pointer.source_id, pointer.kind, pointer.start, pointer.end) for p in fact.evidence):
                fact.evidence.append(pointer)
    return dataset
