"""Adapter contract. An adapter maps a loaded bundle's fields into the trace
format and reports data-quality findings; it must not decide which QA
families are supported (that is the core evidence check's job).

Gate 1 edits are applied by the core after ``map``. An adapter consults them
only where it would otherwise discard source content it cannot interpret,
e.g. a relation label it does not know (``edits.relation_labels``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from traceforge.trace.model import TraceDataset

if TYPE_CHECKING:
    from traceforge.ingest.edits import MappingEdits
    from traceforge.ingest.loader import LoadedBundle


class Adapter(Protocol):
    name: str
    domain: str

    def map(self, bundle: LoadedBundle, edits: MappingEdits) -> TraceDataset: ...
