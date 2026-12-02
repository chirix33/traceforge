"""Records of Stage 5: deterministic event and relation language.

Every claim is rebuilt from the public view alone and must come out identical
when checked again; nothing here is written by a model.
"""

from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

LANGUAGE_VERSION = "traceforge-event-language/0.2.0"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


ClaimKind = Literal[
    "event_description",  # what an event is, from its definition alone (no step-specific timing)
    "event_schedule",  # where an event falls relative to the observed window
    "step_event",  # an event's status at one observed step
    "between_steps",  # an event boundary that falls between two observed steps
    "relation",  # one temporal relation exactly as the source states it
    "relation_conflict",  # a pair the source gives more than one relation
    "order_note",  # what the order statements rest on, or why there is no single order
]


class Claim(_Strict):
    claim_id: str
    kind: ClaimKind
    text: str
    bindings: list[str]  # public fact keys (step:, event:, relation:)

    @classmethod
    def make(cls, kind: ClaimKind, text: str, bindings: list[str]) -> Claim:
        bindings = list(dict.fromkeys(bindings))
        body = json.dumps([kind, text, bindings])
        return cls(claim_id=f"{kind}-{hashlib.sha256(body.encode()).hexdigest()[:16]}", kind=kind, text=text, bindings=bindings)


class UnitLanguage(_Strict):
    """Claims for one unit; unit ids match the Stage 4 projection (step id, group-N, event-N)."""

    unit_id: str
    claims: list[Claim] = Field(default_factory=list)


StepRelationship = Literal["before", "during", "at", "after"]


class StepLink(_Strict):
    """Where one observed step sits relative to one event. Half-open: [start, end)."""

    step_id: str
    event_id: str
    relationship: StepRelationship


class Boundary(_Strict):
    kind: Literal["start", "end", "point"]
    at: float


class BetweenLink(_Strict):
    """An event boundary strictly between two consecutive observed steps."""

    previous_step_id: str
    step_id: str
    event_id: str
    boundaries: list[Boundary]
    whole_interval: bool  # the event starts and ends inside the gap


class EpisodeLanguage(_Strict):
    episode_id: str
    time_model: str
    summary: list[Claim] = Field(default_factory=list)
    units: list[UnitLanguage] = Field(default_factory=list)
    step_links: list[StepLink] = Field(default_factory=list)
    between_links: list[BetweenLink] = Field(default_factory=list)

    def claims(self) -> list[Claim]:
        return [*self.summary, *(c for u in self.units for c in u.claims)]


class LanguageLayer(_Strict):
    version: str = LANGUAGE_VERSION
    freeze_seal: str
    episodes: dict[str, EpisodeLanguage]

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(self.model_dump(mode="json"), sort_keys=True).encode()).hexdigest()


# ---------------------------------------------------------------------------- composition


class ComposedClaim(_Strict):
    kind: str  # a ClaimKind, or "description" for the model's sentence
    origin: Literal["model", "deterministic"]
    text: str
    bindings: list[str]


class ComposedSentence(_Strict):
    unit_id: str | None  # None: the episode summary
    text: str
    claims: list[ComposedClaim]


class ComposedEpisode(_Strict):
    """An episode's annotation: the model's accepted sentences (if any) plus the deterministic claims."""

    episode_id: str
    description_set: str | None
    description_status: str | None  # accepted / rejected / skipped / missing; None without a set
    summary: ComposedSentence | None
    units: list[ComposedSentence]
