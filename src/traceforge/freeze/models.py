"""Stage 3 records: the frozen public/private boundary and the seal on private truth.

Two artifacts come out of a freeze:

* ``FreezePlan`` -- safe for every later stage to read: splits, cutoffs, text
  policy, which episodes each approved family may use, and digests.
* ``PrivateSeal`` -- the keys of every private fact per episode and their
  digests. Only item builders and scoring may read it; anything that feeds an
  LLM must use the public view instead.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from traceforge.capability.contracts import Family
from traceforge.trace.model import Episode

FREEZE_VERSION = "0.1.0"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CutoffRule(StrEnum):
    NONE = "none"  # nothing is held back: the whole episode is public
    DECLARED = "declared"  # the source's own observation cutoff
    MIDDLE_STEP = "middle-step"  # the middle saved step (no cutoff declared)
    ORDER = "order"  # a cut in the time order of an order-only episode


class Cutoff(_Strict):
    rule: CutoffRule
    step_id: str | None = None  # last public step (timed episodes)
    position: float | None = None  # its time, or for ORDER the number of public event groups


class TextPolicy(_Strict):
    source_id: str
    shown: Literal["full", "truncated", "withheld"]
    cut_at: int | None = None  # characters kept when truncated
    reason: str


class EpisodeFreeze(_Strict):
    episode_id: str
    split: str
    split_origin: Literal["source", "assigned"]
    cutoff: Cutoff
    texts: list[TextPolicy] = Field(default_factory=list)
    public_facts: int
    private_facts: int
    public_digest: str
    private_digest: str


class PairFreeze(_Strict):
    base_id: str
    alternative_id: str
    omitted_intervention_id: str
    onset: float
    latest_target: float  # counterfactual targets must be at or before this time
    time_unit: str | None = None


class FamilyFreeze(_Strict):
    family: Family
    episode_ids: list[str]
    dropped: dict[str, str] = Field(default_factory=dict)  # approved at Gate 2, unusable after the cut
    pairs: list[PairFreeze] = Field(default_factory=list)
    mode: str | None = None  # explanation: "controlled" or "pattern"


class FreezeOptions(_Strict):
    seed: int = 0
    # used only for episodes whose source gives no split
    split_ratios: dict[str, float] = Field(default_factory=lambda: {"train": 0.8, "validation": 0.1, "test": 0.1})

    @model_validator(mode="after")
    def _ratios_sum_to_one(self) -> FreezeOptions:
        if not self.split_ratios or any(v <= 0 for v in self.split_ratios.values()):
            raise ValueError("split ratios must be positive")
        if abs(sum(self.split_ratios.values()) - 1.0) > 1e-9:
            raise ValueError("split ratios must sum to 1")
        return self


class FreezePlan(_Strict):
    version: str = FREEZE_VERSION
    dataset_id: str
    source_digest: str
    mapping_digest: str
    report_digest: str
    gate2_digest: str
    options: FreezeOptions
    episodes: list[EpisodeFreeze]
    reserved: dict[str, str]  # alternative run -> its base; wholly private
    families: list[FamilyFreeze]
    seal: str
    usage_notes: list[str]


class SealedEpisode(_Strict):
    episode_id: str
    private_keys: list[str]
    digest: str


class PrivateSeal(_Strict):
    seal: str
    episodes: list[SealedEpisode]


class PublicView(_Strict):
    """Everything about one episode that may be shown to a model or an annotator LLM."""

    episode: Episode  # public facts only; source_ids cleared
    texts: dict[str, str]  # source id -> the part of its text that is public
