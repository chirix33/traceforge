"""Stage 7 records: what a package holds, and how the run remembers it.

A package is one item set, written as two halves that are shared separately
(SimPhysQA's release keeps public inputs and private references apart the same
way)::

    <package id>/public/manifest.json            sha256 of every public file
    <package id>/public/datasheet.md             for people: what this is, how it was made, its limits
    <package id>/public/receipts.json            how every stage was run and decided (no identities)
    <package id>/public/capability-report.json   the evidence check approved at Gate 2
    <package id>/public/<split>/items.jsonl      questions and how to answer them; no answers
    <package id>/public/<split>/episodes.jsonl   each episode the items use: public view, text, annotation
    <package id>/private/manifest.json           sha256 of every private file and of the public manifest
    <package id>/private/receipts.json           who decided, the reviewer's notes and judgments
    <package id>/private/<split>/references.jsonl  reference answers, what they rest on, item quality
    <package id>/private/<split>/held_back.jsonl   what each episode's cutoff held back, and public facts'
                                                   evidence pointers into cut or withheld text
    <package id>/private/<split>/alternatives.jsonl  matched alternatives counterfactual answers come from

Joining an episode's public view with its held-back record gives every fact of
the episode. Files carry no time stamp and no package id, so the same run state
always gives the same bytes; the package id is a digest of those bytes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

# 0.2.0: evidence links in the receipts and datasheet; pointers into hidden text moved to the private half
# 0.3.0: the package id is a digest of the package's content and its identity file (public/identity.json:
# data, mapping, report, freeze, items and the Gate 3 decision's content), not of the receipts and datasheet,
# which also carry the run id and decision times: the same content made by another run gets the same id
PACKAGE_VERSION = "traceforge-package/0.3.0"
EARLIER_PACKAGE_VERSIONS = ("traceforge-package/0.2.0",)
# G4: a package made before Gate 3 decides carries this in every record and in its datasheet.
DRAFT_MARK = "DRAFT - not reviewed at Gate 3; not for release"
FINAL_MARK = "final"

Status = Literal["final", "draft"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PackageRecord(_Strict):
    """A package of the current attempt, as the run tracks it."""

    item_set: str
    item_set_digest: str
    status: Status
    review_id: str | None  # the Gate 3 review whose decision it follows; None for a draft
    public_manifest: str  # sha256 of public/manifest.json
    private_manifest: str  # sha256 of private/manifest.json
    items: int


@dataclass(frozen=True)
class Package:
    """A built package: every file's bytes by its path inside the package folder."""

    package_id: str
    status: Status
    files: dict[str, bytes]
    families: dict[str, int]  # packaged family -> items
    left_out: dict[str, str]  # family -> why it is not in the package
    splits: dict[str, dict[str, int]]  # split -> items, episodes

    @property
    def items(self) -> int:
        return sum(self.families.values())
