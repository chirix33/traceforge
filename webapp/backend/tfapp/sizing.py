"""What a model-written build would send and cost, worked out before anything is sent.

One reply must hold a sentence for every step of an episode. A long series cannot fit: the reply is
cut off, repaired once, cut off again and rejected, after being paid for twice.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from traceforge.describe import DescribeOptions, build_projection
from traceforge.describe.cost import PRICES
from traceforge.describe.prompt import instructions, record_text, response_schema
from traceforge.freeze import freeze, public_views
from traceforge.run.models import Gate2Decision

from . import config

CHARS_PER_TOKEN = 4
TOKENS_PER_UNIT = 60  # a sentence of up to 140 characters, its unit id and its bindings
OTHER_TOKENS = 1500  # the summary and low-effort reasoning
_kept: dict[str, "Size"] = {}


@dataclass
class Size:
    episodes: int
    longest: int  # steps in the longest episode
    too_long: int  # episodes whose description cannot fit one reply
    usd: float | None  # one request per episode, at recorded prices; None without a price

    def problem(self, cap: float | None, admin: bool = False) -> str | None:
        """Why a build cannot run. Admin lifts the episode limit only: a reply that cannot fit
        would fail anyway, and the cost cap stays."""
        if self.episodes > config.LIVE_EPISODES and not admin:
            return f"This dataset has {self.episodes} episodes; live descriptions are limited to {config.LIVE_EPISODES} here."
        if self.too_long:
            which = "every episode" if self.too_long == self.episodes else f"{self.too_long} of {self.episodes} episodes"
            return f"Too long to describe in one reply: {which}, up to {self.longest:,} steps each."
        if cap is not None and self.usd is not None and self.usd * 2 > cap:
            return f"This could cost up to ${self.usd * 2:.2f}, above the ${cap:.0f} limit for one run."
        return None


def measure(project, model: str) -> Size:
    run = project.run
    key = f"{project.id}:{run.id}:{run.attempt}:{run.report_digest}:{model}"
    if key in _kept:
        return _kept[key]
    pipe = project.pipeline
    if run.state.value == "families_approved":  # not sealed yet: the same cut, worked out without recording it
        result, _ = pipe._reread_result(run, run.mapping_edits)
        dataset = result.dataset
        plan, _ = freeze(dataset, pipe.store.read_artifact(run, "gate2", Gate2Decision), "estimate")
        views = public_views(dataset, plan)
    else:
        dataset, plan, views = pipe._frozen(run)
    options = DescribeOptions(provider="openai", model=model)
    fixed = len(instructions(options)) + len(json.dumps(response_schema()))
    price, usd, longest, too_long = PRICES.get(model), 0.0, 0, 0
    for e in plan.episodes:
        p = build_projection(views[e.episode_id], dataset.vocabulary, options)
        if not p.units:
            continue
        reply = len(p.units) * TOKENS_PER_UNIT + OTHER_TOKENS
        longest = max(longest, len(p.units))
        too_long += reply > options.max_tokens
        if price:
            usd += ((fixed + len(record_text(p))) / CHARS_PER_TOKEN * price["input"] + min(reply, options.max_tokens) * price["output"]) / 1e6
    size = Size(len(plan.episodes), longest, too_long, round(usd, 4) if price else None)
    if len(_kept) > 200:
        _kept.clear()
    _kept[key] = size
    return size
