"""Plain-text summary of a freeze plan."""

from __future__ import annotations

from collections import Counter

from traceforge.freeze.models import FreezePlan


def render_plan(plan: FreezePlan) -> str:
    eps = plan.episodes
    splits = Counter(f"{e.split} ({e.split_origin})" for e in eps)
    cutoffs = Counter(e.cutoff.rule.value for e in eps)
    texts = Counter(t.shown for e in eps for t in e.texts)
    lines = [
        f"Freeze of {plan.dataset_id} (freeze {plan.version}, seed {plan.options.seed})",
        f"  seal: {plan.seal}",
        f"  {len(eps)} episodes, {len(plan.reserved)} alternative runs sealed whole",
        f"  splits: {dict(splits)}",
        f"  cutoffs: {dict(cutoffs)}",
        f"  public / private facts: {sum(e.public_facts for e in eps)} / {sum(e.private_facts for e in eps)}",
    ]
    if texts:
        lines.append(f"  narrative texts: {dict(texts)}")
    for f in plan.families:
        extra = f", {len(f.pairs)} pairs" if f.pairs else ""
        extra += f", {f.mode} comparisons" if f.mode else ""
        lines.append(f"  {f.family.value:15} {len(f.episode_ids)} episodes{extra}")
        for reason, n in Counter(f.dropped.values()).most_common():
            lines.append(f"      dropped {n}: {reason}")
        if f.pairs:
            horizons = Counter(f"{p.latest_target:g} {p.time_unit or ''}".strip() for p in f.pairs)
            shown = ", ".join(f"{h} ({n} pairs)" for h, n in sorted(horizons.items()))
            lines.append(f"      latest allowed target, per pair: {shown}")
    lines.append("  usage:")
    lines += [f"    - {n}" for n in plan.usage_notes]
    return "\n".join(lines)
