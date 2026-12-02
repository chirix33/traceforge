"""What the Gate 3 "questions built" section shows about the seal: an example of each question type
with its sealed reference answer, and one real public fact and one real sealed fact.

What the frozen core counts (``traceforge.freeze``): an episode that hosts predictive or
counterfactual questions gets a cutoff; its facts after the cut are held back, the rest is its
public view. Every other episode has no cut and is wholly public. An alternative run (a re-run) is
sealed whole, but the plan's ``private_facts`` counts only the held-back part of hosted episodes, so
the "sealed" number does not include the re-runs. Only predictive and counterfactual answers must be
sealed facts; direct and clarification answers are public facts by design, and explanation items
show their comparison on purpose. Read-only; cached per item set.
"""

from __future__ import annotations

import re
import threading
from typing import Any

from traceforge.freeze import PrivateSeal
from traceforge.freeze.boundary import fact_index
from traceforge.trace.model import Event, Observation, Outcome, Relation, Step
from traceforge.trace.timeline import step_positions, time_unit

from .evidence import _label

ANSWER = 1500  # characters of a reference answer sent to the page
_HASH = re.compile(r"[0-9a-f]{16,}")  # the core's rule: an internal hash id is shown by number
_lock = threading.Lock()
_cache: dict[str, dict[str, Any]] = {}


def _names(plan) -> dict[str, str]:
    """Episodes by their own id, or by number when the id is an internal hash (the review cards' rule;
    numbered here in the frozen plan's order, since no review packet exists yet)."""
    out, n = {}, 0
    for e in plan.episodes:
        if _HASH.search(e.episode_id):
            n += 1
            out[e.episode_id] = f"episode {n}"
        else:
            out[e.episode_id] = e.episode_id
    return out


def _name(names: dict[str, str], eid: str) -> str:
    return names.get(eid, "an episode" if _HASH.search(eid) else eid)


def _fact(dataset, names, ref, reserved: dict[str, str]) -> dict[str, Any] | None:
    ep = next((e for e in dataset.episodes if e.id == ref.episode_id), None)
    f = fact_index(ep).get(ref.key) if ep else None
    if f is None:
        return None
    label = f"time point {f.id}" if isinstance(f, Step) else _label(f) if isinstance(f, (Observation, Event, Relation, Outcome)) else ref.key
    step = getattr(f, "step_id", None)
    pos = step_positions(ep).get(step) if step else None
    if pos is not None:
        label += f", at {pos:g}" + (f" {time_unit(ep)}" if time_unit(ep) else "")
    base = reserved.get(ref.episode_id)
    where = f"the re-run of {_name(names, base)}" if base else _name(names, ref.episode_id)
    return {"label": label, "episode": where, "key": ref.key, "episode_id": ref.episode_id}


def _pair(its, dataset, views, sealed, names, plan) -> dict[str, Any] | None:
    """One real public fact and one real sealed fact, from a predictive (else counterfactual) question:
    its first answer fact, beside the public reading of the same quantity at the last shown time
    (for an event answer, the last event shown before the cut).
    An answer with no fact (an order-only next-event set) falls back to the seal: a held-back event
    of the question's episode, beside the last event shown before the cut."""
    from traceforge.items.models import FactRef

    for fam in ("predictive", "counterfactual"):
        for it in (i for i in its.items if i.family.value == fam):
            host = it.episode_id
            view = views[host].episode
            if it.private.answer_facts:
                hidden = it.private.answer_facts[0]
                ep = next((e for e in dataset.episodes if e.id == hidden.episode_id), None)
                f = fact_index(ep).get(hidden.key) if ep else None
                shown = None
                if isinstance(f, Observation):
                    pos = step_positions(view)
                    same = [o for o in view.observations if o.entity_id == f.entity_id and o.quantity == f.quantity and o.step_id in pos]
                    if same:
                        shown = FactRef(episode_id=host, key=f"observation:{max(same, key=lambda o: pos[o.step_id]).id}")
                if shown is None:
                    shown = next((b for b in it.public.bindings if not b.key.startswith("step:") and b.key not in sealed.get(b.episode_id, set())), None)
                if shown is None and view.events:  # an event answer: the last event shown before the cut
                    shown = FactRef(episode_id=host, key=f"event:{view.events[-1].id}")
            else:
                keys = sorted(k for k in sealed.get(host, set()) if k.startswith("event:"))
                if not keys or not view.events:
                    continue
                hidden = FactRef(episode_id=host, key=keys[0])
                shown = FactRef(episode_id=host, key=f"event:{view.events[-1].id}")
            pub = _fact(dataset, names, shown, plan.reserved) if shown else None
            sec = _fact(dataset, names, hidden, plan.reserved)
            if pub and sec:
                return {"family": fam, "public": pub, "sealed": sec}
    return None


def view(project, iid: str, its) -> dict[str, Any]:
    run = project.run
    key = f"{project.id}:{run.id}:{iid}"
    with _lock:
        hit = _cache.get(key)
    if hit is not None:
        return hit
    pipe = project.pipeline
    dataset, plan, views = pipe._frozen(run)  # read-only: re-reads the data and verifies the seal
    seal = pipe.store.read_artifact(run, "sealed", PrivateSeal)
    sealed = {s.episode_id: set(s.private_keys) for s in seal.episodes}
    names = _names(plan)
    examples: dict[str, dict[str, Any]] = {}
    for it in its.items:
        if it.family.value not in examples:
            text = it.private.answer_text or ""
            examples[it.family.value] = {
                "question": it.public.question[:1600], "rule": it.public.answer_spec.rule[:400],
                "episode": _name(names, it.episode_id), "answer": text[:ANSWER], "answer_cut": len(text) > ANSWER,
            }
    facts = _pair(its, dataset, views, sealed, names, plan)
    out = {
        "examples": examples, "facts": facts,
        "cut_episodes": sum(1 for e in plan.episodes if e.cutoff.rule.value != "none"), "reruns": len(plan.reserved),
    }
    with _lock:
        if len(_cache) > 40:
            _cache.clear()
        _cache[key] = out
    return out
