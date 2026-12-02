"""Timestamped episodes (event logs with clock times): a clock of seconds since the first
timestamp, event-time questions, and "which events begin next" from the recorded times."""

from datetime import UTC, datetime, timedelta, timezone

from test_items import build, of
from traceforge.capability import Family, Status, build_report
from traceforge.freeze import PublicView
from traceforge.items import ItemOptions
from traceforge.language import build_language
from traceforge.trace import Entity, Episode, Event, Step, TimeModel, TraceDataset
from traceforge.trace.timeline import TIMESTAMP_UNIT, step_positions, step_time, time_unit

T0 = datetime(2026, 11, 22, 9, 0, 0, tzinfo=UTC)

# (event, type, start s, end s): one pick-and-place, the head turning while the arm lifts
LOG = [
    ("reach", "reach", 0.0, 1.3),
    ("close", "hand_close", 1.3, 1.6),
    ("lift", "lift", 1.6, 2.4),
    ("look", "head_turn", 1.8, 2.6),
    ("move", "transport", 2.4, 3.9),
    ("open", "hand_open", 3.9, 4.2),
    ("retreat", "retreat", 4.2, 5.0),
]


def event_log(eid="ep", start=T0, log=LOG, cutoff=None) -> Episode:
    times = sorted({t for _, _, s, e in log for t in (s, e)})
    steps = [Step(id=f"s{t:g}", index=i, timestamp=start + timedelta(seconds=t)) for i, t in enumerate(times)]
    events = [Event(id=ev, type=typ, entity_ids=["arm"], step_id=f"s{s:g}", end_step_id=f"s{e:g}") for ev, typ, s, e in log]
    return Episode(id=eid, time_model=TimeModel.TIMESTAMPED, split="test", entities=[Entity(id="arm", kind="robot_part")],
                   steps=steps, events=events, declared_cutoff_step_id=cutoff)


def dataset(*episodes) -> TraceDataset:
    return TraceDataset(dataset_id="log", domain="test", adapter="none", episodes=list(episodes))


def test_a_timestamped_episode_reads_as_seconds_since_its_first_timestamp():
    ep = event_log(start=datetime(2030, 1, 1, 12, 0, tzinfo=timezone(timedelta(hours=5))))
    pos = step_positions(ep)
    assert pos["s0"] == 0.0 and pos["s1.3"] == 1.3 and pos["s5"] == 5.0
    assert time_unit(ep) == TIMESTAMP_UNIT == "s" and step_time(ep, ep.steps[1]) == 1.3
    # the date it was recorded does not matter, only the times within the episode
    assert step_positions(event_log(start=T0)) == pos


def test_other_time_models_keep_their_clock():
    ep = event_log().model_copy(update={"time_model": TimeModel.ORDINAL})
    assert step_positions(ep)["s0"] == T0.timestamp() and time_unit(ep) is None and step_time(ep, ep.steps[0]) is None


def test_event_language_states_seconds_not_clock_stamps():
    lang = build_language(PublicView(episode=event_log(), texts={}), {})
    text = " ".join(c.text for c in lang.claims())
    assert "during [0, 1.3) s" in text and "2026-11-22" not in text


def test_the_capability_report_counts_events_after_the_cutoff_as_future():
    report = build_report(dataset(event_log()))
    predictive = next(v for v in report.families if v.family is Family.PREDICTIVE)
    assert predictive.status is not Status.UNSUPPORTED


def test_event_times_are_asked_in_seconds_from_the_first_recorded_time():
    families = {Family.DIRECT, Family.PREDICTIVE}  # predictive makes the freeze cut at 2.4 s
    items, _ = build(dataset(event_log(cutoff="s2.4")), families=families, options=ItemOptions(max_per_episode=20))
    times = {i.private.answer: i.public.question for i in of(items, Family.DIRECT, "event-time-readout")}
    assert times[1.3] == "At what time does the recorded hand_close start (in s, counted from the first recorded time)?"
    assert set(times) == {0.0, 1.3, 1.6}  # only events over by the cutoff are public; the head turn runs past it


def test_which_events_begin_next_comes_from_the_recorded_times():
    items, _ = build(dataset(event_log(cutoff="s2.4")), families={Family.PREDICTIVE})
    (item,) = of(items, Family.PREDICTIVE, "next-events-timed")
    assert item.public.question == "The record is observed up to 2.4 s. Which event type or types begin next after that time? Give the set of event types."
    # transport starts at the cutoff and the head turn is still under way: neither begins after it
    assert item.private.answer == ["hand_open"] and item.private.answer_text == "Next: hand_open, beginning at 3.9 s."
    assert item.quality.notes == ["2 events under way at the cutoff are not in the answer"]
    assert [f.key for f in item.private.answer_facts] == ["event:open"]


def test_events_starting_together_are_one_answer():
    log = [("a", "reach", 0.0, 1.0), ("b", "look", 2.0, 3.0), ("c", "grip", 2.0, 2.5), ("d", "lift", 4.0, 5.0)]
    items, _ = build(dataset(event_log(log=log, cutoff="s1")), families={Family.PREDICTIVE})
    (item,) = of(items, Family.PREDICTIVE, "next-events-timed")
    assert item.private.answer == ["grip", "look"] and not item.quality.notes
