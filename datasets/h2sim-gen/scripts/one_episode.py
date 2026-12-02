"""Run one episode and print its event log (a quick look while developing)."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from h2sim.episode import EpisodeSpec, Job, run_episode
from h2sim.scene import Prop

cup = Prop("cup", "cylinder", (0.03, 0.045), 0.15, 0.36, -0.08)
block = Prop("block", "box", (0.025, 0.025), 0.10, 0.37, 0.07)
specs = {
    "single": EpisodeSpec("r1", "s1", 7, (cup,), (Job("right", "cup", "right_bin"),)),
    "both": EpisodeSpec("r2", "s2", 8, (cup, block), (Job("right", "cup", "right_bin"), Job("left", "block", "left_bin", delay=0.4))),
    "weak_push": EpisodeSpec("r3", "s3", 9, (cup,), (Job("right", "cup", "right_bin"),), grip="weak", push=("right", 3.0)),
}
for name in sys.argv[1:] or specs:
    t = time.time()
    log = run_episode(specs[name])
    print(f"== {name}: {log.result}, in target {log.in_target}, placed {log.placed}, {log.duration} s sim, {time.time()-t:.1f} s wall, "
          f"{len(log.events)} events, {len(log.readings)} readings")
    for e in log.events:
        print(f"   {e.start:6.3f} - {e.end if e.end is not None else '?':>6}  {e.type:14s} {e.actor:10s} {e.obj or ''} {'[scheduled]' if e.scheduled else ''}")
