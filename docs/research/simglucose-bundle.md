# simglucose health bundle: build note

Built on 2026-11-22. It follows the user's decisions of that day and the "Recommended generator
design" in [simglucose-pilot.md](simglucose-pilot.md). This note describes **bundle format 1.1**,
which applies the user's two later decisions (see "Changes in 1.1"). It made no LLM calls and
nothing is committed.

## What was built

| Piece | Where |
|---|---|
| Generator (its own Python 3.11 venv; pinned `requirements.txt`; README) | `datasets/simglucose-gen/generate.py` |
| Datasheet source (copied into the bundle) | `datasets/simglucose-gen/DATASHEET.md` |
| Proposed Stage 1 context text | `datasets/simglucose-gen/stage1-context.txt` |
| Bundle (42 MB; `bundles/` is gitignored) | `bundles/simglucose-t1d/` |
| Gold adapter (registered as `simglucose`) | `src/traceforge/adapters/simglucose.py` |
| Hand-written reading plan | `tests/fixtures/plans/simglucose-t1d.json` |
| Tests | `tests/test_simglucose_adapter.py` (5); the bundle was added to `test_plan_reader.py`'s golden test and to `test_capability.py`'s real-bundle verdicts; `test_agent_tools.py` gained the time-tool test |
| Check outputs | `runs/simglucose-pilot/results/full-bundle-check-v1.1.log`, `full-bundle-check.json`, `capability-report.txt` / `.json`, `full-bundle-items.json`, `leak-check.json` |

To regenerate, run `.venv/Scripts/python.exe -I generate.py ../../bundles/simglucose-t1d` from
`datasets/simglucose-gen/`. It takes 529 s. A fresh 2-patient rerun reproduced the bundle's
records and variants byte for byte. `generation-manifest.json` holds the versions, seeds,
parameters and the SHA-256 of every file.

## Changes in 1.1 (the user's decisions of 2026-11-22)

1. **Meals and doses are a declared plan.**
   - **Base-run dosing:**
     - a constant basal rate, as simglucose's BBController sets it;
     - with each meal, a **carb-only** bolus: grams ÷ carb ratio, with no CGM correction term.
   - The generator asserts, for every bolus, that the dose equals its meal's grams ÷ CR.
   - Bolus timing is unchanged: the bolus starts one sensor interval (3 min) after its meal and
     is given over 3 min. The datasheet states this.
   - **Roles:** meals are now scheduled interventions, like boluses. The basal rate stays a
     scheduled control.
   - **Variants:** both kinds are declared.
     - `no-meal`: the day-2 lunch omitted, its bolus kept;
     - `no-bolus`: the day-2 lunch bolus omitted, the meal kept.
     - That makes 60 alternatives for 30 base runs. TraceForge now reads all 90 runs.
   - The below-40 mg/dL flag stays. The datasheet explains why such lows are unrealistic: the
     model has no glucagon or counter-regulation.
2. **Time-tool gap fixed** (`src/traceforge/ingest/agent_tools.py`, now `stage1-tools/1.1`).
   - In the shapes tier, `time` shows first and last values and the typical gap only when the
     values never decrease within any list, i.e. when they look like a time axis.
   - Otherwise it says the values are not a time axis and shows no values, ranges or gaps.
   - The samples and local tiers are unchanged, as are the agent's prompt and the other tools.
   - New test: `test_time_tool_shows_ranges_only_for_a_time_axis_in_shapes`. The existing
     `test_shapes_tier_shows_no_values_text_or_documents` still passes.
   - The 48 finished Stage 1 runs predate the fix (`tools_version` 1.0 in their receipts).

## Sizes

- **Patients:** 30 (10 adolescents, 10 adults, 10 children), 2 days each.
- **Runs:** 90 (30 `base`, 30 `no-meal`, 30 `no-bolus`). TraceForge reads all of them: 30 hosted
  episodes and 60 alternatives held as private evidence.
- **Readings:** 86,490 time steps and 259,470 timed observations. That is 961 readings per run
  (every 3 minutes, 0–2880 min) × 3 series: sensor, interstitial and plasma glucose.
  - There are also 450 static patient attributes.
  - Each run has 701 readings in the observed window and 260 after it.
- **Events:** 1,110 in all.
  - 510 meals;
  - 510 boluses;
  - 90 basal settings.
- **Outcomes:** 1,620 (9 per day per run).
- **Variants declared:** 60.

**Day 2 outcomes** (export):

| Run kind | Mean time in range | Lowest glucose (mg/dL) | Highest glucose (mg/dL) |
|---|---|---|---|
| base | 88.1 % | 45.7 | 261.3 |
| no-meal | 75.3 % | 10.3 | 252.1 |
| no-bolus | 64.2 % | 48.5 | 333.8 |

**Flags (adapter warnings):**
- `severe-low` on 15 runs, all of them `no-meal` runs, where a bolus is given with no food and there
  is no glucagon to resist.
- `sensor-limit` on 27 runs: readings at the 39 mg/dL floor.

## Results

**Hand plan against the adapter** (the `eval_stage1.py ceiling` comparison, on the full bundle):
- episodes 90/90 aligned;
- every episode field 90/90 (time model, unit, split, cutoff, variant_of, documents);
- steps, observations, events (core and full), outcomes and entities: precision = recall = 1.0;
- observation pointers 259,920/259,920 the same;
- 0 errors, 5/5 verdicts with the same eligible sets;
- the plan reads in 12.2 s and leaves no field unread.

**Capability report:** all five families are supported on all 30 hosted episodes, with no caveats,
and the 60 alternatives are held as private evidence.

| Family | Verdict | Why |
|---|---|---|
| Direct | supported | Every fact points into its run record (JSON pointer) and is the generator's own output |
| Predictive | supported | Time-ordered steps; the source declares its cutoff (day 2, 11:00), and readings and day-2 outcomes after it are sealed |
| Counterfactual | supported | Each base has two replayed alternatives, each omitting one scheduled intervention after the cutoff (the lunch, or its bolus), with readings identical up to it |
| Explanation | supported | Those matched pairs are controlled, one-factor comparisons |
| Clarification | supported | Glucose changes over time, so a question can withhold which time it means |

**Freeze and items:**
- The freeze kept all 30 episodes in every family and dropped none.
- With the default of one item per family per episode, the item builder made 30 items per family,
  with no skips. The counterfactual item uses the first pair, `no-bolus`, which sorts first.
- With 3 items per episode it made 60 counterfactual items: 30 for the omitted bolus and 30 for
  the omitted meal.
- Example: "If the declared intervention meal (carbohydrate eaten) of adolescent#001 (meal-d2-lunch)
  (starting at 2166 min) were omitted, with every other condition and setting unchanged, what
  would the interstitial_glucose of adolescent#001 be at 2880 min?"

**Leak check** (`leak-check.json`): the 30 public views were compared with what is sealed.
- **Shown after the cutoff:** 0 steps, 0 observations and 0 outcomes past minute 2100.
  - The 270 outcomes in the views are day 1's. They are recorded at minute 1440, before the cutoff.
- **Events reaching past the cutoff:** 150. All are scheduled parts of the declared plan:
  - 30 basal settings;
  - 60 meals (day-2 lunch and dinner);
  - 60 boluses.
- **Sealed:** 7,800 steps, 23,400 observations and 270 outcomes (day 2).
- **The public plan carries nothing beyond itself:** all 180 base-run boluses equal their meal's
  grams ÷ carb ratio, so no dose reflects a reading.
- **What it does reveal:** that each day-2 meal happens as planned. That is the declared plan,
  not an observation.

**Egress:** in the shapes tier no glucose value appears in any tool's output, `time` included
(`test_shapes_tier_hides_glucose_values`).

**Tests:** the full suite passes, 350 tests. Eight of them are this work's:
- the 5 in `test_simglucose_adapter.py`;
- the bundle's cases in the golden hand-plan test and the real-bundle verdict test;
- the time-tool test.

## Judgement calls that still stand

1. **The layout is not the 7 flat CSV tables, because a reading plan cannot read them.** The plan
   language:
   - reads one records table, with one-to-one joins only;
   - gives each list item one observation id;
   - declares an alternative as one record;
   - reads CSV numbers as strings.

   So TraceForge reads one JSONL record per run, joined to a patients table, plus a variants
   table, with readings as a long time/series/value/unit list. The 7 flat CSV tables are in
   `export/`, for people and for Part B.
2. **True glucose is visible inside the observed window and private after it.**
   - There is no per-file "private" flag in TraceForge. Privacy comes from:
     - the freeze, which seals every fact after the cutoff, as with SimPhysQA's `references`;
     - the egress tier.
   - The item builder picks question series from the public view, and `description_focus`
     names `interstitial_glucose`.
3. **Outcomes are provenance gold.** They are computed by the generator's stated rule.
4. **Meal times snap to the 3-minute grid.** Sizes are 45/70/80 g per 70 kg × body weight/70 ×
   U(0.85, 1.15).
5. **No answer tolerances are declared**, so items carry the "undeclared tolerance" note. A
   tolerance in mg/dL is a decision for the paper.
6. **`stage1-context.txt` now says each run "follows a plan fixed before it starts".** That is true,
   and a data owner would say it, but it hints that meals and boluses are scheduled. If the
   context condition should not hint at that, drop that sentence.

## Wiring into the Stage 1 evaluation (not done, as asked)

1. `scripts/eval_stage1.py`: append `"simglucose-t1d"` to `BUNDLES`, and add
   `"simglucose-t1d": "simglucose-context.txt"` to `CONTEXTS`.
2. Copy `datasets/simglucose-gen/stage1-context.txt` to
   `runs/stage1-experiments/contexts/simglucose-context.txt`.
3. After `ceiling` is re-run, `ceiling.json` gains the simglucose row: 5/5, 90/90 episodes.
