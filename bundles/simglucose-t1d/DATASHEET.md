# simglucose-t1d: datasheet

Simulated days of people with type 1 diabetes, made for TraceForge's health/clinical evaluation
domain. Every value comes from a simulator, so the true state behind each sensor reading is
known exactly. **No real patient data is included.**

The bundle was made by `datasets/simglucose-gen/generate.py` (format `simglucose-bundle/1.1`).
`generation-manifest.json` holds the versions, seeds, parameters and file hashes needed to make
it again.

## What is simulated

- **Simulator.** [simglucose](https://github.com/jxx123/simglucose) 0.2.11 (MIT, Copyright (c) 2017 Jinyu Xie).
- **Patients.** All 30 of its virtual patients: 10 adolescents, 10 adults and 10 children.
- **Time span.** 2 days each, from 2026-01-01 00:00.
- **Devices.** A Dexcom-model continuous glucose monitor (CGM), reading every 3 minutes, and an
  Insulet-model insulin pump.
- **A plan declared in advance** fixes each run's meals and insulin. This is the experiment's
  design, as SimPhysQA's scheduled pushes are.
  - **Meals.** Three a day, at times drawn by seed on the 3-minute grid: breakfast 07:00–08:00,
    lunch 12:00–13:00, dinner 18:00–19:30. Sizes are scaled by body weight: 45 / 70 / 80 g of
    carbohydrate per 70 kg, times a seeded factor between 0.85 and 1.15.
  - **Basal insulin.** A constant rate, set as simglucose's basal-bolus controller sets it
    (`u2ss × body weight / 6000` U/min).
  - **Boluses.** One per meal, sized **from the carbohydrate alone**: meal grams ÷ the patient's carb
    ratio (`Quest.csv`). This is simglucose's basal-bolus rule *without* its correction term, so
    **no dose depends on a glucose reading**. Every dose follows from the meal plan.
- **Three runs per patient**, all with the same sensor-noise seed:
  - `base`: the plan as declared;
  - `no-meal`: the base run's insulin replayed exactly, with the day-2 lunch left out (its bolus
    is kept);
  - `no-bolus`: the base run's insulin replayed exactly, with the day-2 lunch bolus left out (the
    meal is kept).
- **What a replay guarantees.** Each alternative agrees with its base on every reading up to the
  omitted event. The noise draws line up one for one, so the only difference afterwards comes from
  the omitted event. **Both kinds are declared as variants**: 60 alternatives for 30 base runs.

## Files

TraceForge reads `manifest.json`:

| Table | File | Content |
|---|---|---|
| `runs` | `runs.jsonl` | One record per run (90). Each holds: `readings` (the observed window, up to day 2 at 11:00) and `readings_after_cutoff` (the rest), both long lists of time, series, value and unit, covering sensor glucose, interstitial glucose and plasma glucose every 3 minutes; `basal`; `meals`; `boluses`; per-day `outcomes`; and the generator's `flags`. |
| `patients` | `patients.jsonl` | One row per patient, joined to runs by `patient_id`: age, body weight, carb ratio, correction factor (unused by the plan's dosing), total daily insulin. |
| `variants` | `variants.jsonl` | Each alternative run: its base run, and the meal or bolus it leaves out. |

`export/` holds the same 90 runs as flat CSV tables, for people and for Part B training, with
**per-minute** glucose truth. TraceForge does not read these files.

| File | Content |
|---|---|
| `patients.csv` | One row per patient |
| `runs.csv` | All 90 runs |
| `cgm.csv` | Sensor readings, with a `clipped` flag |
| `events.csv` | Meals and boluses |
| `glucose_truth.csv` | Interstitial and plasma glucose every minute |
| `outcomes.csv` | Per-day outcomes |
| `variants.csv` | Both omission kinds |

## The three glucose series

- **`sensor_glucose`** is what the CGM reports: interstitial glucose plus simglucose's sensor
  noise model. It is clipped to the sensor's range of 39–600 mg/dL.
- **`interstitial_glucose`** is the simulator's true glucose under the skin, which is what the
  sensor measures. It is **the private ground truth for prediction** after the observed window.
  simglucose's own output calls it `BG`.
- **`plasma_glucose`** is the simulator's true blood plasma glucose. It leads interstitial glucose
  by several minutes; in the pilot the peaks were 16 min apart, and the two series differed by up
  to 22 mg/dL.

## What is public and what is private in TraceForge

- **The observed window** ends on day 2 at 11:00 (minute 2100). It is the run's declared cutoff,
  given by the split of `readings` from `readings_after_cutoff`.
- **After the cutoff, every reading and every outcome is private.** TraceForge's freeze seals them;
  the source file is not marked in any way, exactly as with SimPhysQA's `references`.
- **The declared plan stays public, including its future part:** the meals, the boluses and the basal
  rate are scheduled interventions and controls, known in advance. This is what lets a question
  say "if the day-2 lunch, or its bolus, were left out".
- **Why the public plan does not leak:** doses are sized from carbohydrate only, so the future plan
  carries nothing beyond the plan itself. A dose never reflects a reading that has not been
  observed yet.
- **Egress tiers:** in the `shapes` tier the ingestion agent sees no glucose value (agent tools
  `stage1-tools/1.1`). The `samples` tier shows cut examples, as it does for every dataset.

## Outcomes (the stated rule)

These are computed per day from **per-minute interstitial glucose**:
- time in range (70–180 mg/dL, inclusive), as a percentage;
- minutes below 70 and below 54;
- minutes above 180 and above 250;
- hypoglycaemia episodes, counted as 15 consecutive minutes below 70;
- mean, minimum and maximum.

They are the generator's own output (provenance gold), recorded at the end of each day. They are
not simglucose's `LBGI`, `HBGI` or `Risk` columns, which have open correctness issues upstream
(#63, #38).

## Caveats to state wherever this data is used

1. **simglucose is a reimplementation, not the FDA-accepted simulator.**
   - It is a one-person Python implementation of the 2008 UVA/Padova type 1 diabetes model.
   - What the FDA accepted (Kovatchev et al. 2009, doi:10.1177/193229680900300106) is the
     UVA/Padova system itself, as a substitute for animal trials in preclinical testing of
     closed-loop control. That is not "approval".
   - The accepted system had 300 virtual subjects; simglucose ships 30.
   - No published validation of simglucose against the official simulator was found.
2. **The model has no glucagon and no counter-regulation, so its deep lows are unrealistic.**
   - In a real body, falling glucose triggers glucagon and other hormones that push it back up.
     The model has none of this.
   - So when insulin meets no food, as in a `no-meal` run where the lunch bolus is still given,
     its glucose keeps falling to values (some near 10 mg/dL) that a real person would rarely
     reach without this defence failing.
   - Runs below 40 mg/dL are flagged in `flags`; TraceForge's adapter reports each one as a
     `severe-low` warning.
   - Treat answers about those lows as statements about the model, not about people.
3. **The bolus timing is a convention of the plan.** Each bolus starts one sensor interval (3 minutes)
   after its meal and is delivered over 3 minutes, as simglucose's controller times it: the
   controller learns of a meal only after the interval in which the meal was announced. This is not
   physiology.
4. **The patient eats at a fixed 5 g of carbohydrate per minute** (simglucose's eating rate). A meal's
   `t_end_min` is when eating finished.
5. **The dosing is deliberately simple:** carbohydrate-only boluses, no correction doses, no
   closed-loop control. Highs therefore go uncorrected.
6. **Some sensor readings may sit at the sensor's limit** (39 or 600 mg/dL). They have
   `clipped: true` and are counted in the run's `flags` (adapter warning `sensor-limit`).
7. **The scope is narrow:**
   - type 1 diabetes only;
   - meals are carbohydrate amounts only;
   - no exercise, illness or stress;
   - all three CGM models in simglucose share one noise model, so only Dexcom was used.
8. **"Ground truth" means the simulator's truth, not human physiology.** No clinical claim is made,
   and nothing here is medical advice.

## Licence

- **simglucose** is MIT-licensed.
- **The generated data and this datasheet** are released with TraceForge.
- **The parameter sets** (the 30 virtual patients and `Quest.csv`) are those distributed with
  simglucose. Their original source is not documented upstream.
