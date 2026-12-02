# TraceForge: An Interactive Tool for Building and Reviewing Evidence-Grounded Question-Answer Datasets

TraceForge turns process records (simulation logs, event logs, threat reports) into
question-answer datasets whose answers can be checked against the records. A person approves
each step at three review points, and every answer points back to the part of the data it came from.

- **Live demo:** <https://traceforge.live> (mirror: <https://traceforge-development.up.railway.app>).
  Four prepared datasets replay without any model or key.
- **Paper:** submitted to the NAACL 2027 System Demonstrations track.
- **Version:** all results in the paper were made with TraceForge 1.0.0, code fingerprint
  `1.0.0+fd018a01e36c`. To check that your copy matches, run
  `python -c "import traceforge; print(traceforge.code_stamp())"`.

## How it works

1. **Read the data.** A dataset is a folder (a *bundle*) with a `manifest.json` and its tables or
   documents. A built-in reader handles the known datasets. For a new dataset, a language model
   proposes a *reading plan*, and plain code carries it out. By default the model sees only the
   data's shape (field names, types and counts), never its values.
2. **First review point.** A person checks how the data was read and corrects the plan if needed.
3. **Capability report.** Fixed rules decide, episode by episode, which of five question types the
   data can support: *direct*, *predictive*, *counterfactual*, *explanation* and *clarification*.
   Each verdict gives its reason and what data would change it.
4. **Second review point.** A person chooses which supported question types to build.
5. **Freeze and build.** The data after a cut-off time is sealed. Descriptions are written
   (from a template, or by a model that sees only the public part), then questions are built with
   reference answers tied to the source.
6. **Third review point.** An expert judges a sample of questions in a review packet. Question
   types with too many errors are left out.
7. **Package.** The result is written as a `public/` half (questions) and a `private/` half
   (reference answers, held-back data, and who decided what), each checked against its manifest.

## Install

Python 3.11 or later (the paper used 3.14).

```
python -m venv .venv
.venv/Scripts/activate          # on macOS or Linux: source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest
```

The tests take about a minute. Some are skipped because they need datasets that are not in this
repository (SimPhysQA, ChronoCTI).

## Quick start (no model, no key)

This runs the released humanoid robot dataset through every step from the command line. Each
command prints the run's state and what may come next. Copy the run id (`RUN`) and the digests it
prints into the next command. A digest may be shortened to its first 12 characters.

```
python -m traceforge.run --runs runs new bundles/h2-sim-events --by me
python -m traceforge.run --runs runs gate1 RUN approve --by me --digest REVIEW_DIGEST
python -m traceforge.run --runs runs report RUN
python -m traceforge.run --runs runs gate2 RUN approve --by me --report-digest REPORT_DIGEST --acknowledge-all --family direct --family predictive --family counterfactual --family explanation --family clarification
python -m traceforge.run --runs runs freeze RUN --by me
python -m traceforge.run --runs runs describe RUN --provider template --by me
python -m traceforge.run --runs runs language RUN --by me
python -m traceforge.run --runs runs items RUN --by me
python -m traceforge.run --runs runs show-items RUN ITEM_SET --family counterfactual --limit 3
```

Then review a sample and package the result:

```
python -m traceforge.run --runs runs request-review RUN ITEM_SET --route self --by me --per-family 2 --out runs/packet
# open runs/packet/packet.html, fill in runs/packet/form.json (or form.xlsx)
python -m traceforge.run --runs runs gate3 RUN --form runs/packet/form.json --by me --attest
python -m traceforge.run --runs runs package RUN ITEM_SET --by me --out runs/package
python -m traceforge.run --runs runs verify-package runs/package/PACKAGE_ID
```

`--route self` means you decide in place of an expert, and the record says so. With
`--route designated --reviewer EMAIL` the packet goes to an expert instead, with a one-time code
that must come back with the filled form. `package --draft` writes a package before the third
review point, marked as a draft. Run `python -m traceforge.run --help` for every command.

## Using a language model

A model is needed only to read a new dataset (`propose-plan`), to write descriptions
(`describe`), to link facts to report text (`link`), and for the reviewer's worked example
(`worked-example`). Choose it with `--provider`:

| Provider | Key | Note |
|---|---|---|
| `openai` | `OPENAI_API_KEY` | default model `gpt-5.6-sol` |
| `ollama` | `OLLAMA_API_KEY` | Ollama Cloud |
| `local` | none | any OpenAI-compatible server, for example vLLM: `--base-url http://localhost:8000 --model NAME` |
| `claude` | `ANTHROPIC_API_KEY` | needs `pip install -e ".[claude]"` |

Keys are read from the environment or from a `.env` file in the working folder: copy
`.env.example` to `.env` and fill in the keys you have (`--env-file` names another file). The web
app keeps its own settings in `webapp/.env` (see `webapp/.env.example`). To read a dataset of your own, put its files in a folder with a
`manifest.json` that lists them (see the small examples in `tests/fixtures/synth/`), then:

```
python -m traceforge.run --runs runs propose-plan path/to/bundle --provider openai --by me
python -m traceforge.run --runs runs show-plan RUN
```

The run opens at the first review point with the proposed plan, and continues as in the quick start.

## The web app

`webapp/` is the app behind the live demo: a FastAPI backend and a React frontend that drive the
same frozen 1.0.0 code (`webapp/vendor/` holds it as a wheel). Without keys, the four prepared
datasets in `webapp/samples/` replay their recorded readings, and the review points still run for real.

To run it locally you need Node.js 24 and Python 3.14 (the versions in the `Dockerfile`). The npm
commands run in `webapp/frontend/`, where its `package.json` is; there is none at the repository root.

```
cd webapp/frontend
npm ci
npm run build
cd ../backend
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt ../vendor/traceforge-1.0.0-py3-none-any.whl
.venv/Scripts/python -m uvicorn tfapp.main:app --port 8100
```

Then open <http://localhost:8100>. On macOS or Linux, use `.venv/bin/python`. On Windows, if
PowerShell refuses to run `npm` ("running scripts is disabled"), use `npm.cmd` instead. For live
models, copy `webapp/.env.example` to `webapp/.env` and add keys. `webapp/README.md` covers the
app's tests and deploying it with the `Dockerfile`.

## What is in this repository

| Folder | What |
|---|---|
| `src/traceforge/` | The TraceForge library and command line (`python -m traceforge.run`) |
| `tests/` | Tests, with small synthetic datasets in `tests/fixtures/synth/` |
| `bundles/` | The two simulated datasets released with the paper (CC BY 4.0; see `bundles/README.md`) |
| `datasets/` | Their generators: `simglucose-gen/` (type 1 diabetes) and `h2sim-gen/` (Unitree H2 humanoid in MuJoCo) |
| `scripts/` | The reading evaluation (`eval_stage1.py`) and the scripts that build SimPhysQA and ChronoCTI bundles from their own releases |
| `webapp/` | The demo web app and its prepared datasets |
| `docs/research/` | Notes on how the diabetes dataset was built |

SimPhysQA (<https://github.com/chirix33/simphysqa>) and ChronoCTI
(<https://arxiv.org/abs/2401.01883>) are not included in `bundles/`. Small prepared copies used by
the demo are in `webapp/samples/`, each under its own licence (`webapp/samples/samples.json`).

## Licence

The code is released under the MIT licence (`LICENSE`). The two simulated datasets made for the
paper, simulated type 1 diabetes patients and a humanoid robot's event log, are in `bundles/`
under CC BY 4.0, with their generators in `datasets/`; see `bundles/README.md`. Other datasets keep
their own licences.
