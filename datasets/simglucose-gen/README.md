# simglucose bundle generator

Makes `bundles/simglucose-t1d/`: simulated type 1 diabetes days for TraceForge's health domain.
Design and pilot: `docs/research/simglucose-pilot.md`; build note: `docs/research/simglucose-bundle.md`.

simglucose needs old pins (`gym==0.9.4`, `setuptools<81`), so it runs in its own Python 3.11 venv,
in this folder. TraceForge never imports simglucose: the generator only writes files.

```powershell
# one-time: a Python 3.11 venv here (uv shown; any Python 3.11 works)
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

```powershell
.venv/Scripts/python.exe -I generate.py ../../bundles/simglucose-t1d
```

It takes about 9 minutes, 18 s per patient for 3 runs of 2 days each. `--patients 2` gives a quick
check. Every seed is fixed, so a rerun rewrites the same data. `generation-manifest.json` in the
bundle records:

- package versions, seeds and parameters;
- the SHA-256 of every file it wrote.

`DATASHEET.md` is copied into the bundle from this folder.
