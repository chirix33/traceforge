# Datasets released with TraceForge

Two simulated datasets generated for the TraceForge paper. Both are released under the
**Creative Commons Attribution 4.0 International licence (CC BY 4.0)**:
<https://creativecommons.org/licenses/by/4.0/>. TraceForge's code is MIT-licensed
(see `../LICENSE`); the CC BY 4.0 licence covers the data files in the two folders below.

| Folder | What | Size | Generator |
|---|---|---|---|
| `simglucose-t1d/` | Simulated type 1 diabetes: 30 virtual patients over two days, each run once as planned and re-run once without lunch and once without its insulin dose (90 runs) | 42 MB | `../datasets/simglucose-gen/` |
| `h2-sim-events/` | Event log of a simulated Unitree H2 humanoid doing pick-and-place in MuJoCo: 120 scenarios, 45 of them re-run without a push on the wrist (165 runs) | 3.2 MB | `../datasets/h2sim-gen/` |

The files in both folders are exactly those used in the paper's evaluation (TraceForge 1.0.0).
They are left unchanged so that their recorded fingerprints still match; for that reason the
licence is stated here rather than inside the folders. The sentence "released with TraceForge"
in `simglucose-t1d/DATASHEET.md` means this CC BY 4.0 release.

Other bundles that may sit in this folder locally (SimPhysQA, ChronoCTI) are not part of this
release and are kept out of the repository.

## Attribution and third-party notices

- **simglucose-t1d** was generated with simglucose 0.2.11 (MIT licence, copyright 2017 Jinyu Xie),
  an open reimplementation of the UVA/Padova type 1 diabetes simulator. It is not the simulator
  accepted by the US Food and Drug Administration. The 30 virtual patients' parameter sets are
  those distributed with simglucose; their original source is not documented upstream. The data
  is simulated and contains no patient records. Nothing in it is medical advice.
- **h2-sim-events** contains only logs (events and object positions). The generator loads Unitree's
  H2 model from `unitree_mujoco` (BSD 3-Clause licence, Unitree Robotics), kept with its licence
  under `../datasets/h2sim-gen/vendor/unitree_mujoco/`. No model files are in the dataset.

## Reproducing them

Each generator is seeded, so a rerun writes the same data. See each generator's README for setup.
`generation-manifest.json` in each folder records the versions, seeds and parameters, and the
SHA-256 of every file written.
