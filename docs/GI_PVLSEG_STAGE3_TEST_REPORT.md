# GI-PVLSeg Stage 3 CPU Test Report

## Environment

- Worktree: `F:\Codex\worktrees\dd15\GI-PVLSeg`
- Stage 2 start point: `0839e7b4f862716c6befdace1d17f2ce99977003`
- Interpreter: `/home/dingning/miniconda3/envs/medclipseg/bin/python`
- Python: 3.10.20
- CUDA: disabled with `CUDA_VISIBLE_DEVICES=""`
- Inputs: deterministic CPU synthetic tensors only
- Real UniMedCLIP, checkpoints, BUSI, blocked text, and GPU: not used

## Commands and result

```bash
python -m py_compile <all Stage 3 Python files and tests>
python -m unittest discover -s tests -p "test_*.py" -v
```

Final result after adding the runtime file-access audit:

```text
Stage 1 + Stage 2 + Stage 3: 104 tests
OK
```

## Observed contracts

Tiny stochastic forward:

```text
K=1: [2, 1, 8, 8]
K=2: [2, 2, 8, 8]
```

Geometry shape test:

```text
mass/or scalar geometry: [2, 3, 4]
center_xy:               [2, 3, 4, 2]
covariance:              [2, 3, 4, 2, 2]
orientation_vec:         [2, 3, 4, 2]
valid:                   [2, 3, 4]
dtype:                   float32
```

## Quantitative DOPC properties

Canonical two-sample synthetic case:

```text
loss_dopc_total          0.010526342317461967
loss_center_band        0.0
loss_extent_band        0.0
loss_orientation        0.0
loss_geometry_variance  0.0016252397326752543
loss_presence           0.0
loss_far_background     0.020240064710378647
```

Property comparisons:

```text
identical-sample geometry variance  9.671480505346608e-09
sample-axis permutation max error   5.4569682106375694e-12
in-band center loss                 0.0
shifted center loss                 0.20329618453979492
correct orientation loss            0.0
wrong 90-degree orientation loss    0.028046270832419395
circular orientation loss           0.0
circular orientation gate           0.0
empty prediction presence loss      0.5999900102615356
non-empty sparse presence loss       0.0
low far-background loss             0.0012282619718462229
high far-background loss            0.03449094668030739
```

Every sample retained a non-zero finite gradient:

```text
sample k=0 gradient absolute sum  0.007040607277303934
sample k=1 gradient absolute sum  0.007040606811642647
```

## Status and access behavior

Confirmed normal synthetic sample:

```text
far-background loss:              0.20000003278255463
geometry + variance + presence:   0.0
valid_sample:                     true
```

Missing/unknown synthetic sample:

```text
loss_dopc_total: 0.0
valid_sample:    false
```

Runtime monkeypatch audit covered Python `open`, OpenCV image read, and PIL image
open during criterion execution:

```text
file access count: 0
network attempts during import: 0
```

AST checks found no pixel-target/root API, prohibited projection/fusion call,
threshold/argmax geometry, or model-to-criterion dependency. Predictive pixel
variance occurs only in diagnostics and is absent from all loss expressions.

## Regression and limits

- all pre-existing 54 Stage 1/2 tests still pass;
- K=1 reuses the original first stochastic path with no extra RNG call;
- original MedCLIPSeg hashes remain unchanged;
- no original entrypoint or registration file was modified;
- real model construction, GPU/AMP/memory, real data, training integration,
  experimental hyperparameter selection, and ULSG remain untested.
