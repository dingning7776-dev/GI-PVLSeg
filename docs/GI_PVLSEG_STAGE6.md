# GI-PVLSeg Stage 6 protocol

## Scope

Stage 6 connects the independent GI model to a parameter-free joint criterion
and a synthetic-only optimization entry. It permits a small, explicitly bounded
number of optimizer steps on random `224 x 224` tensors. It has no real-data
Dataset, does not read BUSI images or text, does not accept pixel masks, and
cannot enter real-data mode without a future compliant manifest integration.

The fixed upstream baseline is `31d222078d799e5de190def61819d3466118d554`
and the accepted Stage 5 head is
`f3a585ae14f8c09a328b3d36275fec44e86d622a`. Original MedCLIPSeg files,
`train.py`, `test.py`, `configs/BUSI.yaml`, and `trainers/__init__.py` remain
unchanged.

## Joint objective

The engineering objective is

```text
L = 1.0 L_GI + 1.0 L_DOPC + 1.0 L_ULSG + 0.1 L_GlobalSoftCon
```

The first three weights are initial engineering values, not experimentally
optimized. The global SoftCon weight retains the original MedCLIPSeg
`CLIP_WEIGHT=0.1`. No BCE, Dice, OBB-raster, boundary, pseudo-mask, teacher,
distillation, EMA, or memory-bank term is present.

Each component keeps its own normalization and validity set. GI counts valid
samples, DOPC counts valid samples and instances, ULSG separately counts valid
local and background samples, and Global SoftCon uses the actual in-forward
batch. An inactive component returns a graph-safe scalar zero without diluting
another component. If every component is inactive, the criterion raises
`no active supervision in batch` before backward or optimizer update.

## Contrastive batch contract

At actual batch size one, Global SoftCon and ULSG Local SoftCon are inactive.
GI, DOPC, and any valid ULSG background-rank term remain available. Gradient
accumulation does not change this: two B=1 micro-batches never share a BxB
similarity matrix and the logged contrastive batch size remains zero.

At B>=2, Global SoftCon is active. ULSG Local SoftCon additionally requires at
least two valid local selections. A zero Local SoftCon caused by insufficient
selection is recorded as inactive, never as successful contrastive learning.

## Training state machine

`train_gi_pvlseg.py` requires `--dry-run` or a positive `--synthetic-steps`.
There is no implemented real-data path. It verifies both official weight hashes,
constructs the unchanged UniMedCLIP architecture, strict-loads only the task
checkpoint model state, freezes both backbones, and creates a fresh Adam and
CosineAnnealingLR. The official optimizer, scheduler, and `best_loss=Infinity`
metadata are ignored.

Only `requires_grad=True` PVL, mask-head, and upscaler tensors enter one Adam
parameter group. Every accumulation boundary performs GradScaler unscale,
finite-gradient validation, frozen-backbone gradient validation, gradient norm,
configured clipping, optimizer step, scaler update, zero-grad, and one scheduler
step. A non-finite loss/gradient or inactive batch clears pending gradients and
fails closed.

## AMP boundary

The real model forward runs under CUDA FP16 autocast. GI attention geometry,
DOPC posterior probabilities/covariance/eigendecomposition/scales/orientation,
and ULSG geometric selection are reconstructed from differentiable FP32 casts
inside an autocast-disabled region. Gradients pass back through these casts.
This prevents the unsupported CUDA Half `linalg_eigh` path without changing the
model, image size, posterior sample count, or method.

## Checkpoint contract

Stage 6 checkpoints are versioned and contain model, optimizer, scheduler,
GradScaler, epoch/global/micro steps, best metric, config snapshot, Python/NumPy/
CPU/CUDA RNG states, verified official initialization path and SHA256, Git
commit, and `training_data_manifest_sha256=SYNTHETIC_AUDIT_ONLY`. Model loading
is preclassified and uses `strict=True`; RNG is restored after reconstructing all
objects.

## Logging and privacy

JSONL step logs contain detached scalar losses, validity/contrastive flags,
gradient norm, learning rate, scaler scale, byte accounting, timing, and CUDA
memory. Images, OBB tensors, text, masks, labels, paths, and graph-bearing losses
are rejected. These outputs are research engineering evidence only and are not
clinical validation.

## Synthetic ULSG stress-test boundary

Random synthetic images produce extremely low posterior probabilities under the
official BUSI task checkpoint. With the configured ULSG reliability threshold
`0.05`, this correctly yields no valid local selection. An additional audit may
explicitly pass `--synthetic-ulsg-min-reliability 1e-30` solely to exercise the
real Local SoftCon/background-rank interfaces and GPU graph. The override is
reported in output, is not stored as the formal method configuration, and is not
evidence that the threshold is suitable for real data.
