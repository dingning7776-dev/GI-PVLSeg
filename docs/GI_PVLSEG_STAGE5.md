# GI-PVLSeg Stage 5 protocol

## Scope

Stage 5 audits real-model construction, official-weight compatibility,
batch-one equivalence, and GPU memory. It does not train, execute an optimizer
step, access BUSI images or masks, create a BUSI manifest, or use blocked BUSI
text. Every model call uses random `224 x 224` tensors and the neutral smoke-test
text `"breast lesion"`; Level 5 uses only a synthetic OBB.

The fixed MedCLIPSeg baseline is
`31d222078d799e5de190def61819d3466118d554`; the accepted Stage 4 head is
`44070cb1d77438384082752d8987c7e2eb178e1e`. Original source files and
`configs/BUSI.yaml` remain unchanged. The independent GI configuration is
layered over the original BUSI settings.

## Weight provenance

The audit distinguishes two artifacts hosted by the official
`TahaKoleilat/MedCLIPSeg` Hugging Face repository:

- UniMedCLIP backbone: `checkpoints/unimed_clip_vit_b16.pt`, 2,351,297,307
  bytes, SHA256
  `bfdce18ca2473c56717d114f838d9fbd1601f3a4ca398d0e40d92f662a2f2842`.
- BUSI 10% task checkpoint:
  `BUSI_10/trained_models/seed666/MedCLIPSeg_unimedclip_ViT-B-16_latest.pth`,
  1,008,268,370 bytes, SHA256
  `c77ff3fc11f77b09a1fa5ac61fab9489642eca6f380b2cfda2271328685ba873`.

Stage 5 reads pre-existing local copies and verifies size and SHA256 first.
Hugging Face and Transformers are forced offline. Importing a model never
downloads; only an explicit builder invocation may cross the original
`hf_hub_download` boundary when its backbone is absent.

The task checkpoint contains `model`, `epoch`, `optimizer`, `scheduler`, and
`best_loss`. The audit loads only `model`. A future GI run must create a new
optimizer and scheduler for its different objective.

## Construction and mapping

`tools/audit_real_model.py` builds the original model from `configs/BUSI.yaml`
and GI-PVLSeg from the layered configuration. It validates the freeze policy,
parameter counts, output contracts, finiteness, and real synthetic forward.

`tools/audit_checkpoint_compatibility.py` classifies every key as exact,
renamed, GI-new, missing-source, unexpected-checkpoint, shape-mismatch, or
ignored before calling `load_state_dict(..., strict=True)`. It compares every
common tensor and separately checks Q/K/V projections, K/V normalization,
output projection, gate, visual/text adapter projections, mask head, and
upscaler. A missing inherited component is fatal.

GI adds parameter-free output structures and criteria, not an OBB encoder, so
the verified task checkpoint maps exactly to all 668 GI state entries. OBB does
not enter model `forward`; it is consumed only by independent criteria.

## Equivalence

`tools/audit_batch1_equivalence.py` uses two protocols:

- Same-RNG replay resets the seed immediately before original and GI forwards
  at `B=1, K=1`.
- A test-only zero-noise check monkeypatches `torch.randn_like` to
  `torch.zeros_like` and compares visual features, text features, segmentation
  logits, and the patch-mean SoftCon representation. This is not an inference
  mode.

The zero-noise context also compares one `B=2` forward with two `B=1` forwards.
The static audit checks for BatchNorm, inference-time BxB SoftCon, cross-sample
attention, mutable cache, and batch-dependent normalization. LayerNorm is per
sample and Dropout is disabled by `eval()`.

## Memory ladder

`tools/audit_gpu_memory.py` runs one level per fresh process:

- L0: GPU model residence.
- L1: B1/K1 eval/no-grad FP32.
- L2: B1/K1 eval/no-grad FP16 autocast.
- L3: B1/K2 eval/no-grad FP16 autocast.
- L4: B1/K1 train mode, segmentation-mean backward with autocast and GradScaler
  semantics, without an optimizer or step.
- L5: B1/K2 real GI, DOPC, and ULSG criteria using synthetic annotations, one
  backward, without an optimizer or step.

Each run empties the CUDA cache, resets peaks, synchronizes, and records
allocated/reserved and peak memory, driver-free memory, elapsed time, output
contract, finiteness, and complete failures. Higher levels stop after OOM.

Geometry criteria run explicitly in FP32 outside autocast while retaining the
graph. CUDA does not implement `linalg_eigh` for FP16, and covariance
eigendecomposition is numerically safer in FP32. This is a numerical boundary,
not a model or method reduction.

## Test controls

Ordinary CPU tests neither download nor load multi-gigabyte weights. Real tests
are opt-in with `GI_STAGE5_INTEGRATION=1`, `GI_STAGE5_BACKBONE`, and
`GI_STAGE5_TASK_CHECKPOINT`; batch equivalence also needs
`GI_STAGE5_BATCH_INTEGRATION=1`. GPU levels are explicit audit-tool invocations.

This is research engineering evidence, not clinical validation or authorization
for patient-facing use.
