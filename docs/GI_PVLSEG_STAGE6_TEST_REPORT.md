# GI-PVLSeg Stage 6 test report

Audit date: 2026-08-04 (Asia/Shanghai). No real BUSI or pixel annotation was used.

## 1. Repository state

The stage started clean at Stage 5 head
`f3a585ae14f8c09a328b3d36275fec44e86d622a` on `feature/gi-pvlseg`.

## 2. Environment

Python 3.10.20, PyTorch 2.9.0+cu126, torchvision 0.24.0+cu126, MONAI 1.6.0,
CUDA runtime 12.6, NVIDIA driver 580.88, and NVIDIA GeForce RTX 3050 Laptop GPU
with 4,294,443,008 bytes of memory. No dependency changed.

## 3. Initialization integrity

The official task checkpoint SHA256 remained
`c77ff3fc11f77b09a1fa5ac61fab9489642eca6f380b2cfda2271328685ba873`.
Every real audit strict-loaded 668 exact model entries with zero missing,
unexpected, or shape-mismatched keys. Official optimizer/scheduler state was not
loaded.

## 4. Joint loss and weights

`L_total = 1.0 L_GI + 1.0 L_DOPC + 1.0 L_ULSG + 0.1 L_GlobalSoftCon`.
All criteria are parameter-free and use no pixel target.

## 5. Optimizer

Adam contains one group and exactly 18,677,268 trainable parameters. Frozen
parameters in optimizer: zero. Trainable parameters omitted: zero. Model
parameter storage is 858,323,028 bytes; trainable storage is 74,709,072 bytes.

## 6. Audit A: B=1, K=2, default configuration

Ten real-model AMP optimizer steps completed. The total-loss sequence was:

```text
1.01069760, 0.85589021, 0.68497604, 0.54544044, 0.48358616,
0.44522524, 0.40574971, 0.39143440, 0.37089333, 0.35294941
```

Global and Local SoftCon were inactive at every step, as required for B=1.
With the configured reliability threshold 0.05, random images supplied zero
valid ULSG local samples, so background rank was also inactive. GI and DOPC
remained active and finite.

## 7. Audit A memory stability

Before optimization, model residence was 821.784 MiB allocated / 896 MiB
reserved. After Adam initialization, every logged step held 985.438 MiB
allocated. Peak was 2062.344 MiB allocated / 2106 MiB reserved. There was no
step-wise allocated growth after Adam moments were created.

## 8. Adam state

Adam state was 149,419,408 bytes (142.497 MiB). Gradient storage before each
step was 74,709,072 bytes (71.248 MiB).

## 9. Audit A ULSG stress test

With the explicit synthetic-only reliability floor `1e-30`, B=1 still kept both
contrastive terms inactive but obtained one valid local/background sample.
Background-rank values for steps 1-6 were 0.25642, 0.28788, 0.20470, 0.21393,
0.12070, and 0.08651 before reaching the satisfied zero-margin region. This
tests the interface and gradient graph only; it is not a formal hyperparameter.

## 10. Audit B: B=2, K=2, default configuration

Three optimizer steps completed without OOM. Global SoftCon was active and
nonzero: 0.705984, 0.727145, and 0.700302. Default ULSG local selection remained
inactive on random images, so the strict combined Local+Global contrastive
contract was correctly reported as `contract_failed`, not passed.

## 11. Audit B synthetic ULSG stress test

At the explicit synthetic-only reliability floor `1e-30`, all three B=2 steps
activated Local SoftCon, Global SoftCon, and background rank:

| Step | Local SoftCon | Global SoftCon | Background rank | Total |
|---:|---:|---:|---:|---:|
| 1 | 0.698815 | 0.705984 | 0.265389 | 1.919821 |
| 2 | 0.697999 | 0.711316 | 0.236717 | 1.775921 |
| 3 | 0.700986 | 0.705725 | 0.202357 | 1.621298 |

The stress-test peak was 2485.729 MiB allocated / 2568 MiB reserved, leaving
about 528 MiB driver-free after the run.

## 12. B=2 OOM

No CUDA OOM occurred. The first B=2 step, Adam allocation, Local/Global
contrastive graph, and all three optimizer updates completed.

## 13. Audit C: gradient accumulation

Two B=1/K=2 micro-steps formed exactly one optimizer step. Micro-step one had no
optimizer or scheduler step and zero Adam state; micro-step two created the
149,419,408-byte Adam state and advanced the scheduler once. Both logs retained
actual batch size one, contrastive batch size zero, and inactive Local/Global
SoftCon. Accumulation therefore worked but did not repair contrastive degeneracy.

## 14. AMP and FP32 geometry

Real forward features used CUDA autocast/FP16. GI, DOPC, and ULSG geometry loss
outputs were FP32; gradients reached the autocast model outputs. No Half
`linalg_eigh`, dtype graph break, NaN, or Inf occurred.

## 15. Component gradient audit

Independent CPU synthetic gradient sums to trainable parameters were: GI
0.00490796, DOPC 0.04657826, ULSG 0.00323379, and Global SoftCon 0.00093432.
Every component had a nonzero parameter path. Real multistep logs additionally
recorded finite aggregate gradient norms.

## 16. Checkpoint replay

A deterministic CPU pipeline compared continuous six steps with three steps,
strict save/rebuild/RNG restore, and three resumed steps. Maximum model-parameter,
optimizer-state, and loss-sequence errors were all 0.0. Scheduler and GradScaler
states were exactly equal.

## 17. Failure protection

Tests confirmed that non-finite loss and `no active supervision in batch` both
leave model parameters, optimizer global step, and scheduler unchanged. Strict
checkpoint key mismatch is fatal. Frozen backbone gradients are forbidden.

## 18. Data and file access

No BUSI image, BUSI text, OBB manifest, GT, label, mask, or real-data directory
was accessed. Synthetic provider and criterion file-access audits recorded zero
opens. The training entry implements no real Dataset.

## 19. Network access

No network access or download occurred. Both Hugging Face offline flags were set
for real audits, and import-time socket/download attempts were zero.

## 20. Regression tests

Stage 1-5 began with 177/177 passing. Stage 6 added 34 tests. The final offline
CPU/real-weight integration run completed **211/211 passed, 0 failed, 0
skipped** in 56.216 seconds.

## 21. Original-source integrity

All nine Stage 5 critical SHA256 values remain unchanged; the full table is
identical to `docs/GI_PVLSEG_STAGE5_TEST_REPORT.md`. In particular, original
`train.py`, `test.py`, `configs/BUSI.yaml`, and `trainers/__init__.py` are byte
identical.

## 22. Four-gigabyte conclusion

The RTX 3050 can execute the prescribed B=1/K=2 ten-step audit, B=1 accumulated
step, and B=2/K=2 three-step Adam audit. It also fits the explicitly marked
Local+Global ULSG stress-test graph. This does not prove formal training:
default-threshold random inputs did not activate ULSG local selection, the
remaining driver margin at B=2 was only about 0.5 GiB, and no real dataloader,
augmentation, checkpoint-save peak, long-run fragmentation, or official batch
24 was tested.

## 23. Known risks

- Real integration must preserve the FP32 eigendecomposition boundary.
- B=1 cannot perform Local or Global contrastive learning, regardless of
  accumulation.
- Synthetic reliability override results cannot select a real-data threshold.
- B=2 has limited driver margin and may be sensitive to other desktop GPU use.
- Scheduler timing is per optimizer step for this bounded synthetic audit; a
  future formal protocol must define its epoch/step schedule explicitly.

## 24. Not verified

No compliant real manifest, approved BUSI text, real OBB, dataloader, validation,
metric, multi-epoch optimization, convergence, formal threshold selection,
official batch-size run, performance result, or clinical behavior was tested.

## 25. Status

Stage 6 stops after synthetic integration, tests, documentation, and commits.
Stage 7 and all real-data work remain unstarted.
