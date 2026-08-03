# GI-PVLSeg Stage 5 test report

Audit date: 2026-08-03 (Asia/Shanghai). All model calls used synthetic data.

## 1. Starting repository state

The dedicated worktree was clean on branch `feature/gi-pvlseg` at accepted
Stage 4 commit `44070cb1d77438384082752d8987c7e2eb178e1e`. The fixed upstream baseline is
`31d222078d799e5de190def61819d3466118d554`.

## 2. Software and hardware

- WSL2 Python 3.10.20
- PyTorch 2.9.0+cu126; torchvision 0.24.0+cu126; MONAI 1.6.0
- Transformers 4.56.0; huggingface_hub 0.36.2
- repository `open_clip_lib` 1.3.0; last affecting commit `59d3d89`
- PyTorch CUDA runtime 12.6; `torch.cuda.is_available() == True`
- NVIDIA GeForce RTX 3050 Laptop GPU
- 4,294,443,008 bytes (4095.5 MiB, 3.9995 GiB) device memory
- NVIDIA driver 580.88; `nvidia-smi` reports CUDA compatibility 13.0

No dependency was installed, upgraded, downgraded, or otherwise changed.

## 3. Weight provenance and integrity

| Artifact | Official repository path | Bytes | SHA256 | Local status |
|---|---|---:|---|---|
| UniMedCLIP ViT-B/16 backbone | `TahaKoleilat/MedCLIPSeg/checkpoints/unimed_clip_vit_b16.pt` | 2,351,297,307 | `bfdce18ca2473c56717d114f838d9fbd1601f3a4ca398d0e40d92f662a2f2842` | pre-existing, mtime 2026-08-01 22:12:49 +08:00 |
| BUSI 10% task checkpoint | `TahaKoleilat/MedCLIPSeg/BUSI_10/trained_models/seed666/MedCLIPSeg_unimedclip_ViT-B-16_latest.pth` | 1,008,268,370 | `c77ff3fc11f77b09a1fa5ac61fab9489642eca6f380b2cfda2271328685ba873` | pre-existing, mtime 2026-07-30 12:59:44 +08:00 |

These timestamps are local file modification/acquisition evidence, not claimed
publisher upload timestamps. The backbone path is referenced by the original
builder; the exact task path is named by the official `utils/download_ckpt.py`.
No weight was downloaded during Stage 5.

## 4. Task-checkpoint structure

Top-level keys are `model`, `epoch`, `optimizer`, `scheduler`, and `best_loss`.
The recorded epoch is 99 and `best_loss` is `Infinity`. The model state has 668
tensors and 214,580,757 elements. Optimizer and scheduler state is present but
was not loaded. Weight integrity and strict model compatibility are independent
of the unusual recorded `best_loss` value.

## 5. Original construction

The original BUSI configuration builds the real UniMedCLIP/MedCLIPSeg model
offline. BiomedBERT was found in the pre-existing local cache. Visual and text
encoders are frozen; PVL adapters, mask head, and upscaler are trainable.

## 6. GI construction

The layered GI configuration builds `GICustomCLIP` with the same backbone,
224-pixel input, PVL placement and dimensions, beta, gate, mask head, and
upscaler. Its forward signature is
`forward(self, image, text, num_samples=30)` and contains no OBB argument.

## 7. Parameter counts

Both original and GI models contain 214,580,757 parameters, of which 18,677,268
are trainable. Both have 668 parameter/state tensors: 316 trainable tensors and
352 frozen tensors. GI adds no checkpoint parameter.

## 8. Freeze and trainability policy

Both visual and text encoders are fully frozen. Only the inherited PVL adapters,
mask head, and upscaler are trainable. DOPC and ULSG remain criteria, and the GI
auxiliary/output structures are parameter-free.

## 9. Checkpoint classification

| Classification | Count |
|---|---:|
| exact matches | 668 |
| renamed equivalents | 0 |
| GI-new keys | 0 |
| missing source keys | 0 |
| unexpected checkpoint keys | 0 |
| shape mismatches | 0 |
| ignored keys | 0 |

Both original and GI models passed `load_state_dict(..., strict=True)`. No silent
`strict=False` path was used.

## 10. Inherited numerical identity

The maximum absolute difference over every common tensor is 0.0. The same is
true for each required group: Q/K/V projection, K/V normalization, output
projection, gate, visual and textual down/up projections, mask head, and
upscaler.

## 11. Real baseline equivalence

At `B=1, K=1`, same-RNG replay gives maximum and mean segmentation-logit error
0.0. Under the test-only zero-noise monkeypatch, visual feature, text feature,
segmentation logit, and SoftCon patch-mean maximum errors are all 0.0. The
zero-noise check is engineering validation, not an inference mode.

## 12. Batch-one equivalence

Comparing a zero-noise `B=2` forward with two `B=1` forwards gives maximum errors
`1.52587890625e-05` and `1.1444091796875e-05`. These are FP32 matrix-kernel shape
rounding differences. The static audit found no BatchNorm, inference BxB
SoftCon, cross-sample attention, mutable cache, or batch-dependent
normalization. Dropout is off under `eval()` and LayerNorm is per sample.

Repeated real stochastic `B=1` calls differed by up to 1.0441951751708984,
which confirms the intended PVL value sampling and is not batch dependence.

## 13. Original real forward

`B=1, K=1`, eval/no-grad FP32 returned `[1, 1, 224, 224]` in the original
`[K,B,H,W]` convention. It was finite, with min -57.0421448, max -23.1440544,
mean -46.8410072, elapsed 1.4471 s, 831.674 MiB allocated, 934 MiB reserved,
850.861 MiB peak allocated, and 934 MiB peak reserved.

## 14. GI real forward

GI uses `[B,K,H,W]`. K=1 returned `[1,1,224,224]`, finite, in 0.8572 s with
851.054 MiB peak allocated and 934 MiB peak reserved. K=2 returned
`[1,2,224,224]`, finite, in 0.8663 s with 851.246 MiB peak allocated and 934 MiB
peak reserved. In eval mode only the posterior tensor is returned; semantic
auxiliary data is absent by default. The training return contract exposes GI aux
as `[B,L,196]` and segmentation mean as `[B,224,224]`.

## 15. GPU memory ladder

Each row is a fresh process. MiB values are binary MiB.

| Level | Result | Time (s) | Final allocated/reserved MiB | Peak allocated/reserved MiB | Driver free MiB |
|---|---|---:|---:|---:|---:|
| L0 model residency | PASS | n/a | 821.784 / 896 | 821.784 / 896 | 2405.4 |
| L1 B1 K1 eval FP32 | PASS | 1.0612 | 831.100 / 934 | 851.054 / 934 | 2345.4 |
| L2 B1 K1 eval FP16 autocast | PASS | 1.3144 | 831.100 / 962 | 885.928 / 962 | 2311.4 |
| L3 B1 K2 eval FP16 autocast | PASS | 1.1736 | 831.292 / 962 | 886.119 / 962 | 2311.4 |
| L4 B1 K1 train/simple backward | PASS | 3.2454 | 911.083 / 1454 | 1417.217 / 1454 | 1807.4 |
| L5 B1 K2 GI+DOPC+ULSG backward | PASS | 4.5207 | 911.080 / 1958 | 1918.376 / 1958 | 1265.4 |

L5 losses were GI 0.77001566, DOPC 0.30000001, ULSG 0.0, total 1.07001567.
The zero ULSG value is a valid B=1/local-skip or satisfied-background synthetic
case; it is not evidence about real-data semantic grounding effectiveness.

## 16. Failure and OOM audit

There was no CUDA OOM at L0-L5. The first L5 attempt exposed a numerical dtype
boundary, not an OOM: CUDA reports `linalg_eigh_cuda` as unimplemented for Half
in the geometric covariance path. The audit reran the real criteria in FP32
outside autocast, retained the gradient graph, and passed. No model, image size,
PVL depth, loss, or algorithmic component was reduced.

## 17. Four-gigabyte classification

**A. Full local feasibility**, under the requested ladder definition: L5 passed
with approximately 1.27 GiB driver-free memory. This classification is narrowly
for the prescribed `B=1, K=2`, one-step component audit. It does not establish
feasibility of the official batch size, optimizer-state allocation, a complete
data pipeline, multiple iterations, convergence, or A100-equivalent training.
The RTX 3050 remains non-official research hardware.

## 18. Recommended initialization

Instantiate the unchanged architecture from the verified UniMedCLIP backbone,
then strict-load `checkpoint["model"]` from the verified official BUSI task
checkpoint. All 668 model tensors are inherited exactly. Do not load its
optimizer or scheduler; a future GI training stage must create them afresh.

## 19. No from-scratch backbone training

The backbone must remain frozen and does not require from-scratch training. If
the task checkpoint is unavailable, build from the official UniMedCLIP backbone
and retain the official builder initialization for PVL/mask/upscale; do not use
third-party weights or train the backbone from scratch.

## 20. BUSI and ground-truth access

None. No BUSI image, mask, split content, prompt, blocked text, or manifest was
read or generated. Only random tensors, a neutral smoke-test phrase, and a
synthetic rectangular OBB were used.

## 21. Network and downloads

No model or data file was downloaded. Official repository metadata was checked
for provenance, and local weight files were reused after SHA256 verification.
Runtime construction and tests were forced offline. BiomedBERT came from an
existing local Hugging Face cache.

## 22. Tests

The pre-Stage-5 suite ran 151 tests successfully before implementation. Stage 5
adds 26 discovered tests (20 ordinary tests plus 6 opt-in integration tests).
The final offline CPU run enabled every real integration test: **177 tests ran,
177 passed, 0 failed, 0 skipped**, in 54.788 seconds.

## 23. Original-file integrity

| File | SHA256 |
|---|---|
| `trainers/layers.py` | `998cf374af07bd33bea9bcb1fcae7572c067f21df3ecbe7995d6c4fb187c2776` |
| `trainers/medclipseg_unimedclip.py` | `3ba05d6bca6dbba71eb54bf801f7731215e6bc67df7a49bb95b8c4ecb9d0cb44` |
| `trainers/scale_block.py` | `8f5da6c27a5793ccdf6b2892b5cabae2408ebe6cf846f04526d28d7a79efd5e9` |
| `train.py` | `4ef0eb071461cbcbc2a5e645a543bc9c92b5c18419430ca1c1a764573613ecc8` |
| `test.py` | `9809d63af937bae9e29926274ca720d8ca31ec0b2a675eaf3c43fed8b3756dbc` |
| `datasets/dataloader.py` | `4435869f6a75ea5910a1206345a07593297f97405ec7efce24778a6dbc9da353` |
| `configs/BUSI.yaml` | `3230ec1a020a0d6d4ad3638ff4865dec01bf6517d43ebf23ae3579f89046793d` |
| `trainers/__init__.py` | `e02d821b3a4cb33168e5cbb73275b5ae0eefafe65be04e117463207d9d79f58b` |
| `utils/eval.py` | `49d88ec52ebd7712b21628aeee64bd2c7197c99dc80ad79dc04554d8a78d572e` |

## 24. Branch and commit state

All Stage 5 work is confined to `feature/gi-pvlseg` in the dedicated worktree.
The final two commit identifiers and clean status are reported after committing.

## 25. Known risks

- Future integration must preserve the explicit FP32 region around covariance
  eigendecomposition; FP16 `linalg_eigh` fails on this CUDA stack.
- Memory results do not include optimizer state, dataloader workers, real-data
  augmentation, or persistent multi-step fragmentation.
- ULSG's BxB contrastive behavior is degenerate at B=1, even though L5 validates
  its real interface and backward graph.
- The task checkpoint records `best_loss=Infinity`; exact model tensors still
  pass strict compatibility, but this metadata should not select a best epoch.
- Very small batch-vs-single FP32 kernel-shape roundoff means bitwise identity is
  not guaranteed, although there is no mathematical cross-sample dependency.

## 26. Not yet verified

No real BUSI preprocessing, approved text provenance, weak manifest, real OBB,
validation metric, formal experiment, multi-step optimization, optimizer memory,
official-batch training, convergence, reproducibility across seeds, or clinical
performance has been tested. Stage 6 and all formal training remain blocked
pending explicit approval.
