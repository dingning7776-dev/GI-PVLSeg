# GI-PVLSeg Stage 4 CPU synthetic test report

## Execution boundary

- Worktree: `F:\Codex\worktrees\dd15\GI-PVLSeg`
- Branch: `feature/gi-pvlseg`
- Stage-3 parent: `d6cb4872789a6d2f2787cebca31167ffa443321c`
- Fixed MedCLIPSeg baseline: `31d222078d799e5de190def61819d3466118d554`
- Stage-4 feature commit: `76f3dc9` (`feat(gi-grounding): add uncertainty-aware local semantic grounding`)
- Interpreter: `/home/dingning/miniconda3/envs/medclipseg/bin/python`
- Execution: WSL2 Ubuntu, `CUDA_VISIBLE_DEVICES=""`, `torch.cuda.is_available() == False`
- Inputs: deterministic CPU tensors only; no BUSI data, real text, checkpoint, network download, model build, or training.

The pre-stage-4 worktree was clean at `d6cb487...`. The 104 stage-1–3 tests passed before implementation and are included again in the final 151-test discovery run.

## Commands and outcomes

1. Python compile check for `trainers`, `tests`, and `utils`: PASS.
2. Import smoke test for `SemanticFeatureAux` and `ULSGCriterion`: PASS.
3. Tiny semantic forward/backward: PASS.
4. Stage-1–4 discovery: `Ran 151 tests in 1.732s — OK`.
5. Stage-4-only inventory: 47 tests; all PASS.

The only emitted warning was timm's deprecation warning for its legacy `timm.models.layers` import. It is inherited from the environment and did not change test results.

## Semantic output contract

The formal ViT-B/16 synthetic contract was validated as:

```text
patch_features: [2, 196, 512]
text_features:  [2, 512]
patch_grid_hw:  (14, 14)
dtype:          float32 in the synthetic check
autograd:       retained
```

The independent micro-backward produced patch/text gradient absolute sums of `1.5969653` and `1.6207857`. The exact production signature remains `(self, image, text, num_samples=30)`. Inference has no OBB argument and does not return semantic auxiliary tensors by default.

## Quantitative ULSG reference values

These numbers are synthetic invariants, not performance measurements or optimized hyperparameters.

| Quantity | Value |
|---|---:|
| Correct-pair local SoftCon | 0.07986945 |
| Shuffled-pair local SoftCon | 4.98014402 |
| Foreground–text cosine | 0.51447380 |
| Background–text cosine | 0.00000000 |
| Mean foreground/background similarity margin | 0.51447380 |
| Easy-background rank loss | 0.00000000 |
| Hard-background rank loss | 0.20000005 |
| Low-uncertainty/high-posterior reliability | 0.67754722 |
| High-uncertainty reliability | 0.00397186 |
| Mean selected foreground reliability | 0.47772306 |
| Selected foreground patches | `[2, 2]` |
| Selected background patches | `[2, 2]` |

For two deliberately similar text vectors, the soft-target matrix was:

```text
[[0.50305808, 0.49694186],
 [0.49694186, 0.50305808]]
```

The large off-diagonal probability confirms that similar text is not forced to be a complete negative.

## Gradient boundary

| Setting | Patch gradient abs sum | Text gradient abs sum | Seg-logit gradient |
|---|---:|---:|---:|
| `DETACH_RELIABILITY_WEIGHTS=true` | 0.53782600 | 0.64247221 | `None` |
| `DETACH_RELIABILITY_WEIGHTS=false` | finite/non-zero | finite/non-zero | 0.01287428 abs sum |

All checked gradients were finite. In both modes, top-k masks/indices were detached. The second mode changed only the continuous reliability-weight path; it did not differentiate through ranking.

## Valid-sample and degeneration behavior

| Case | Result |
|---|---|
| `N_valid=0` | total loss `0.0`, finite |
| `N_valid=1` | local SoftCon `0.0`; background term remains independently evaluable |
| `N_valid=2` | local SoftCon `0.42821205`, finite |
| confirmed normal | skipped, `valid_local_sample=false`, reason `not_positive` |
| missing/unknown | skipped, `valid_local_sample=false`, reason `not_positive` |
| invalid annotation | skipped, `valid_local_sample=false`, reason `not_positive` |
| no/degenerate OBB | skipped, reason `no_valid_obb` |
| insufficient inside patches | skipped, reason `insufficient_inside` |
| near-zero posterior | skipped by reliability mass |
| maximum entropy | skipped by reliability mass |
| non-finite reliability | skipped, reason `nonfinite_reliability` |
| near-one posterior | foreground selection remains capped at two synthetic patches |
| insufficient far background | only background rank is disabled; local SoftCon remains active |

No invalid local case falls back to the whole-image patch mean or the entire OBB interior.

## Access and prohibited-component audit

- ULSG criterion runtime file access count: `0`.
- ULSG import network attempt count: `0`.
- Pixel-GT arguments in ULSG API: none.
- OBB/annotation inputs in model `forward`: none.
- Teacher/student, EMA teacher, distillation, pseudo-label bank, prototype memory bank, PAFE, DBFE, or SAM2: none.
- New model encoding calls for ULSG: none.
- `train.py`, `test.py`, original `BUSI.yaml`, and `trainers/__init__.py`: unchanged.
- Training-loop connection: `false`.

The separate stage-1 weak-dataset audit still recorded only its temporary manifest and image reads and rejected unknown BUSI-style text provenance as blocked. Stage 4 did not use that manifest or any real BUSI text.

## Baseline regression evidence

- Pre-stage-4 tests still discoverable: 104/104.
- GI attention equivalence maximum absolute error: `0.0`.
- GI adapter visual/text equivalence maximum absolute errors: `0.0` / `0.0`.
- Posterior sample-axis and DOPC property tests: PASS.
- Stage-3 `GIPVLModelOutput` remains constructible without `semantic_aux`; the new field defaults to `None`.
- Inference posterior axis remains `[B,K,H,W]`.

### Fixed original-file SHA256

```text
998cf374af07bd33bea9bcb1fcae7572c067f21df3ecbe7995d6c4fb187c2776  trainers/layers.py
3ba05d6bca6dbba71eb54bf801f7731215e6bc67df7a49bb95b8c4ecb9d0cb44  trainers/medclipseg_unimedclip.py
8f5da6c27a5793ccdf6b2892b5cabae2408ebe6cf846f04526d28d7a79efd5e9  trainers/scale_block.py
4ef0eb071461cbcbc2a5e645a543bc9c92b5c18419430ca1c1a764573613ecc8  train.py
9809d63af937bae9e29926274ca720d8ca31ec0b2a675eaf3c43fed8b3756dbc  test.py
4435869f6a75ea5910a1206345a07593297f97405ec7efce24778a6dbc9da353  datasets/dataloader.py
3230ec1a020a0d6d4ad3638ff4865dec01bf6517d43ebf23ae3579f89046793d  configs/BUSI.yaml
e02d821b3a4cb33168e5cbb73275b5ae0eefafe65be04e117463207d9d79f58b  trainers/__init__.py
49d88ec52ebd7712b21628aeee64bd2c7197c99dc80ad79dc04554d8a78d572e  utils/eval.py
```

### Stage-3 component SHA256

```text
590451d31e28f59794669e2701f4e69284574e1a151f1fb14766f4365b13ad45  trainers/gi_attention_criterion.py
47946bb3df948af02b6f9f66cadca7e8d72c0950cd1fb48c79ddb16c5b1b682f  trainers/dopc_criterion.py
48f05c06c89869b016c27f7cb559d4b01040a3f01da1ee58bb436d4f42812d7e  trainers/posterior_outputs.py
b6e12878ccf0a9b60069f5bf41917f22fc73e4cee1a1fbf729e750ec41bbe023  utils/posterior_geometry.py
57c6d3e9e73439eba307e44d04a4adf8f615ca56e43a261e4df08e01a66cc3e0  utils/instance_responsibility.py
```

## Known risks

1. Top-k membership is discontinuous and may change abruptly near equal reliability values.
2. Entropy-based confidence is not correctness calibration; OBB support prevents global self-selection but does not guarantee a selected patch is a lesion.
3. All thresholds, margins, ratios, and loss weights are provisional and unoptimized.
4. Local SoftCon requires at least two valid local samples; effective batch composition may reduce how often it is active.
5. Multi-instance OBBs use an image-level union and one text feature; instance-specific semantics are not modeled.
6. The default detached reliability improves the gradient boundary but prevents ULSG from directly correcting segmentation logits.
7. CPU tensors do not characterize full-model memory use, mixed-precision behavior, stochastic posterior cost, or real-image numerical ranges.

## Not verified in Stage 4

- Real UniMedCLIP model construction or checkpoint loading.
- GPU execution or memory requirements.
- Real BUSI data, text provenance clearance, or manifest generation.
- Joint GI-PVL/DOPC/ULSG training integration.
- Convergence, segmentation quality, calibration, or generalization.
- Any official or non-official evaluation result.

Stage 5 was not started.
