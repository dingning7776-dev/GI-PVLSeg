# GI-PVLSeg Stage 2 CPU Test Report

## Environment and scope

- Worktree: `F:\Codex\worktrees\dd15\GI-PVLSeg`
- Branch: `feature/gi-pvlseg`
- Stage 1 start point: `0d40ffb91eb5b3c5aa45c247bfb4dc64121376c7`
- Interpreter: `/home/dingning/miniconda3/envs/medclipseg/bin/python`
- Python: 3.10.20
- CUDA exposure: disabled with `CUDA_VISIBLE_DEVICES=""`
- Inputs: CPU synthetic tensors and temporary synthetic images only
- Checkpoints, real BUSI data, blocked BUSI text, and network downloads: not used

## Commands

```bash
python -m py_compile \
  trainers/gi_outputs.py trainers/gi_prob_attention.py \
  trainers/gi_pvl_adapter.py trainers/gi_pvlseg_unimedclip.py \
  trainers/gi_attention_criterion.py utils/obb_geometry.py \
  tests/test_gi_prob_attention.py tests/test_gi_baseline_regression.py \
  tests/test_gi_attention_criterion.py tests/test_gi_inference_contract.py

python -m unittest discover -s tests -p "test_*.py" -v
```

Both commands were run in WSL2 with the interpreter and CUDA restriction above.

## Result

```text
Ran 54 tests
OK
```

This total includes all Stage 1 regression tests and all Stage 2 tests.

## Observed tensor contracts

For synthetic `B=2`, `T_text=3`, visual context `1+P=6`, and `C=8`:

| Tensor | Shape |
|---|---:|
| fused attention output | `[2, 3, 8]` |
| per-layer spatial attention | `[2, 5]` |
| per-layer spatial mean score | `[2, 5]` |
| per-layer spatial score std | `[2, 5]` |
| two-layer aggregate statistics | `[2, 2, 5]` |
| aggregate gate values | `[2]` |

The formal ViT-B/16 224×224 contract is `[B, 196]` per layer and
`[B, L, 196]` after aggregation. Compressed outputs own compact storage and
remain attached to autograd. Full matrices are absent unless the test-only
debug switch is explicitly enabled.

## Baseline regression

With identical state dictionaries, inputs, and RNG seeds:

```text
ProbCrossAttention fused maximum absolute error: 0.0
PVLAdapter visual maximum absolute error:         0.0
PVLAdapter text maximum absolute error:           0.0
```

Both implementations made exactly one value `randn_like` call per attention
direction and ended with identical CPU RNG states. Gate settings at negative,
zero, and positive extremes were also bitwise equivalent.

## Gradient checks

Observed finite gradient summaries from the criterion synthetic test:

```text
far-attention loss -> attention gradient absolute sum: 0.3735961616039276
conflict loss -> score-std gradient absolute sum:       0.04669952020049095
```

The attention-module backward test additionally verified finite gradients for
`q_proj`, `k_proj`, `v_proj`, `out_proj`, both layer normalizations, and the
residual gate. Auxiliary attention, mean score, score std, and gate tensors all
had `requires_grad=True`.

## Criterion invariants

All tested properties passed:

- distant-background attention increases the far-attention loss;
- moving attention into the soft OBB union reduces the minimum-mass band loss;
- concentrating sufficient mass in one valid interior patch is allowed;
- distant high attention with low score std increases the conflict loss;
- raising score std above the floor reduces the conflict loss;
- globally inflating score std increases the variance guard;
- patch attention is renormalized after visual CLS removal;
- multiple OBBs use union/minimum distance without filling the space between;
- confirmed normal samples use full-grid background and skip inside loss;
- missing/unknown annotations return `valid_sample=False` and zero GI loss;
- degenerate and non-finite rectangles are excluded;
- NaN/Inf auxiliary inputs fail closed.

No pixel target is accepted by the criterion interface or read by its code.

## Inference and network contract

```text
GICustomCLIP.forward(self, image, text, num_samples=30)
network attempts during module import: 0
```

AST checks found no geometry argument in any new model/adapter forward method,
no geometry reader in the model module, and no model dependency on the GI
criterion. Importing the model while checkpoint and socket operations were
blocked completed successfully.

## Not validated in Stage 2

- real UniMedCLIP construction or checkpoint loading;
- real ViT-B/16 end-to-end tensors;
- GPU, AMP, or memory profiling;
- real BUSI manifests, text, evaluation, or training;
- experimental selection of any provisional loss threshold or weight;
- DOPC, ULSG, posterior geometry, or a formal training-loop integration.
