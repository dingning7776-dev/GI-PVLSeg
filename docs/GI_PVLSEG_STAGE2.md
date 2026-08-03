# GI-PVLSeg Stage 2: GI-PVL

## Scope

Stage 2 implements only the Geometry-Identifiability Calibrated Probabilistic
Vision-Language adapter and its independent attention criterion. It does not
implement DOPC, ULSG, a training loop, real BUSI annotation generation, or any
checkpoint operation during import or tests.

The immutable data relationship is:

```python
outputs = model(image, text, num_samples=K)
losses = gi_criterion(outputs.gi_aux, obb_corners, obb_valid, image_size, patch_grid)
```

The model signature has no geometry argument. OBB metadata is not a prompt,
feature, attention mask, or logit modifier. It calibrates the PVL parameters
only through the separate training loss.

## Baseline-compatible probabilistic attention

`GIProbCrossAttention` preserves the fixed baseline operations and RNG order:

1. project `Q`;
2. split, normalize, and softplus the probabilistic `K`;
3. split, normalize, and softplus the probabilistic `V`;
4. compute mean score and score variance;
5. subtract `beta * score_std`, then softmax;
6. make exactly one `randn_like(V_var)` call;
7. sample `V`, project the result, and apply the sigmoid residual gate.

With auxiliary output disabled, only the fused tensor is returned. With it
enabled on the second two-way direction, only the selected global text query
and non-CLS visual tokens are retained. For a 224×224 ViT-B/16 input this is
`[B, 196]` per enabled layer, then `[B, L, 196]` after stacking. Full matrices
exist only behind the test-only `debug_full_aux` switch, which defaults to
false.

The paper describes a unified EOS text representation. The fixed UniMedCLIP
implementation uses BiomedBERT pooled token index 0. GI-PVL therefore uses
`GLOBAL_TEXT_TOKEN_INDEX: 0` as a baseline-compatibility choice; this is not a
claim of a paper defect.

## Geometry-identifiability attention loss

Patch centers use the Stage 1 pixel-center and `align_corners=False` convention.
Each valid oriented rectangle is represented by its center, principal axes,
and half extents. The criterion builds:

- a soft union interior, used only for a minimum attention-mass band; and
- a distance-to-nearest-instance far-background weight, zero inside every OBB
  and increasing across a configurable soft margin.

Separated objectives prevent variance inflation from hiding geometry errors:

```text
L_GI = lambda_far      * L_far_attention
     + lambda_inside   * L_inside_band
     + lambda_conflict * L_low_uncertainty_conflict
     + lambda_guard    * L_std_guard
```

`L_far_attention` acts on normalized patch attention without uncertainty
discounting. The conflict term uses detached attention so it specifically
trains uncertainty. The global mean-std guard prevents unbounded inflation but
does not force every location to have low uncertainty. All initial scalar
values are provisional engineering values, not experimentally optimized.

Multiple instances use a union/minimum-distance construction and are never
collapsed into one large rectangle. Confirmed normal samples use the full grid
as reliable background and skip the inside term. Missing or unknown annotations
are excluded with `valid_sample=False`; no degenerate geometry is fabricated.

## Memory and separation guarantees

- compressed statistics remain attached to autograd;
- `Q`, probabilistic `K/V`, and full two-way attention are not retained;
- the criterion consumes no pixel segmentation target;
- model modules contain no OBB reader or geometry forward parameter;
- the original MedCLIPSeg sources and registration file remain unchanged;
- CPU synthetic tests explicitly disable CUDA and block network access.
