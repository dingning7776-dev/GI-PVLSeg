# GI-PVLSeg Stage 4: ULSG protocol

## Scope and research position

Uncertainty-aware Local Semantic Grounding (ULSG) is an auxiliary mechanism. The primary methodological contributions remain GI-PVL and DOPC. ULSG uses only coarse OBB support, the current stochastic segmentation posterior, and the existing PVL image/text representations to select a small number of reliable local patches. It does not define OBB interiors as pixel foreground, create a dense pseudo-mask, or replace the original MedCLIPSeg SoftCon objective.

Stage 4 is deliberately disconnected from a training entry point. It uses no BUSI sample, clinical text, checkpoint, GPU, teacher, distillation, pseudo-label bank, prototype memory, PAFE, DBFE, or SAM2.

## Semantic feature contract

During the independent GI model's training path only, `SemanticFeatureAux` may expose:

- `patch_features`: `[B, P, D]`, the L2-normalized final PVL-fused image patch tokens used by the segmentation similarity path;
- `text_features`: `[B, D]`, the L2-normalized global projected text representation supplied to the current mask head;
- `patch_grid_hw`: `(H_p, W_p)` with `P = H_p W_p`;
- dtype and normalization metadata.

For ViT-B/16 at 224 × 224, the formal contract is `[B,196,512]`, `[B,512]`, and `(14,14)`. These tensors retain autograd. No encoder is run again, and no full hidden-state collection, per-token text tensor, or full attention matrix is added. `forward(self, image, text, num_samples=30)` is unchanged. Inference continues to return only posterior logit samples and does not retain semantic auxiliary features.

## Posterior reliability

For stochastic logits `S ∈ R^[B,K,H,W]`, probability operations are performed in fp32:

```text
p_k = clamp(sigmoid(S_k), eps, 1-eps)
p_bar = mean_k(p_k)
u = [-p_bar log(p_bar) - (1-p_bar) log(1-p_bar)] / log(2)
c = clamp(1-u, 0, 1)
```

`p_bar` and `c` are area-pooled with `adaptive_avg_pool2d` to `[B,P]`. Predictive variance remains a diagnostic from the stage-3 posterior utility and is not interpreted as correctness.

The stage-2 geometric rasterizer supplies the soft union support `inside_soft` and distance-based `far_weight`. The foreground reliability is:

```text
r_fg = inside_soft × posterior_patch × confidence_patch
```

Thus a confident model prediction alone cannot become a positive outside the OBB support. Conversely, an OBB interior patch is not positive merely because it lies inside the box.

## Sparse local foreground selection

Only `positive_with_obb` samples enter local selection. Candidate patches satisfy the configured soft-inside threshold. Their count is

```text
k_fg = min(valid_inside_count,
           clamp(ceil(valid_inside_count × ratio), min_k, max_k))
```

Ranking and selected indices are detached. Selected patch features retain gradients. With the default `DETACH_RELIABILITY_WEIGHTS: true`, reliability weights are also detached:

```text
alpha_j = r_j / (sum_selected r + eps)
z_fg = normalize(sum_selected alpha_j patch_j)
```

There is no all-image or all-OBB fallback. A sample is skipped for a non-positive status, missing/degenerate OBB, insufficient candidates, insufficient reliability mass, non-finite reliability, or a non-finite prototype. Near-one posteriors remain sparse because of `FG_TOPK_MAX`; near-zero or maximum-entropy posteriors fail the reliability-mass check.

## Local soft contrastive objective

For the `N` valid local prototypes and their paired global text features:

```text
L_i2t = soft_ce(z_fg t^T / tau, softmax(t t^T / tau))
L_t2i = soft_ce(t z_fg^T / tau, softmax(t t^T / tau)^T)
L_local = 0.5 × (L_i2t + L_t2i)
```

This preserves the MedCLIPSeg soft text-target principle without using a GT class matrix. `N=0` and `N=1` return differentiable zero rather than manufacturing negatives.

## Reliable hard background rejection

Background candidates must satisfy `far_weight > threshold`; they never come from the OBB interior by complementing a raster mask. Candidate patch/text cosine similarities are ranked, and the most text-like far-background patches are selected as hard negatives. Detached indices and far-distance weights form the normalized background prototype `z_bg`.

For samples with both valid prototypes:

```text
L_bg = relu(margin + cosine(z_bg,t) - cosine(z_fg,t))
L_ULSG = lambda_local L_local + lambda_background L_bg
```

Insufficient far-background candidates disable only `L_bg`; a valid local contrastive term remains available.

## Gradient boundary

- Always differentiable: selected patch features, text features, and the trainable PVL path that produced them.
- Default detached: top-k indices, selection masks, and reliability weights. ULSG therefore gives no segmentation-logit gradient by default.
- Optional ablation: with `DETACH_RELIABILITY_WEIGHTS: false`, continuous prototype weights carry gradients to posterior logits while the discrete top-k decision remains detached.
- Never differentiable inputs: OBB metadata and annotation status.

## Provisional configuration

All values in `configs/GI_PVLSEG_BUSI.yaml` are initial engineering values and are not experimentally optimized. Stage 4 defines independent local/background weights, temperature, rank margin, foreground/background top-k bounds, minimum reliability mass, minimum inside count, far and inside thresholds, soft geometry margin, and the reliability detach switch. `CONNECTED_TO_TRAIN_LOOP` remains `false`.

## Data-access boundary

`ULSGCriterion` accepts semantic tensors, stochastic segmentation logits, OBB corners/validity, explicit annotation status, and spatial size. It has no GT-mask argument and performs no file access. Pixel masks, label paths, dataset roots, and OBB-derived text are outside this component. Inference consumes image and text only.

## Stage boundary

This stage supplies a research component and CPU synthetic verification only. It does not define the final joint objective, optimizer schedule, full training loop, real-model construction experiment, or BUSI evaluation. Those remain explicitly unverified and must not be inferred from the synthetic results.
