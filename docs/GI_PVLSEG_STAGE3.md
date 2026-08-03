# GI-PVLSeg Stage 3: Distribution-level OBB Posterior Constraint

## Scope and separation

Stage 3 adds a stochastic segmentation posterior, differentiable soft geometry,
and the independent DOPC criterion. It does not add ULSG, a training entrypoint,
real BUSI data, checkpoint loading in tests, or any pixel-level target.

The only supported relationship is:

```python
outputs = model(image, text, num_samples=K)
dopc = criterion(
    outputs.seg_logit_samples,
    obb_corners,
    obb_valid,
    sample_status,
    image_spatial_size,
)
```

The model forward signature remains `forward(self, image, text, num_samples=30)`.
Geometry metadata never enters the model, attention logits, or feature path.

## Stochastic posterior contract

Posterior logits use `[B, K, H, W]` throughout. `seg_logits` is exactly
`seg_logit_samples[:, 0]`. A positive integer `num_samples` is required.

During training, the first stochastic path supplies:

- the first segmentation logit sample;
- the original SoftCon objective; and
- one copy of the compressed GI attention auxiliary output.

The remaining `K-1` paths execute independent complete probabilistic PVL
forwards and retain only their segmentation logits. No final-mask noise,
dropout, weight sampling, copying, or detach is introduced. Consequently all
K samples remain connected to the adapter and segmentation-head parameters,
while GI auxiliary memory is not multiplied by K.

At probability level, logits are converted in fp32 using sigmoid and a `1e-6`
clamp. Posterior mean and unbiased-false predictive variance are available as
diagnostics. Predictive pixel variance is never minimized.

## Soft instance responsibility

Each transformed OBB creates a bounded soft support over its interior and a
small outer margin. Supports assign soft prediction mass to instances; they are
not foreground labels. Responsibilities are

```text
rho_m = support_m / (sum_n support_n + eps)
```

so their instance sum is at most one and pixels outside all bounded supports
receive zero responsibility. Multiple instances are never collapsed into one
large rectangle. Degenerate and non-finite annotations are excluded, while
out-of-bounds and small valid rectangles are handled in floating point.

## Differentiable posterior geometry

For `w = probability * responsibility` with shape `[B,K,M,H,W]`, fp32 soft
moments produce:

| Field | Shape |
|---|---:|
| mass | `[B,K,M]` |
| center_xy | `[B,K,M,2]` |
| covariance | `[B,K,M,2,2]` |
| major/minor scale | `[B,K,M]` |
| orientation vector | `[B,K,M,2]` |
| anisotropy/valid | `[B,K,M]` |

The symmetric 2×2 covariance is solved analytically. Eigenvalues are clamped
non-negative, major scale is ordered before minor scale, and direction uses
`[cos(2 theta), sin(2 theta)]`. Low mass is finite but invalid and is excluded
from geometry means. Presence supervision remains active for such positive
instances, so an empty posterior cannot evade all losses.

OBB targets use order-invariant float corner moments. Their covariance at the
four rectangle corners gives the OBB half-extents directly. The target OBB area
is never treated as lesion area.

## Distribution-level constraints

Center offsets are rotated to OBB-local major/minor axes and normalized by the
corresponding half-extents. Extents are scale ratios. Posterior means are
constrained by tolerance bands, not exact equalities.

Orientation compares normalized posterior mean double-angle vectors with the
OBB direction. A product of OBB and posterior anisotropy gates suppresses this
term when either direction is not identifiable.

Coarse posterior variability comprises center-offset variance, major/minor
ratio variance, and gated circular orientation variance. It does not compare
probability maps pixel by pixel. For `K=1`, the variance term is exactly zero
and `posterior_variance_available=False` while mean-geometry losses remain
available.

The presence term takes only the highest-probability subset inside each
instance support. It requires a small reliable response, not dense foreground
throughout the OBB. Far-background loss acts on the posterior mean and a
distance-to-nearest-OBB weight. Confirmed normal samples use the full image as
reliable background.

## Explicit sample status

- `positive_with_obb`: geometry mean/variance, presence, and far background;
- `confirmed_normal`: only full-image far background;
- `missing_or_unknown`: no DOPC contribution;
- `invalid_annotation`: skipped and counted.

An empty generated annotation is never inferred to be confirmed normal. Status
may be parsed from `annotation_provenance` without changing the strict eight
top-level manifest fields.

## Prohibited paths

Stage 3 contains no per-sample box conversion, projection/fusion path, pixel
BCE/Dice against an OBB raster, thresholded geometry, pixel consistency loss,
or segmentation-probability detach. All configuration values are initial
engineering values and have not been experimentally optimized.
