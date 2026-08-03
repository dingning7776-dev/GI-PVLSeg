# GI-PVLSeg Phase 1 protocol

## Scope and immutable baseline

GI-PVLSeg is developed from MedCLIPSeg commit
`31d222078d799e5de190def61819d3466118d554` on the independent branch
`feature/gi-pvlseg`. Phase 1 defines only the research protocol, annotation
schema, offline OBB conversion, data loaders, coordinate transforms, and CPU
tests. It does not implement or connect a model, criterion, optimizer, training
loop, checkpoint, CUDA path, GI-PVL, DOPC, or ULSG.

The original MedCLIPSeg sources are immutable. In particular,
`train.py`, `test.py`, `trainers/`, the existing dataset loader, and
`configs/BUSI.yaml` must remain byte-identical to the baseline.

### Baseline SHA256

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

## Method-boundary contract

The following requirements are architectural invariants for later phases:

1. OBB annotations never enter `model.forward`.
2. OBB annotations never become an Attention Mask or hard feature mask.
3. Only an independent training criterion may consume OBB metadata.
4. DOPC will use differentiable geometric moments over a distribution of
   stochastic masks. It must not contain M2O max projection, minimum fusion, or
   inverse affine reconstruction.
5. Center and extent will use tolerance bands, not exact equality regression.
6. Orientation will use `(cos(2 theta), sin(2 theta))` and will be disabled for
   low-anisotropy instances.
7. Confidence calibration must contain an explicit anti-variance-inflation
   term or bounded variance parameterization, so variance cannot grow without
   cost to hide confidently wrong far-background attention.
8. The UniMedCLIP vision and text encoder freezing policy remains unchanged.
9. Inference accepts Image + Text only.

These constraints are documented in Phase 1 but intentionally not implemented
here.

## Split-first offline conversion

Pixel annotations may be opened only by `tools/generate_simulated_obb.py` and
only after train/validation/test membership has been frozen. The generator:

- derives each instance with `findContours`, `minAreaRect`, and `boxPoints`;
- preserves floating-point coordinates in original image space;
- emits no pixel annotation, Point, AABB prompt, Circle, or Scribble;
- records empty annotations, missing files, and degenerate contours inside
  `annotation_provenance`;
- processes inputs in sorted order with an explicit seed.

The weak-training process must be able to run when every pixel-annotation
directory is absent or unmounted.

## Weak manifest schema

The only allowed top-level fields are:

```text
sample_id
image_path
text
obb_corners
original_width
original_height
split
annotation_provenance
```

No aliases are accepted. Fields referring to masks, labels, GT, ground truth,
or segmentation are rejected recursively by `tools/audit_gi_manifest.py`.

`obb_corners` is a list of instances. Each instance contains four floating
point `[x, y]` coordinates in the original image coordinate system, where
integer coordinates identify pixel centers.

`annotation_provenance` contains two records:

```json
{
  "obb": {
    "source": "simulated_from_pixel_annotation",
    "generator": "tools/generate_simulated_obb.py",
    "version": 1,
    "seed": 137,
    "split_frozen": true,
    "source_sha256": "...",
    "status": "ok",
    "contours_found": 1,
    "instances_emitted": 1,
    "issues": []
  },
  "text": {
    "source": "clinical",
    "reference": "de-identified report identifier",
    "verified_pixel_annotation_independent": true,
    "derived_attributes": ["class", "location"]
  }
}
```

Allowed text sources are `clinical`, `image-only`, `obb`, and `template`.
Unknown or missing provenance is blocked. Existing BUSI descriptions are not
approved by default; they require a separate source audit. Text derived from
pixel annotations, including shape, boundary, area, or instance-count
descriptions, is prohibited. OBB-derived text may use only coarse class,
location, extent, and orientation information.

## Coordinate convention

All coordinates are floating-point pixel-center coordinates. A resize from
`(W, H)` to `(W', H')` uses the `align_corners=False` half-pixel map

```text
x' = (x + 0.5) * W' / W - 0.5
y' = (y + 0.5) * H' / H - 0.5
```

Resize, horizontal flip, vertical flip, and rotation are accumulated as one
forward `3 x 3` homogeneous matrix. Original OBB corners are multiplied by
that matrix once; no intermediate integer rounding is allowed. Images are
warped once to the final output grid.

## Phase separation

- `GIWeakDataset`: train only; Image + Text + OBB metadata; never pixel GT.
- `GIEvalDataset`: validation/test only; Image + Text + pixel GT; no training
  phase is accepted.
- A later model forward path: Image + Text only.
- A later criterion: model outputs + OBB metadata only.

## Promotion gate for Phase 2

Phase 2 is blocked until all CPU tests pass, the manifest provenance audit has
no blocked training samples, original source hashes remain unchanged, and the
user explicitly approves continuation.
