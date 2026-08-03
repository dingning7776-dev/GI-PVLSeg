"""Floating-point OBB geometry and one-shot homogeneous image transforms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import cv2
import numpy as np
import torch
import torch.nn.functional as torch_functional


Size2D = tuple[int, int]  # (height, width)


@dataclass(frozen=True)
class SpatialTransformSpec:
    """A deterministic transform specification used by a dataset sample."""

    output_size: Size2D = (224, 224)
    horizontal_flip: bool = False
    vertical_flip: bool = False
    rotation_degrees: float = 0.0


@dataclass(frozen=True)
class OBBParameters:
    center_xy: np.ndarray
    major_extent: float
    minor_extent: float
    orientation_double_angle: np.ndarray
    anisotropy: float


def _validate_size(size: Size2D, name: str) -> tuple[float, float]:
    if len(size) != 2 or size[0] <= 0 or size[1] <= 0:
        raise ValueError(f"{name} must be a positive (height, width) pair")
    return float(size[0]), float(size[1])


def identity_matrix() -> np.ndarray:
    return np.eye(3, dtype=np.float64)


def resize_matrix(source_size: Size2D, destination_size: Size2D) -> np.ndarray:
    """Forward pixel-center resize matrix matching align_corners=False."""

    source_h, source_w = _validate_size(source_size, "source_size")
    destination_h, destination_w = _validate_size(destination_size, "destination_size")
    scale_x = destination_w / source_w
    scale_y = destination_h / source_h
    return np.array(
        [
            [scale_x, 0.0, 0.5 * scale_x - 0.5],
            [0.0, scale_y, 0.5 * scale_y - 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def horizontal_flip_matrix(size: Size2D) -> np.ndarray:
    _, width = _validate_size(size, "size")
    return np.array([[-1.0, 0.0, width - 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def vertical_flip_matrix(size: Size2D) -> np.ndarray:
    height, _ = _validate_size(size, "size")
    return np.array([[1.0, 0.0, 0.0], [0.0, -1.0, height - 1.0], [0.0, 0.0, 1.0]])


def rotation_matrix(size: Size2D, angle_degrees: float) -> np.ndarray:
    """Forward OpenCV pixel-space rotation around the output image center."""

    height, width = _validate_size(size, "size")
    center = ((width - 1.0) / 2.0, (height - 1.0) / 2.0)
    affine = cv2.getRotationMatrix2D(center, float(angle_degrees), 1.0)
    matrix = identity_matrix()
    matrix[:2] = affine
    return matrix


def compose_matrices(transforms_in_application_order: Iterable[np.ndarray]) -> np.ndarray:
    cumulative = identity_matrix()
    for transform in transforms_in_application_order:
        transform = np.asarray(transform, dtype=np.float64)
        if transform.shape != (3, 3):
            raise ValueError("Every transform must be 3 x 3")
        cumulative = transform @ cumulative
    return cumulative


def build_transform_matrix(
    source_size: Size2D,
    spec: SpatialTransformSpec,
) -> np.ndarray:
    transforms = [resize_matrix(source_size, spec.output_size)]
    if spec.horizontal_flip:
        transforms.append(horizontal_flip_matrix(spec.output_size))
    if spec.vertical_flip:
        transforms.append(vertical_flip_matrix(spec.output_size))
    if spec.rotation_degrees:
        transforms.append(rotation_matrix(spec.output_size, spec.rotation_degrees))
    return compose_matrices(transforms)


def transform_points(points_xy: np.ndarray | Sequence[Sequence[float]], matrix: np.ndarray) -> np.ndarray:
    points = np.asarray(points_xy, dtype=np.float64)
    if points.shape[-1:] != (2,):
        raise ValueError("points must have a final [x, y] dimension")
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (3, 3):
        raise ValueError("matrix must be 3 x 3")
    flat = points.reshape(-1, 2)
    homogeneous = np.concatenate([flat, np.ones((flat.shape[0], 1))], axis=1)
    transformed = homogeneous @ matrix.T
    transformed = transformed[:, :2] / transformed[:, 2:3]
    return transformed.reshape(points.shape)


def transform_obbs(obbs: Sequence[Sequence[Sequence[float]]], matrix: np.ndarray) -> np.ndarray:
    if len(obbs) == 0:
        return np.empty((0, 4, 2), dtype=np.float64)
    points = np.asarray(obbs, dtype=np.float64)
    if points.ndim != 3 or points.shape[1:] != (4, 2):
        raise ValueError("OBBs must have shape [instances, 4, 2]")
    return transform_points(points, matrix)


def pixel_to_normalized_matrix(size: Size2D) -> np.ndarray:
    """Pixel centers to PyTorch align_corners=False normalized coordinates."""

    height, width = _validate_size(size, "size")
    return np.array(
        [
            [2.0 / width, 0.0, 1.0 / width - 1.0],
            [0.0, 2.0 / height, 1.0 / height - 1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def patch_center_grid_torch(
    image_size: Size2D,
    patch_grid_size: Size2D,
    *,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return [grid_h, grid_w, 2] image-pixel patch centers.

    This is the direct patch-grid counterpart of the Stage 1 pixel-center,
    align_corners=False resize convention.
    """

    image_height, image_width = _validate_size(image_size, "image_size")
    grid_height, grid_width = _validate_size(patch_grid_size, "patch_grid_size")
    x_centers = (
        (torch.arange(int(grid_width), device=device, dtype=dtype) + 0.5)
        * (image_width / grid_width)
        - 0.5
    )
    y_centers = (
        (torch.arange(int(grid_height), device=device, dtype=dtype) + 0.5)
        * (image_height / grid_height)
        - 0.5
    )
    grid_y, grid_x = torch.meshgrid(y_centers, x_centers, indexing="ij")
    return torch.stack((grid_x, grid_y), dim=-1)


def normalized_to_pixel_matrix(size: Size2D) -> np.ndarray:
    return np.linalg.inv(pixel_to_normalized_matrix(size))


def pixel_transform_to_torch_theta(
    forward_pixel_matrix: np.ndarray,
    source_size: Size2D,
    destination_size: Size2D,
) -> np.ndarray:
    """Convert source->destination pixels to affine_grid destination->source theta."""

    forward_pixel_matrix = np.asarray(forward_pixel_matrix, dtype=np.float64)
    destination_normalized_to_pixel = normalized_to_pixel_matrix(destination_size)
    source_pixel_to_normalized = pixel_to_normalized_matrix(source_size)
    destination_to_source = np.linalg.inv(forward_pixel_matrix)
    normalized_map = (
        source_pixel_to_normalized
        @ destination_to_source
        @ destination_normalized_to_pixel
    )
    return normalized_map[:2]


def warp_image_cv2(
    image: np.ndarray,
    forward_pixel_matrix: np.ndarray,
    destination_size: Size2D,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    destination_h, destination_w = _validate_size(destination_size, "destination_size")
    return cv2.warpAffine(
        image,
        np.asarray(forward_pixel_matrix, dtype=np.float64)[:2],
        dsize=(int(destination_w), int(destination_h)),
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def warp_image_torch(
    image: torch.Tensor,
    forward_pixel_matrix: np.ndarray,
    destination_size: Size2D,
    mode: str = "bilinear",
) -> torch.Tensor:
    """CPU/GPU torch warp using exactly the same pixel transform convention."""

    single = image.ndim == 3
    if single:
        image = image.unsqueeze(0)
    if image.ndim != 4:
        raise ValueError("image must be CHW or NCHW")
    source_size = (int(image.shape[-2]), int(image.shape[-1]))
    theta = pixel_transform_to_torch_theta(
        forward_pixel_matrix, source_size, destination_size
    )
    theta_tensor = torch.as_tensor(theta, dtype=image.dtype, device=image.device)
    theta_tensor = theta_tensor.unsqueeze(0).expand(image.shape[0], -1, -1)
    output_shape = (image.shape[0], image.shape[1], destination_size[0], destination_size[1])
    grid = torch_functional.affine_grid(theta_tensor, output_shape, align_corners=False)
    output = torch_functional.grid_sample(
        image,
        grid,
        mode=mode,
        padding_mode="zeros",
        align_corners=False,
    )
    return output[0] if single else output


def canonicalize_corners(corners_xy: Sequence[Sequence[float]]) -> np.ndarray:
    corners = np.asarray(corners_xy, dtype=np.float64)
    if corners.shape != (4, 2):
        raise ValueError("corners must have shape [4, 2]")
    center = corners.mean(axis=0)
    angles = np.arctan2(corners[:, 1] - center[1], corners[:, 0] - center[0])
    ordered = corners[np.argsort(angles)]
    start = int(np.lexsort((ordered[:, 0], ordered[:, 1]))[0])
    return np.roll(ordered, -start, axis=0)


def obb_parameters(corners_xy: Sequence[Sequence[float]]) -> OBBParameters:
    corners = canonicalize_corners(corners_xy)
    center = corners.mean(axis=0)
    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edges, axis=1)
    if np.min(lengths) <= 1e-12:
        raise ValueError("degenerate OBB")
    major_index = int(np.argmax(lengths))
    major_extent = float(lengths[major_index])
    minor_extent = float(np.min(lengths))
    vector = edges[major_index] / major_extent
    theta = float(np.arctan2(vector[1], vector[0]))
    double_angle = np.array([np.cos(2.0 * theta), np.sin(2.0 * theta)], dtype=np.float64)
    anisotropy = (major_extent - minor_extent) / (major_extent + minor_extent + 1e-12)
    return OBBParameters(
        center_xy=center,
        major_extent=major_extent,
        minor_extent=minor_extent,
        orientation_double_angle=double_angle,
        anisotropy=float(anisotropy),
    )
