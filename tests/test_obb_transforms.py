from __future__ import annotations

import itertools
import unittest

import cv2
import numpy as np
import torch

from utils.obb_geometry import (
    SpatialTransformSpec,
    build_transform_matrix,
    canonicalize_corners,
    compose_matrices,
    horizontal_flip_matrix,
    identity_matrix,
    normalized_to_pixel_matrix,
    obb_parameters,
    pixel_to_normalized_matrix,
    pixel_transform_to_torch_theta,
    patch_center_grid_torch,
    resize_matrix,
    rotation_matrix,
    transform_obbs,
    transform_points,
    vertical_flip_matrix,
    warp_image_cv2,
    warp_image_torch,
)


class TestOBBTransforms(unittest.TestCase):
    def test_identity(self) -> None:
        matrix = build_transform_matrix(
            (91, 173), SpatialTransformSpec(output_size=(91, 173))
        )
        np.testing.assert_allclose(matrix, identity_matrix(), atol=1e-12)
        corners = np.array([[1.25, 3.5], [8.0, 3.5], [8.0, 9.0], [1.25, 9.0]])
        np.testing.assert_allclose(transform_points(corners, matrix), corners, atol=1e-12)

    def test_non_square_resize_to_224_has_half_pixel_boundaries(self) -> None:
        matrix = resize_matrix((100, 200), (224, 224))
        source_boundaries = np.array([[-0.5, -0.5], [199.5, 99.5]])
        expected = np.array([[-0.5, -0.5], [223.5, 223.5]])
        np.testing.assert_allclose(
            transform_points(source_boundaries, matrix), expected, atol=1e-12
        )

    def test_patch_center_grid_uses_align_corners_false_pixel_centers(self) -> None:
        grid = patch_center_grid_torch((64, 32), (4, 2), dtype=torch.float64)
        self.assertEqual(tuple(grid.shape), (4, 2, 2))
        torch.testing.assert_close(
            grid[0, 0], torch.tensor([7.5, 7.5], dtype=torch.float64)
        )
        torch.testing.assert_close(
            grid[-1, -1], torch.tensor([23.5, 55.5], dtype=torch.float64)
        )

    def test_horizontal_and_vertical_flip(self) -> None:
        size = (11, 17)
        points = np.array([[0.0, 0.0], [16.0, 10.0], [4.5, 7.25]])
        horizontal = transform_points(points, horizontal_flip_matrix(size))
        vertical = transform_points(points, vertical_flip_matrix(size))
        np.testing.assert_allclose(horizontal[:, 0], 16.0 - points[:, 0])
        np.testing.assert_allclose(horizontal[:, 1], points[:, 1])
        np.testing.assert_allclose(vertical[:, 0], points[:, 0])
        np.testing.assert_allclose(vertical[:, 1], 10.0 - points[:, 1])

    def test_ninety_degree_rotation_and_inverse(self) -> None:
        size = (21, 21)
        matrix = rotation_matrix(size, 90.0)
        points = np.array([[15.0, 10.0], [10.0, 5.0], [3.0, 17.0]])
        restored = transform_points(
            transform_points(points, matrix), np.linalg.inv(matrix)
        )
        np.testing.assert_allclose(restored, points, atol=1e-10)
        cv_points = cv2.transform(points[None].astype(np.float64), matrix[:2])[0]
        np.testing.assert_allclose(transform_points(points, matrix), cv_points, atol=1e-10)

    def test_arbitrary_rotation_round_trip(self) -> None:
        matrix = rotation_matrix((224, 224), 23.75)
        points = np.array([[11.2, 37.8], [120.5, 8.25], [202.1, 180.9]])
        transformed = transform_points(points, matrix)
        restored = transform_points(transformed, np.linalg.inv(matrix))
        np.testing.assert_allclose(restored, points, atol=1e-10)

    def test_corner_order_does_not_change_geometry(self) -> None:
        rectangle = cv2.boxPoints(((47.5, 31.25), (34.0, 10.0), 28.0)).astype(np.float64)
        reference = obb_parameters(rectangle)
        for permutation in itertools.permutations(range(4)):
            parameters = obb_parameters(rectangle[list(permutation)])
            np.testing.assert_allclose(parameters.center_xy, reference.center_xy, atol=1e-10)
            self.assertAlmostEqual(parameters.major_extent, reference.major_extent, places=9)
            self.assertAlmostEqual(parameters.minor_extent, reference.minor_extent, places=9)
            np.testing.assert_allclose(
                parameters.orientation_double_angle,
                reference.orientation_double_angle,
                atol=1e-9,
            )
            self.assertAlmostEqual(parameters.anisotropy, reference.anisotropy, places=9)

    def test_original_corners_are_transformed_once_without_rounding(self) -> None:
        source_size = (83, 151)
        destination_size = (224, 224)
        corners = np.array(
            [[[10.125, 9.875], [72.625, 14.25], [70.75, 42.5], [8.25, 38.125]]]
        )
        transforms = [
            resize_matrix(source_size, destination_size),
            horizontal_flip_matrix(destination_size),
            vertical_flip_matrix(destination_size),
            rotation_matrix(destination_size, 17.3),
        ]
        cumulative = compose_matrices(transforms)
        direct = transform_obbs(corners, cumulative)
        sequential_float = corners.copy()
        for transform in transforms:
            sequential_float = transform_points(sequential_float, transform)
        np.testing.assert_allclose(direct, sequential_float, atol=1e-10)
        self.assertFalse(np.allclose(direct, np.round(direct)))

    def test_align_corners_false_normalized_half_pixel_semantics(self) -> None:
        size = (37, 91)
        to_normalized = pixel_to_normalized_matrix(size)
        boundaries = np.array([[-0.5, -0.5], [90.5, 36.5], [0.0, 0.0]])
        normalized = transform_points(boundaries, to_normalized)
        np.testing.assert_allclose(normalized[0], [-1.0, -1.0], atol=1e-12)
        np.testing.assert_allclose(normalized[1], [1.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(
            transform_points(normalized, normalized_to_pixel_matrix(size)),
            boundaries,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            normalized[2], [-1.0 + 1.0 / 91.0, -1.0 + 1.0 / 37.0], atol=1e-12
        )

    def test_opencv_forward_and_pytorch_inverse_coordinate_conventions(self) -> None:
        source_size = (37, 91)
        spec = SpatialTransformSpec(
            output_size=(224, 224),
            horizontal_flip=True,
            vertical_flip=True,
            rotation_degrees=17.3,
        )
        forward = build_transform_matrix(source_size, spec)
        source_points = np.array([[0.0, 0.0], [45.0, 18.0], [90.0, 36.0], [13.2, 30.1]])
        destination_points = transform_points(source_points, forward)
        source_normalized = transform_points(
            source_points, pixel_to_normalized_matrix(source_size)
        )
        destination_normalized = transform_points(
            destination_points, pixel_to_normalized_matrix(spec.output_size)
        )
        theta = pixel_transform_to_torch_theta(forward, source_size, spec.output_size)
        theta_h = identity_matrix()
        theta_h[:2] = theta
        mapped_back = transform_points(destination_normalized, theta_h)
        np.testing.assert_allclose(mapped_back, source_normalized, atol=1e-10)

    def test_opencv_and_torch_nearest_horizontal_flip_match(self) -> None:
        size = (9, 13)
        image = np.arange(size[0] * size[1], dtype=np.float32).reshape(size)
        matrix = horizontal_flip_matrix(size)
        cv_output = warp_image_cv2(image, matrix, size, interpolation=cv2.INTER_NEAREST)
        torch_output = warp_image_torch(
            torch.from_numpy(image)[None], matrix, size, mode="nearest"
        )[0].numpy()
        np.testing.assert_array_equal(cv_output, torch_output)

    def test_canonicalization_is_stable(self) -> None:
        corners = np.array([[5.0, 5.0], [1.0, 1.0], [5.0, 1.0], [1.0, 5.0]])
        canonical = canonicalize_corners(corners)
        np.testing.assert_allclose(canonical[0], [1.0, 1.0])
        self.assertEqual(canonical.shape, (4, 2))


if __name__ == "__main__":
    unittest.main()
