"""Image occlusion maps must preserve input data and cover the full image."""
import unittest

import numpy as np

from luoshi_env.occlusion import (
    aggregate_patches,
    occluded_images,
    patch_coordinates,
)


class OcclusionTests(unittest.TestCase):
    def test_grid_covers_nondivisible_right_and_bottom_edges(self):
        shape = (33, 47, 3)
        size = 16
        coordinates = patch_coordinates(shape, size=size, stride=8)
        coverage = np.zeros(shape[:2], dtype=np.int32)
        self.assertEqual(len(coordinates), len(set(coordinates)))
        self.assertIn((17, 31), coordinates)
        for y, x in coordinates:
            self.assertGreaterEqual(y, 0)
            self.assertGreaterEqual(x, 0)
            self.assertLessEqual(y + size, shape[0])
            self.assertLessEqual(x + size, shape[1])
            coverage[y:y + size, x:x + size] += 1
        self.assertTrue(np.all(coverage > 0))

    def test_overlapping_scores_are_averaged_for_each_metric(self):
        heat = aggregate_patches(
            [[2., 10.], [4., 30.]], [(0, 0), (0, 1)], (2, 3, 3), size=2)
        expected = np.array([
            [[2., 3., 4.], [2., 3., 4.]],
            [[10., 20., 30.], [10., 20., 30.]],
        ])
        np.testing.assert_allclose(heat, expected)
        self.assertEqual(heat.shape, (2, 2, 3))

    def test_uncovered_pixels_are_not_silently_filled(self):
        with self.assertRaisesRegex(ValueError, 'uncovered'):
            aggregate_patches([[1.]], [(0, 0)], (3, 3, 3), size=2)

    def test_uniform_image_is_unchanged_by_both_replacements(self):
        image = np.broadcast_to(
            np.array([13, 75, 173], dtype=np.uint8), (33, 47, 3)).copy()
        coordinates = patch_coordinates(image.shape)
        for fill in ('mean', 'blur'):
            with self.subTest(fill=fill):
                variants = occluded_images(image, coordinates, fill)
                self.assertEqual(variants.dtype, np.uint8)
                np.testing.assert_array_equal(
                    variants, np.broadcast_to(image, variants.shape))

    def test_variants_do_not_modify_or_alias_the_original(self):
        image = np.random.default_rng(43).integers(
            0, 256, size=(33, 47, 3), dtype=np.uint8)
        before = image.copy()
        image.setflags(write=False)
        for fill in ('mean', 'blur'):
            with self.subTest(fill=fill):
                variants = occluded_images(image, [(1, 2)], fill, size=16)
                self.assertFalse(np.shares_memory(variants, image))
                np.testing.assert_array_equal(variants[0], before)
                np.testing.assert_array_equal(image, before)
                changed = np.any(variants[1] != before, axis=-1)
                self.assertTrue(changed[1:17, 2:18].any())
                changed[1:17, 2:18] = False
                self.assertFalse(changed.any())
                variants[1, 0, 0] = 0
                np.testing.assert_array_equal(variants[0], before)
                np.testing.assert_array_equal(image, before)


if __name__ == '__main__':
    unittest.main()
