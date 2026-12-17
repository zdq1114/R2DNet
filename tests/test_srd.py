from __future__ import annotations

import unittest

import numpy as np
import torch

from r2dnet.config import (
    DataConfig,
    RegionSegmentationConfig,
    SemanticRegionDiffusionConfig,
)
from r2dnet.criterion import (
    SRDTrainingCriterion,
    coarse_labels_to_seeds,
    probability_smoothness,
)
from r2dnet.modeling import SemanticRegionDiffusion
from r2dnet.regions import (
    RegionSegmenter,
    available_region_segmenters,
    canonicalize_region_map,
    masks_to_region_map,
)
from r2dnet.seed_generation import (
    RegionSeedGenerator,
    erode_regions,
    filter_regions_by_nearest_class,
)
from r2dnet.target4 import (
    TARGET4_IGNORE,
    metrics_from_confusion,
    prediction_indices_to_target4,
    target4_confusion,
)


class SRDTests(unittest.TestCase):
    def test_all_region_backends_are_registered(self) -> None:
        self.assertEqual(set(available_region_segmenters()), {"fastslic"})

    def test_overlapping_masks_become_dense_connected_regions(self) -> None:
        masks = np.zeros((2, 6, 6), dtype=bool)
        masks[0, 1:5, 1:5] = True
        masks[1, 2:4, 2:4] = True
        regions = masks_to_region_map(
            masks,
            (6, 6),
            scores=np.asarray([0.8, 0.9]),
            min_area=1,
            max_regions=2,
        )
        self.assertEqual(regions.shape, (6, 6))
        self.assertTrue(np.issubdtype(regions.dtype, np.integer))
        self.assertEqual(regions.min(), 0)
        self.assertGreaterEqual(np.unique(regions).size, 3)

    def test_target4_reclassification_and_metrics(self) -> None:
        prediction = np.asarray([[0, 1, 2], [3, 4, 0]], dtype=np.uint8)
        raw_codes = [11, 12, 21, 41, 71]
        target = prediction_indices_to_target4(prediction, raw_codes)
        expected = np.asarray([[3, TARGET4_IGNORE, 0], [1, 2, 3]], dtype=np.uint8)
        np.testing.assert_array_equal(target, expected)
        reference = expected.copy()
        reference[0, 1] = TARGET4_IGNORE
        confusion = target4_confusion(target, reference)
        metrics = metrics_from_confusion(confusion)
        self.assertEqual(metrics["evaluated_pixel_count"], 5)
        self.assertEqual(metrics["pixel_accuracy"], 1.0)
        self.assertEqual(metrics["mean_iou"], 1.0)

    def test_region_erosion_keeps_only_region_center(self) -> None:
        regions = np.zeros((7, 7), dtype=np.int64)
        eroded = erode_regions(regions, np.asarray([True]), radius=2)
        expected = np.zeros((7, 7), dtype=bool)
        expected[2:5, 2:5] = True
        np.testing.assert_array_equal(eroded, expected)

    def test_region_seed_generator_accepts_replaceable_backend(self) -> None:
        class DummySegmenter(RegionSegmenter):
            def segment(self, spectral_image: np.ndarray) -> np.ndarray:
                height, width = spectral_image.shape[:2]
                regions = np.full((height, width), 10, dtype=np.int32)
                regions[:, width // 2 :] = 20
                return regions

        data_config = DataConfig(
            input_bands=4,
            image_mean=[0.0] * 4,
            image_std=[1.0] * 4,
        )
        region_config = RegionSegmentationConfig(backend="unused", erosion_radius=0)
        generator = RegionSeedGenerator(
            num_classes=2,
            ignore_index=-100,
            data_config=data_config,
            region_config=region_config,
            segmenter=DummySegmenter(),
        )
        output = generator(torch.zeros(1, 4, 8, 8), torch.zeros(1, 8, 8, dtype=torch.long))
        training_seeds = generator.generate_seeds(
            torch.zeros(1, 4, 8, 8), torch.zeros(1, 8, 8, dtype=torch.long)
        )
        self.assertEqual(set(output.regions.unique().tolist()), {0, 1})
        self.assertTrue(torch.equal(output.original_regions, output.regions))
        self.assertTrue(output.seeds.eq(0).all())
        self.assertTrue(torch.equal(training_seeds, output.seeds))

    def test_region_map_contract_rejects_invalid_backend_output(self) -> None:
        with self.assertRaises(TypeError):
            canonicalize_region_map(np.zeros((4, 4), dtype=np.float32), (4, 4))

    def test_superpixel_filter_requires_nearest_region_class_agreement(self) -> None:
        features = np.asarray([[0.0, 0.0], [4.0, 4.0], [0.1, 0.1]])
        classes = np.asarray([0, 1, 0])
        accepted, nearest, _ = filter_regions_by_nearest_class(features, classes, -100)
        np.testing.assert_array_equal(nearest, [2, 2, 0])
        np.testing.assert_array_equal(accepted, [True, False, True])

    def test_seed_sampling_is_sparse_and_avoids_class_boundary(self) -> None:
        labels = torch.zeros(1, 32, 32, dtype=torch.long)
        labels[:, :, 16:] = 1
        seeds = coarse_labels_to_seeds(
            labels,
            num_classes=2,
            ignore_index=-100,
            stride=4,
            boundary_radius=2,
        )
        self.assertGreater(seeds.ne(-100).sum().item(), 0)
        self.assertLess(seeds.ne(-100).sum().item(), labels.numel())
        self.assertTrue(seeds[:, :, 14:18].eq(-100).all())
        self.assertEqual(set(seeds[seeds.ne(-100)].tolist()), {0, 1})

    def test_srd_shapes_preserve_seeds_and_strategy_has_gradients(self) -> None:
        torch.manual_seed(0)
        config = SemanticRegionDiffusionConfig(
            diffusion_steps=3,
            base_radius=2,
            seed_stride=4,
            seed_boundary_radius=1,
        )
        labels = torch.zeros(2, 24, 24, dtype=torch.long)
        labels[:, :, 12:] = 1
        seeds = coarse_labels_to_seeds(
            labels,
            num_classes=3,
            ignore_index=-100,
            stride=config.seed_stride,
            boundary_radius=config.seed_boundary_radius,
        )
        probabilities = torch.randn(2, 3, 24, 24).softmax(dim=1)
        diffuser = SemanticRegionDiffusion(3, config)
        output = diffuser(probabilities, seeds, -100)
        self.assertEqual(output.pseudo_labels.shape, seeds.shape)
        self.assertEqual(output.gates.shape, probabilities.shape)
        self.assertTrue(torch.equal(output.pseudo_labels[seeds.ne(-100)], seeds[seeds.ne(-100)]))
        self.assertTrue(torch.all(output.coverage >= seeds.ne(-100).flatten(1).float().mean(1)))

        criterion = SRDTrainingCriterion(config, -100)
        loss = criterion.strategy_loss(output, probabilities, seeds)["loss_srd_total"]
        loss.backward()
        self.assertTrue(all(parameter.grad is not None for parameter in diffuser.parameters()))
        self.assertTrue(torch.isfinite(loss))

    def test_srd_fixed_threshold_and_class_mean_modes(self) -> None:
        probabilities = torch.tensor(
            [[
                [[0.8, 0.6], [0.4, 0.2]],
                [[0.2, 0.4], [0.6, 0.8]],
            ]],
            dtype=torch.float32,
        )
        seeds = torch.tensor([[[0, -100], [-100, 1]]])

        fixed = SemanticRegionDiffusion(
            2,
            SemanticRegionDiffusionConfig(
                diffusion_steps=1,
                base_radius=1,
                threshold_mode="fixed",
                fixed_threshold=0.5,
            ),
        )
        fixed_output = fixed(probabilities, seeds, -100)
        self.assertFalse(fixed.learns_threshold)
        self.assertTrue(
            torch.equal(fixed_output.thresholds, torch.full((1, 2), 0.5))
        )

        class_mean = SemanticRegionDiffusion(
            2,
            SemanticRegionDiffusionConfig(
                diffusion_steps=1,
                base_radius=1,
                threshold_mode="class_mean",
            ),
        )
        mean_output = class_mean(probabilities, seeds, -100)
        self.assertFalse(class_mean.learns_threshold)
        self.assertTrue(
            torch.allclose(mean_output.thresholds, probabilities.flatten(2).mean(-1))
        )

    def test_patch_scope_removes_adjacency_but_keeps_seeded_classes_only(self) -> None:
        probabilities = torch.full((1, 3, 5, 5), 0.05)
        probabilities[:, 0, 0, 0] = 0.9
        probabilities[:, 0, 4, 4] = 0.9
        seeds = torch.full((1, 5, 5), -100, dtype=torch.long)
        seeds[:, 0, 0] = 0
        diffuser = SemanticRegionDiffusion(
            3,
            SemanticRegionDiffusionConfig(
                diffusion_steps=1,
                base_radius=1,
                threshold_mode="fixed",
                fixed_threshold=0.5,
                diffusion_scope="patch",
            ),
        )
        output = diffuser(probabilities, seeds, -100)
        self.assertTrue(output.eligible[:, 0].all())
        self.assertFalse(output.eligible[:, 1:].any())
        self.assertEqual(output.pseudo_labels[0, 4, 4].item(), 0)

    def test_smoothness_is_zero_for_spatially_constant_probabilities(self) -> None:
        probabilities = torch.full((2, 3, 8, 8), 1 / 3)
        self.assertEqual(probability_smoothness(probabilities).item(), 0.0)


if __name__ == "__main__":
    unittest.main()
