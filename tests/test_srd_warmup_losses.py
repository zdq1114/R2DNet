from __future__ import annotations

import unittest

import torch
import torch.nn.functional as F

from r2dnet.config import SemanticRegionDiffusionConfig
from r2dnet.criterion import SRDTrainingCriterion


class SRDWarmupLossTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ignore_index = -100
        self.criterion = SRDTrainingCriterion(
            SemanticRegionDiffusionConfig(), self.ignore_index
        )

    def test_coarse_ce_matches_plain_cross_entropy(self) -> None:
        logits = torch.randn(2, 4, 8, 8, requires_grad=True)
        labels = torch.randint(0, 4, (2, 8, 8))
        labels[0, :2, :2] = self.ignore_index
        losses = self.criterion.coarse_label_ce_loss(logits, labels)
        expected = F.cross_entropy(
            logits, labels, ignore_index=self.ignore_index
        )
        self.assertTrue(torch.allclose(losses["loss_seg_total"], expected))
        self.assertEqual(float(losses["loss_smooth"]), 0.0)

    def test_reliable_region_mce_uses_only_valid_pixels(self) -> None:
        logits = torch.randn(2, 4, 8, 8, requires_grad=True)
        labels = torch.full((2, 8, 8), self.ignore_index, dtype=torch.long)
        labels[:, 2:5, 3:7] = torch.randint(0, 4, (2, 3, 4))
        losses = self.criterion.reliable_region_mce_loss(logits, labels)
        per_pixel = F.cross_entropy(
            logits,
            labels,
            ignore_index=self.ignore_index,
            reduction="none",
        )
        expected = per_pixel[labels.ne(self.ignore_index)].mean()
        self.assertTrue(torch.allclose(losses["loss_seg_total"], expected))
        self.assertEqual(float(losses["loss_smooth"]), 0.0)

    def test_empty_reliable_mask_is_finite_zero(self) -> None:
        logits = torch.randn(1, 4, 4, 4, requires_grad=True)
        labels = torch.full((1, 4, 4), self.ignore_index, dtype=torch.long)
        loss = self.criterion.reliable_region_mce_loss(
            logits, labels
        )["loss_seg_total"]
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(loss), 0.0)
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_reliable_region_mce_can_include_smoothness(self) -> None:
        config = SemanticRegionDiffusionConfig(
            smoothness_weight=0.1,
            reliable_mce_include_smoothness=True,
        )
        criterion = SRDTrainingCriterion(config, self.ignore_index)
        logits = torch.randn(2, 4, 8, 8, requires_grad=True)
        labels = torch.randint(0, 4, (2, 8, 8))
        labels[:, ::2] = self.ignore_index
        losses = criterion.reliable_region_mce_loss(logits, labels)
        expected = losses["loss_reliable_mce"] + 0.1 * losses["loss_smooth"]
        self.assertTrue(torch.allclose(losses["loss_seg_total"], expected))
        self.assertGreater(float(losses["loss_smooth"]), 0.0)

    def test_joint_loss_contains_coarse_reliable_and_smooth_terms(self) -> None:
        config = SemanticRegionDiffusionConfig(
            coarse_ce_weight=1.0,
            reliable_mce_weight=1.0,
            smoothness_weight=0.1,
        )
        criterion = SRDTrainingCriterion(config, self.ignore_index)
        logits = torch.randn(2, 4, 8, 8, requires_grad=True)
        coarse = torch.randint(0, 4, (2, 8, 8))
        reliable = coarse.clone()
        reliable[:, ::2] = self.ignore_index

        losses = criterion.coarse_reliable_segmentation_loss(
            logits, coarse, reliable
        )
        expected = (
            losses["loss_coarse_ce"]
            + losses["loss_reliable_mce"]
            + 0.1 * losses["loss_smooth"]
        )
        self.assertTrue(torch.allclose(losses["loss_seg_total"], expected))
        losses["loss_seg_total"].backward()
        self.assertTrue(torch.isfinite(logits.grad).all())


if __name__ == "__main__":
    unittest.main()
