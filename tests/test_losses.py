from __future__ import annotations

import pytest
import torch

from src.ft_sam3.config import Config
from src.ft_sam3.losses import (
    Sam3FineTuningLoss,
    box_cxcywh_to_xyxy,
    box_xyxy_to_cxcywh,
    dice_loss,
    generalized_box_iou,
    hungarian_match,
    sigmoid_focal_loss,
)


def test_box_conversion_round_trip_preserves_coordinates() -> None:
    boxes = torch.tensor([[0.5, 0.5, 0.4, 0.2], [0.3, 0.7, 0.1, 0.3]])

    round_trip = box_xyxy_to_cxcywh(box_cxcywh_to_xyxy(boxes))

    assert torch.allclose(round_trip, boxes)


def test_generalized_box_iou_is_one_for_identical_boxes_and_negative_for_disjoint() -> None:
    identical = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
    disjoint_a = torch.tensor([[0.0, 0.0, 0.1, 0.1]])
    disjoint_b = torch.tensor([[0.8, 0.8, 1.0, 1.0]])

    same_iou = generalized_box_iou(identical, identical)
    disjoint_iou = generalized_box_iou(disjoint_a, disjoint_b)

    assert same_iou.item() == pytest.approx(1.0)
    assert disjoint_iou.item() < 0


def test_dice_and_focal_losses_reward_better_predictions() -> None:
    target_mask = torch.tensor([[[1.0, 1.0], [0.0, 0.0]]])
    good_mask_logits = torch.tensor([[[8.0, 8.0], [-8.0, -8.0]]])
    bad_mask_logits = -good_mask_logits
    target_class = torch.tensor([[1.0, 0.0]])
    good_class_logits = torch.tensor([[8.0, -8.0]])
    bad_class_logits = -good_class_logits

    assert dice_loss(good_mask_logits, target_mask).item() < dice_loss(bad_mask_logits, target_mask).item()
    assert sigmoid_focal_loss(good_class_logits, target_class).mean().item() < sigmoid_focal_loss(bad_class_logits, target_class).mean().item()


def test_hungarian_match_returns_empty_indices_without_ground_truth() -> None:
    pred_logits = torch.tensor([1.0, 0.5])
    pred_boxes = torch.tensor([[0.0, 0.0, 0.2, 0.2], [0.7, 0.7, 1.0, 1.0]])
    gt_boxes = torch.zeros(0, 4)

    pred_idx, gt_idx = hungarian_match(pred_logits, pred_boxes, gt_boxes)

    assert pred_idx.numel() == 0
    assert gt_idx.numel() == 0


def test_hungarian_match_prefers_spatially_aligned_predictions() -> None:
    pred_logits = torch.tensor([8.0, 8.0])
    pred_boxes = torch.tensor([[0.0, 0.0, 0.2, 0.2], [0.8, 0.8, 1.0, 1.0]])
    gt_boxes = torch.tensor([[0.1, 0.1, 0.2, 0.2], [0.9, 0.9, 0.2, 0.2]])

    pred_idx, gt_idx = hungarian_match(pred_logits, pred_boxes, gt_boxes)

    assert pred_idx.tolist() == [0, 1]
    assert gt_idx.tolist() == [0, 1]


def test_fine_tuning_loss_returns_zero_when_batch_has_no_valid_targets() -> None:
    criterion = Sam3FineTuningLoss(Config())

    losses = criterion(
        pred_logits=torch.zeros(1, 2),
        pred_boxes=torch.zeros(1, 2, 4),
        pred_masks=torch.zeros(1, 2, 4, 4),
        gt_boxes=torch.zeros(1, 1, 4),
        gt_masks=torch.zeros(1, 1, 4, 4),
        gt_class_ids=torch.zeros(1, 1, dtype=torch.long),
        valid_mask=torch.zeros(1, 1, dtype=torch.bool),
    )

    assert all(value.item() == pytest.approx(0.0) for value in losses.values())


def test_fine_tuning_loss_is_lower_for_better_predictions() -> None:
    cfg = Config()
    cfg.train.loss_mask_weight = 1.0
    cfg.train.loss_dice_weight = 1.0
    cfg.train.loss_box_weight = 1.0
    cfg.train.loss_giou_weight = 1.0
    cfg.train.loss_class_weight = 1.0
    criterion = Sam3FineTuningLoss(cfg)

    gt_boxes = torch.tensor([[[0.5, 0.5, 0.5, 0.5]]])
    gt_masks = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])
    gt_class_ids = torch.zeros(1, 1, dtype=torch.long)
    valid_mask = torch.tensor([[True]])

    good_losses = criterion(
        pred_logits=torch.tensor([[8.0]]),
        pred_boxes=box_cxcywh_to_xyxy(gt_boxes),
        pred_masks=torch.tensor([[[[8.0, 8.0], [-8.0, -8.0]]]]),
        gt_boxes=gt_boxes,
        gt_masks=gt_masks,
        gt_class_ids=gt_class_ids,
        valid_mask=valid_mask,
    )
    bad_losses = criterion(
        pred_logits=torch.tensor([[-8.0]]),
        pred_boxes=torch.tensor([[[0.0, 0.0, 0.1, 0.1]]]),
        pred_masks=torch.tensor([[[[-8.0, -8.0], [8.0, 8.0]]]]),
        gt_boxes=gt_boxes,
        gt_masks=gt_masks,
        gt_class_ids=gt_class_ids,
        valid_mask=valid_mask,
    )

    assert good_losses["loss_total"].item() < bad_losses["loss_total"].item()