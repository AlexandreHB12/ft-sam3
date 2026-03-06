"""Loss functions for SAM3 fine-tuning.

We follow the DETR-style training protocol:
  1. **Hungarian matching** finds the optimal 1-to-1 assignment between the
     model's ``num_queries`` predictions and the ground-truth instances.
  2. Losses are computed only on matched pairs.

Loss components:
  - **Focal / BCE classification loss** on ``pred_logits``.
  - **L1 + GIoU box loss** on ``pred_boxes``.
  - **BCE + Dice mask loss** on ``pred_masks``.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import Tensor

from .config import Config


# ======================================================================
# Utilities
# ======================================================================

def box_cxcywh_to_xyxy(boxes: Tensor) -> Tensor:
    cx, cy, w, h = boxes.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)


def box_xyxy_to_cxcywh(boxes: Tensor) -> Tensor:
    x0, y0, x1, y1 = boxes.unbind(-1)
    return torch.stack([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0], dim=-1)


def generalized_box_iou(boxes1: Tensor, boxes2: Tensor) -> Tensor:
    """Compute GIoU between two sets of boxes in xyxy format.

    Returns:
        Tensor of shape ``(N, M)`` with GIoU values in ``[-1, 1]``.
    """
    inter_x0 = torch.max(boxes1[:, None, 0], boxes2[None, :, 0])
    inter_y0 = torch.max(boxes1[:, None, 1], boxes2[None, :, 1])
    inter_x1 = torch.min(boxes1[:, None, 2], boxes2[None, :, 2])
    inter_y1 = torch.min(boxes1[:, None, 3], boxes2[None, :, 3])
    inter = (inter_x1 - inter_x0).clamp(min=0) * (inter_y1 - inter_y0).clamp(min=0)

    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    union = area1[:, None] + area2[None, :] - inter

    iou = inter / union.clamp(min=1e-8)

    encl_x0 = torch.min(boxes1[:, None, 0], boxes2[None, :, 0])
    encl_y0 = torch.min(boxes1[:, None, 1], boxes2[None, :, 1])
    encl_x1 = torch.max(boxes1[:, None, 2], boxes2[None, :, 2])
    encl_y1 = torch.max(boxes1[:, None, 3], boxes2[None, :, 3])
    encl_area = (encl_x1 - encl_x0) * (encl_y1 - encl_y0)

    return iou - (encl_area - union) / encl_area.clamp(min=1e-8)


def dice_loss(pred: Tensor, target: Tensor) -> Tensor:
    """Sigmoid-based dice loss. `pred` is raw logits, `target` is binary."""
    pred = pred.sigmoid().flatten(1)
    target = target.flatten(1).float()
    numerator = 2 * (pred * target).sum(-1)
    denominator = pred.sum(-1) + target.sum(-1)
    return 1 - (numerator + 1) / (denominator + 1)


def sigmoid_focal_loss(
    pred: Tensor,
    target: Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> Tensor:
    """Focal loss for classification."""
    prob = pred.sigmoid()
    ce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
    p_t = prob * target + (1 - prob) * (1 - target)
    alpha_t = alpha * target + (1 - alpha) * (1 - target)
    loss = alpha_t * (1 - p_t) ** gamma * ce
    return loss.mean(-1)


# ======================================================================
# Hungarian matching
# ======================================================================


@torch.no_grad()
def hungarian_match(
    pred_logits: Tensor,   # (Q,)
    pred_boxes: Tensor,    # (Q, 4) xyxy
    gt_boxes: Tensor,      # (M, 4) cxcywh
) -> tuple[Tensor, Tensor]:
    """Compute optimal bipartite matching for a single image.

    Returns:
        ``(pred_indices, gt_indices)`` — matched index pairs.
    """
    n_gt = gt_boxes.shape[0]
    if n_gt == 0:
        return (
            torch.empty(0, dtype=torch.long, device=pred_logits.device),
            torch.empty(0, dtype=torch.long, device=pred_logits.device),
        )

    # Class cost: negative logit for the target class
    out_prob = pred_logits.sigmoid()  # (Q,)
    # For vocabulary-based scoring, the pred_logits already represent a
    # per-class score if multi-class, but in SAM3 they're a single scalar
    # from dot-product scoring.  We treat high scores as "object present".
    cost_class = -out_prob.unsqueeze(1).expand(-1, n_gt)  # (Q, M)

    # Box cost
    gt_boxes_xyxy = box_cxcywh_to_xyxy(gt_boxes)
    cost_l1 = torch.cdist(pred_boxes, gt_boxes_xyxy, p=1)  # (Q, M)
    cost_giou = -generalized_box_iou(pred_boxes, gt_boxes_xyxy)  # (Q, M)

    # Total cost
    cost = 2.0 * cost_class + 5.0 * cost_l1 + 2.0 * cost_giou
    cost = cost.cpu().numpy()

    row_ind, col_ind = linear_sum_assignment(cost)
    return (
        torch.as_tensor(row_ind, dtype=torch.long, device=pred_logits.device),
        torch.as_tensor(col_ind, dtype=torch.long, device=pred_logits.device),
    )


# ======================================================================
# Combined loss
# ======================================================================


class Sam3FineTuningLoss(torch.nn.Module):
    """Aggregated loss for SAM3 fine-tuning."""

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.cfg = config
        self.num_classes = config.vocab.num_classes

    def forward(
        self,
        pred_logits: Tensor,   # (B, Q)
        pred_boxes: Tensor,    # (B, Q, 4) xyxy
        pred_masks: Tensor,    # (B, Q, H, W)
        gt_boxes: Tensor,      # (B, M, 4) cxcywh normalised
        gt_masks: Tensor,      # (B, M, H_gt, W_gt)
        gt_class_ids: Tensor,  # (B, M)
        valid_mask: Tensor,    # (B, M) bool
    ) -> dict[str, Tensor]:
        device = pred_logits.device
        batch_size = pred_logits.shape[0]

        total_class = torch.tensor(0.0, device=device)
        total_l1 = torch.tensor(0.0, device=device)
        total_giou = torch.tensor(0.0, device=device)
        total_mask = torch.tensor(0.0, device=device)
        total_dice = torch.tensor(0.0, device=device)
        n_matched = 0

        for b in range(batch_size):
            valid = valid_mask[b]
            n_gt = valid.sum().item()
            if n_gt == 0:
                continue

            b_gt_boxes = gt_boxes[b, :n_gt]
            b_gt_masks = gt_masks[b, :n_gt]
            b_pred_logits = pred_logits[b]
            b_pred_boxes = pred_boxes[b]
            b_pred_masks = pred_masks[b]

            pred_idx, gt_idx = hungarian_match(
                b_pred_logits, b_pred_boxes, b_gt_boxes
            )

            if len(pred_idx) == 0:
                continue

            n_matched += len(pred_idx)

            # --- Classification loss (all queries, matched get target=1) ---
            target_cls = torch.zeros_like(b_pred_logits)
            target_cls[pred_idx] = 1.0
            total_class += sigmoid_focal_loss(b_pred_logits, target_cls).sum()

            # --- Box losses (matched only) ---
            matched_pred_boxes = b_pred_boxes[pred_idx]
            matched_gt_boxes_xyxy = box_cxcywh_to_xyxy(b_gt_boxes[gt_idx])
            total_l1 += F.l1_loss(matched_pred_boxes, matched_gt_boxes_xyxy, reduction="sum")
            total_giou += (1 - generalized_box_iou(matched_pred_boxes, matched_gt_boxes_xyxy).diag()).sum()

            # --- Mask losses (matched only) ---
            matched_pred_masks = b_pred_masks[pred_idx]  # (K, H, W)
            matched_gt_masks = b_gt_masks[gt_idx]        # (K, H_gt, W_gt)

            # Resize GT masks to prediction resolution
            if matched_gt_masks.shape[-2:] != matched_pred_masks.shape[-2:]:
                matched_gt_masks = F.interpolate(
                    matched_gt_masks.unsqueeze(1).float(),
                    size=matched_pred_masks.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(1)

            total_mask += F.binary_cross_entropy_with_logits(
                matched_pred_masks, matched_gt_masks, reduction="sum"
            )
            total_dice += dice_loss(matched_pred_masks, matched_gt_masks).sum()

        # Normalise by number of matched pairs
        n_matched = max(n_matched, 1)
        w = self.cfg.train

        loss_dict = {
            "loss_class": w.loss_class_weight * total_class / n_matched,
            "loss_box_l1": w.loss_box_weight * total_l1 / n_matched,
            "loss_giou": w.loss_giou_weight * total_giou / n_matched,
            "loss_mask_bce": w.loss_mask_weight * total_mask / n_matched,
            "loss_dice": w.loss_dice_weight * total_dice / n_matched,
        }
        loss_dict["loss_total"] = sum(loss_dict.values())
        return loss_dict
