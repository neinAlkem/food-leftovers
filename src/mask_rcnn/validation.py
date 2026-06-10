#================================================================================================================#
#   Validation utilities for Mask R-CNN.
   
#   This module provides IoU computations for masks and bounding boxes, as well
#   as a model validation routine that evaluates a Mask R-CNN model on a
#   validation DataLoader.
#================================================================================================================#

import torch
import numpy as np


def mask_iou(pred_mask, target_mask):
    """Compute Intersection over Union (IoU) between two binary masks.

    Args:
        pred_mask: Predicted mask tensor of shape [H, W] or [N, H, W].
        target_mask: Ground truth mask tensor of shape [H, W] or [N, H, W].

    Returns:
        Tensor of IoU values for each mask pair.
    """

    if pred_mask.ndim == 2:
        pred_mask = pred_mask.unsqueeze(0)
    if target_mask.ndim == 2:
        target_mask = target_mask.unsqueeze(0)

    intersection = (pred_mask & target_mask).float().sum((1, 2))
    union = (pred_mask | target_mask).float().sum((1, 2))
    iou = intersection / (union + 1e-6)
    return iou


def bbox_iou(box_a, box_b):
    """Compute IoU for two axis-aligned bounding boxes.

    Args:
        box_a: Array-like [x1, y1, x2, y2].
        box_b: Array-like [x1, y1, x2, y2].

    Returns:
        Scalar IoU value between the two boxes.
    """

    x_a = max(box_a[0], box_b[0])
    y_a = max(box_a[1], box_b[1])
    x_b = min(box_a[2], box_b[2])
    y_b = min(box_a[3], box_b[3])

    intersect = max(0, x_b - x_a) * max(0, y_b - y_a)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])

    # Add a small epsilon to avoid division by zero if area is empty.
    return intersect / (area_a + area_b - intersect + 1e-6)


def validate_model(model, val_loader, device, threshold: float):
    """Evaluate a Mask R-CNN model on a validation dataset.

    Args:
        model: Mask R-CNN model to evaluate.
        val_loader: DataLoader for validation data.
        device: Device for computation ('cpu' or 'cuda').
        threshold: Threshold to binarize predicted mask probabilities.

    Returns:
        A tuple (mean_mask_iou, mean_box_iou).
    """

    model.eval()
    iou_scores = []
    box_iou_scores = []

    with torch.no_grad():
        for imgs, targets in val_loader:
            imgs = [img.to(device) for img in imgs]
            outputs = model(imgs)

            for output, target in zip(outputs, targets):
                # Binarize predicted mask logits using the threshold.
                pred_masks = output['masks'] > threshold
                gt_masks = target['masks'].to(device).bool()

                for pm, gm in zip(pred_masks, gt_masks):
                    iou = mask_iou(pm, gm)
                    iou_scores.append(iou.item())

                pred_boxes = output['boxes'].to(device)
                gt_boxes = target['boxes'].to(device)

                for pb, gb in zip(pred_boxes, gt_boxes):
                    b_iou = bbox_iou(pb.cpu().numpy(), gb.cpu().numpy())
                    box_iou_scores.append(b_iou)

    mean_iou = np.mean(iou_scores) if iou_scores else 0
    mean_box_iou = np.mean(box_iou_scores) if box_iou_scores else 0

    print(f"Validation Mean Mask IoU (accuracy proxy): {mean_iou*100:.2f}%")
    print(f"Validation Mean Box IoU (accuracy proxy): {mean_box_iou*100:.2f}%")

    model.train()
    return mean_iou, mean_box_iou





