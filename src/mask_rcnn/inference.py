#================================================================================================================#
#   Inference utilities for Mask R-CNN model.

#   This module provides a helper function for running a single image through
#   the Mask R-CNN network and extracting the best predicted instance mask.
#================================================================================================================#

import os

import numpy as np
import torch

from .model import get_model
from .utils import get_transform

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))


def inference_model(backbone_model, weight_path, img: np.ndarray):
    """Run Mask R-CNN inference on a single image.

    Args:
        backbone_model: Name of the backbone architecture to use for the model.
        weight_path: Path to the saved model weights (.pth file).
        img: Input image as a NumPy array in HWC format.

    Returns:
        best_mask: The best predicted segmentation mask for the top scoring detection,
            or None if no detections were found.
        best_score: Confidence score of the selected prediction.
        best_box: Bounding box for the selected prediction as [x1, y1, x2, y2].
    """

    # Pilih device GPU jika tersedia, otherwise CPU.
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Buat model dengan arsitektur yang ditentukan dan muat bobot terlatih.
    model = get_model(num_classes=2, backbone=backbone_model)
    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.to(device).eval()

    # Siapkan transformasi input yang sama dengan saat training.
    transform = get_transform(train=False)
    img_tensor, _ = transform(
        img,
        target={'boxes': torch.zeros((0, 4)), 'labels': torch.zeros((0,))}
    )
    img_tensor = img_tensor.to(device)

    # Jalankan inference tanpa menghitung gradien untuk efisiensi.
    with torch.no_grad():
        predictions = model([img_tensor])

    pred = predictions[0]

    # Jika model tidak menemukan objek apa pun, kembalikan nilai default.
    if len(pred['scores']) == 0:
        return None, 0.0, None

    # Ambil data prediksi dan pindahkan ke CPU untuk pemrosesan NumPy.
    boxes = pred['boxes'].cpu().numpy()
    masks = pred['masks'].cpu().numpy()
    scores = pred['scores'].cpu().numpy()

    # Pilih prediksi dengan skor tertinggi.
    best_idx = np.argmax(scores)

    best_mask = masks[best_idx, 0]
    best_box = boxes[best_idx]
    best_score = scores[best_idx]

    return best_mask, float(best_score), best_box
