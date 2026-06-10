#================================================================================================================#
#   Depth inference helpers used across the project.
   
#   This module wraps multiple monocular depth predictors (DepthAnythingV2,
#   ZoeDepth, MiDaS) behind a single helper class `depth_mask_estimator` that
#   exposes convenience methods for producing per-pixel depth estimates and for
#   estimating depth inside an instance mask (optionally cropped to the mask's
#   bounding box for efficiency and noise reduction).
   
#   When a requested external model is unavailable, a lightweight grayscale-based
#   fallback is used so the pipeline remains functional.
#================================================================================================================#

import os
import sys
import logging
from typing import Optional

import cv2
import torch
import numpy as np

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, '..', '..'))
# Ensure local repos are importable (zoedepth and depth_anything_v2 live in workspace)
sys.path.insert(0, os.path.join(project_root, 'zoedepth'))
sys.path.insert(0, project_root)

from depth_anything_v2.depth_anything_v2.dpt import DepthAnythingV2
from zoedepth.zoedepth.models.builder import build_model
from zoedepth.zoedepth.utils.config import get_config

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)


class depth_mask_estimator:
    """Helper class to load depth models and estimate depth maps.

    The constructor attempts to load one of several supported model families:
    - "depthanything_v2": local checkpoint under `depth_anything_v2/checkpoints`.
    - "zoedepth": uses the local `zoedepth` package and its config builder.
    - "midas": uses the MiDaS models from torch.hub.

    If loading fails, the instance remains available but will fall back to a
    simple grayscale-derived depth estimate via `_fallback_depth`.
    """

    def __init__(self, modelType: str, modelSize: str):
        """Initialize and load the requested depth model.

        Args:
            modelType: One of 'depthanything_v2', 'zoedepth', or 'midas'.
            modelSize: Size/variant string (e.g. 'vits','vitb','vitl' for
                depthanything_v2; 'zoe_n','zoe_k','zoe_nk' for zoedepth; or
                'large'/'hybrid' for MiDaS).
        """
        self.modelType = modelType.lower()
        self.modelSize = modelSize.lower()
        self.available = False

        logging.info(f'[INIT] Loading depth model: {self.modelType}-{self.modelSize}')

        try:
            # DepthAnythingV2: load local checkpoint and instantiate model class.
            if self.modelType == 'depthanything_v2':
                ckpt_path = os.path.join(
                    project_root,
                    f'depth_anything_v2/checkpoints/depth_anything_v2_{self.modelSize}.pth')

                if not os.path.exists(ckpt_path):
                    raise FileNotFoundError(f'Checkpoint not found: {ckpt_path}')

                config = {
                    'vits': dict(encoder='vits', features=64, out_channels=[48, 96, 192, 384]),
                    'vitb': dict(encoder='vitb', features=128, out_channels=[96, 192, 384, 768]),
                    'vitl': dict(encoder='vitl', features=256, out_channels=[256, 512, 1024, 1024])}

                self.model = DepthAnythingV2(**config[self.modelSize])
                self.model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))

            # ZoeDepth: build model from local config package.
            elif self.modelType == 'zoedepth':
                zoe_configs = {
                    'zoe_n': dict(model_name='zoedepth', mode='infer'),
                    'zoe_k': dict(model_name='zoedepth', mode='infer', config_version='kitti'),
                    'zoe_nk': dict(model_name='zoedepth_nk', mode='infer')}

                conf = get_config(**zoe_configs[self.modelSize])
                self.model = build_model(conf)

            # MiDaS via torch.hub
            elif self.modelType == 'midas':
                model_size = {
                    'large': 'DPT_Large',
                    'hybrid': 'DPT_Hybrid',
                }.get(self.modelSize, 'DPT_Large')

                self.model = torch.hub.load('intel-isl/MiDas', model_size)
                self.transforms = torch.hub.load('intel-isl/MiDas', 'transforms')
                if self.modelSize in ('large', 'hybrid'):
                    self.transform = self.transforms.dpt_transform

            else:
                raise ValueError(f'Unknown depth model: {self.modelType}')

            # Move to device and set eval mode.
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.model.to(self.device).eval()
            self.available = True

            logging.info(f'[OK] Loaded {self.modelType}-{self.modelSize}')

        except Exception as e:
            logging.error(f'[FAIL] Depth model load error: {e}')
            logging.warning('Fallback grayscale depth will be used')

    def _fallback_depth(self, img: np.ndarray) -> np.ndarray:
        """Simple fallback depth estimator based on image luminance.

        Converts RGB->grayscale and normalizes to [0,1], then applies a
        Gaussian blur to produce a smooth pseudo-depth map. This is used when
        a requested model failed to load.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        depth = gray.astype(np.float32) / 255.0
        return cv2.GaussianBlur(depth, (15, 15), 0)

    def _depth_inference(self, img: np.ndarray) -> np.ndarray:
        """Run the loaded depth model on a single image and return a depth map.

        The method supports different model APIs:
        - models exposing `infer_image` (DepthAnythingV2-type)
        - ZoeDepth which accepts a PIL image via `infer_pil`
        - models requiring a `transform` callable (MiDaS-like)

        If no model is available, falls back to `_fallback_depth`.
        """
        if not self.available:
            return self._fallback_depth(img)

        with torch.no_grad():
            # DepthAnythingV2-style API
            if hasattr(self.model, 'infer_image'):
                depth = self.model.infer_image(img)

            # ZoeDepth expects a PIL input and provides a numpy output.
            elif self.modelType == 'zoedepth':
                from PIL import Image
                pil_img = Image.fromarray(img)
                depth = self.model.infer_pil(pil_img, pad_input=True, with_flip_aug=False, output_type="numpy")

            # MiDaS-like interface which requires a transform callable.
            elif callable(getattr(self, 'transform', None)):
                input_batch = self.transform(img).to(self.device)
                prediction = self.model(input_batch)

                # Ensure channel dimension exists for interpolation.
                if prediction.ndim == 3:
                    prediction = prediction.unsqueeze(1)

                prediction = torch.nn.functional.interpolate(
                    prediction,
                    size=img.shape[:2],
                    mode="bicubic",
                    align_corners=False,
                ).squeeze()

                depth = prediction

            else:
                # Unknown model interface — fallback to grayscale method.
                return self._fallback_depth(img)

        # Convert torch Tensor to NumPy if needed.
        if isinstance(depth, torch.Tensor):
            depth = depth.cpu().numpy()

        return depth

    def _estimate_depth_mask(self, img: np.ndarray, mask: np.ndarray, cropBbox: Optional[bool] = True) -> np.ndarray:
        """Estimate a depth map constrained to the provided binary mask.

        The method optionally crops the image to the mask's bounding box before
        running inference (recommended for speed and to reduce outside noise).

        Args:
            img: RGB input image as HxWx3 uint8 ndarray.
            mask: Binary mask (HxW) or probabilistic mask — values >0.5 treated as foreground.
            cropBbox: If True, crop to mask bbox plus a small padding before inference.

        Returns:
            A float32 HxW depth map with values inside the mask set and zeros elsewhere.
        """
        h, w = img.shape[:2]
        mask = (mask > 0.5).astype(np.uint8)

        # If mask is empty, return a full-image depth estimate.
        if mask.sum() == 0:
            return self._depth_inference(img)

        # Optionally crop to bounding box of mask with padding.
        if cropBbox:
            ys, xs = np.where(mask > 0)
            y1, y2 = ys.min(), ys.max()
            x1, x2 = xs.min(), xs.max()

            pad = 20
            y1, y2 = max(0, y1 - pad), min(h, y2 + pad)
            x1, x2 = max(0, x1 - pad), min(w, x2 + pad)

            crop_img = img[y1:y2, x1:x2]
            crop_mask = mask[y1:y2, x1:x2]
        else:
            crop_img = img
            crop_mask = mask
            y1, x1 = 0, 0

        # Run depth inference on the (possibly cropped) region.
        crop_depth = self._depth_inference(crop_img)

        # Apply mask to keep only foreground depth values.
        crop_depth = crop_depth * crop_mask

        # Place the cropped depth back into a full-sized map.
        depth_full = np.zeros((h, w), dtype=np.float32)
        depth_full[y1:y2, x1:x2][crop_mask > 0] = crop_depth[crop_mask > 0]

        return depth_full
