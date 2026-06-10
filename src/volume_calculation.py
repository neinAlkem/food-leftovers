#================================================================================================================#
#   Volume calculation utilities.
   
#   This module provides a small helper class `volume_calculator` which converts
#   binary instance masks and per-pixel depth maps into approximate volumes and
#   areas. The implementation uses a simple normalization of the depth map and
#   an integration method to produce a volume estimate in (pseudo)cm^3 using the
#   user-supplied `pixel_ratio` and `depth_factor` scale parameters.
#================================================================================================================#

import numpy as np
import cv2


class volume_calculator:
    """Estimate object volume and compute waste percentages.

    Parameters:
        pixel_ratio: physical size of a pixel in cm (used to convert pixel area
            to cm^2). Note the code treats `pixel_ratio` as a linear length
            and squares it when computing areas.
        depth_factor: multiplier to map normalized depth values to approximate
            height in cm for volume estimation.
        minDepth_threshold: minimum normalized depth to treat as valid foreground.
    """

    def __init__(
        self,
        pixel_ratio: float = 0.1,  # area rescaling per pixel (cm per pixel)
        depth_factor: float = 5.0,  # average height scaling for food (cm)
        minDepth_threshold: float = 0.02,
    ):
        self.pixel_ratio = pixel_ratio
        self.depth_factor = depth_factor
        self.minDepth_threshold = minDepth_threshold

    def _calculate_volume_mask(self, mask: np.ndarray, depth_map: np.ndarray, method: str):
        """Compute volume and area for a single object mask.

        Steps:
        - Ensure binary mask and match depth map resolution.
        - Extract valid depth pixels inside the mask.
        - Normalize depths to [0,1] relative to min/max within the mask.
        - Threshold small depth values to reduce noise, map to cm using
          `depth_factor`, and integrate (sum) over pixels to get volume.
        """

        mask = (mask > 0.5).astype(np.float32)

        # Resize depth map if it does not match the mask size.
        if mask.shape != depth_map.shape:
            depth_map = cv2.resize(depth_map, (mask.shape[1], mask.shape[0]))

        masked_depth = depth_map * mask
        valid_depth = masked_depth[mask > 0]

        # Handle empty masks gracefully.
        if valid_depth.size == 0:
            return {
                'object_volume (px)': 0.0,
                'object_area (px)': 0.0,
                'average_depth': 0.0,
                'max_depth': 0.0,
                'method': method,
            }

        min_d = valid_depth.min()
        max_d = valid_depth.max()

        # Normalize depth values within the object to [0,1]. Add epsilon to
        # avoid division by zero when min==max.
        depth_norm = (masked_depth - min_d) / (max_d - min_d + 1e-6)
        depth_norm = np.clip(depth_norm, 0, 1)

        # Zero-out small depth values considered noise.
        depth_norm[depth_norm < self.minDepth_threshold] = 0

        # Map normalized depth to an estimated height in cm.
        depth_cm = depth_norm * self.depth_factor
        depth_values = depth_cm[mask > 0]

        area_pixels = np.sum(mask)
        # Convert pixel count to cm^2 using squared pixel_ratio (length->area).
        area_cm2 = area_pixels * (self.pixel_ratio ** 2)

        # Integration method: sum height * pixel_area across the mask.
        if method == 'integration':
            pixel_area_cm2 = self.pixel_ratio ** 2
            volume = np.sum(depth_cm) * pixel_area_cm2
        else:
            volume = 0.0

        return {
            'object_volume (px)': float(volume),
            'object_area (px)': float(area_cm2),
            'average_depth': float(np.mean(depth_values)),
            'max_depth': float(np.max(depth_values)),
            'method': method,
        }

    def _calculate_waste_predict(
        self,
        before_mask,
        after_mask,
        before_depth,
        after_depth,
        method="integration",
    ):
        """Compute waste metrics (volumes, areas, percentages) between two states.

        The function computes volumes for the `before` and `after` masks and
        derives consumed volume, consumed percentage, and remaining waste
        percentage. It also computes area reduction as an additional metric.
        """

        before_info = self._calculate_volume_mask(before_mask, before_depth, method)
        after_info = self._calculate_volume_mask(after_mask, after_depth, method)

        # Protect against zero volumes to avoid division by zero.
        before_volume = max(before_info['object_volume (px)'], 1e-6)
        after_volume = max(after_info['object_volume (px)'], 1e-6)

        # Clamp after volume to not exceed before volume (measurement noise).
        if after_volume > before_volume:
            after_volume = before_volume

        consumed_volume = before_volume - after_volume
        consumed_percentage = (consumed_volume / before_volume) * 100
        waste_percentage = 100 - consumed_percentage

        area_before = np.sum(before_mask > 0.5)
        area_after = np.sum(after_mask > 0.5)
        area_reduction = (1 - area_after / (area_before + 1e-8)) * 100

        return {
            'before_volume (px)': round(before_volume, 2),
            'after_volume (px)': round(after_volume, 2),
            'consumed_volume (px)': round(consumed_volume, 2),
            'before_area (px)': round(before_info['object_area (px)'], 2),
            'after_area (px)': round(after_info['object_area (px)'], 2),
            'before_average_depth': round(before_info['average_depth'], 2),
            'after_average_depth': round(after_info['average_depth'], 2),
            'before_max_depth': round(before_info['max_depth'], 2),
            'after_max_depth': round(after_info['max_depth'], 2),
            'consumed_percentage': round(consumed_percentage, 2),
            'waste_percentage': round(waste_percentage, 2),
            'area_reduction_percentage': round(area_reduction, 2),
            'method': method,
        }

    def _calculate_waste_percetange(
        self,
        before_mask,
        after_mask,
        before_depth,
        after_depth,
        method="integration",
    ):
        """Backward-compatible alias that calls `_calculate_waste_predict`.

        NOTE: kept for compatibility with older code that may call the
        misspelled function name `_calculate_waste_percetange`.
        """
        return self._calculate_waste_predict(
            before_mask,
            after_mask,
            before_depth,
            after_depth,
            method,
        )
