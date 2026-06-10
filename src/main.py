#================================================================================================================#
#   Primary inference pipeline combining detection, depth and volume.

#   This class wires together Mask R-CNN based instance segmentation,
#   monocular depth estimation, and a volume calculation module to produce
#   per-image waste percentage predictions. It is intended to be used both
#   interactively (`__main__`) and programmatically from the evaluation
#   harness.
#================================================================================================================#



import sys
import time
from typing import Dict

import cv2
import matplotlib.pyplot as plt
import numpy as np

from utils.depth_inference import depth_mask_estimator
from mask_rcnn.inference import inference_model
from volume_calculation import volume_calculator

ROOT_DIR = r"C:/Users/Bagas/Code/leftovers-percentage"
sys.path.append(ROOT_DIR)


class main_pipeline:

    def __init__(
        self,
        maskRCNN_backbone: str,
        maskRCNN_weight: str,
        model_type: str,
        model_size: str,
        pixel_ratio: float,
        depth_factor: float,
    ):
        """Create pipeline components and load required models.

        Args:
            maskRCNN_backbone: Backbone name for Mask R-CNN (resnet50/resnet101).
            maskRCNN_weight: Path to Mask R-CNN weights file.
            model_type: Depth model family name (e.g. 'midas','zoedepth').
            model_size: Size/variant string for the depth model.
            pixel_ratio: Pixel-to-area conversion factor used by volume calculator.
            depth_factor: Depth scaling factor used by volume calculator.
        """
        self.mask_backbone = maskRCNN_backbone
        self.mask_weight = maskRCNN_weight

        # Depth estimator (may fallback to grayscale if model not available).
        self.depth_estimator = depth_mask_estimator(
            modelType=model_type,
            modelSize=model_size,
        )

        # Volume calculator takes masks and depth maps to estimate volumes.
        self.volume_calculator = volume_calculator(
            pixel_ratio=pixel_ratio,
            depth_factor=depth_factor,
        )

    def _visualize_results(
        self,
        before_img: np.ndarray,
        after_img: np.ndarray,
        before_mask: np.ndarray,
        after_mask: np.ndarray,
        before_depth: np.ndarray,
        after_depth: np.ndarray,
        waste_info: Dict,
    ) -> None:
        """Display masks, depth maps and result info side-by-side.

        A small helper to produce diagnostic visualizations during development
        or debugging. It overlays the instance masks on the images and
        visualizes depth maps using a color map.
        """

        def overlay_mask(img, mask):
            # Ensure mask matches image spatial size.
            if mask.shape[:2] != img.shape[:2]:
                mask = cv2.resize(mask, (img.shape[1], img.shape[0]))

            mask_colored = np.zeros_like(img)
            mask_colored[:, :, 1] = (mask * 255).astype(np.uint8)

            return cv2.addWeighted(img, 0.7, mask_colored, 0.3, 0)

        before_overlay = overlay_mask(before_img, before_mask)
        after_overlay = overlay_mask(after_img, after_mask)

        # Normalize depth for visualization and map to color.
        before_depth_vis = cv2.applyColorMap(
            (before_depth * 255 / (np.max(before_depth) + 1e-8)).astype(np.uint8),
            cv2.COLORMAP_JET,
        )
        after_depth_vis = cv2.applyColorMap(
            (after_depth * 255 / (np.max(after_depth) + 1e-8)).astype(np.uint8),
            cv2.COLORMAP_JET,
        )

        info_img = after_img.copy()
        cv2.putText(
            info_img,
            f"Waste Percentage: {waste_info['waste_percentage']:.1f}%", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0),3, cv2.LINE_AA,
        )
        fig, axs = plt.subplots(1, 5, figsize=(20, 8))

        axs[0].imshow(before_overlay)
        axs[0].set_title("Before - Mask")
        axs[0].axis("off")

        axs[1].imshow(before_depth_vis[..., ::-1])
        axs[1].set_title("Before - Depth")
        axs[1].axis("off")

        axs[2].imshow(after_overlay)
        axs[2].set_title("After - Mask")
        axs[2].axis("off")

        axs[3].imshow(after_depth_vis[..., ::-1])
        axs[3].set_title("After - Depth")
        axs[3].axis("off")

        axs[4].imshow(info_img)
        axs[4].set_title("Result")
        axs[4].axis("off")

        plt.tight_layout()
        plt.show()

    def _process_pair(
        self,
        beforePath: str,
        afterPath: str,
        volumeMethod: str,
        visualized: bool = True,
    ) -> Dict:
        """Process a before/after image pair and return prediction details.

        Workflow:
        1. Load images and run Mask R-CNN to obtain instance masks.
        2. Binarize masks and run depth estimation constrained to mask regions.
        3. Compute volume-based waste predictions using the volume_calculator.
        4. Optionally visualize intermediate results.

        Returns a dictionary containing images, masks, depth maps, timing,
        and computed waste metrics.
        """

        start_time = time.time()

        print("Processing images...")
        before_img = cv2.cvtColor(cv2.imread(beforePath), cv2.COLOR_BGR2RGB)
        after_img = cv2.cvtColor(cv2.imread(afterPath), cv2.COLOR_BGR2RGB)

        # Run instance segmentation on both images.
        print("Running Mask R-CNN...")
        before_mask, _, _ = inference_model(
            backbone_model=self.mask_backbone,
            weight_path=self.mask_weight,
            img=before_img,
        )
        after_mask, _, _ = inference_model(
            backbone_model=self.mask_backbone,
            weight_path=self.mask_weight,
            img=after_img,
        )

        if before_mask is None or after_mask is None:
            raise RuntimeError("No Object or Fully Consumed")

        # Convert masks to binary float arrays expected by downstream modules.
        before_mask_bin = (before_mask > 0.5).astype(np.float32)
        after_mask_bin = (after_mask > 0.5).astype(np.float32)

        # Estimate depth maps (optionally cropped to instance bounding boxes).
        print("Estimating depth...")
        before_depth = self.depth_estimator._estimate_depth_mask(before_img, before_mask_bin)
        after_depth = self.depth_estimator._estimate_depth_mask(after_img, after_mask_bin)

        # Compute waste/volume metrics from masks and depth maps.
        print("Calculating volume...")
        waste_info = self.volume_calculator._calculate_waste_predict(
            before_mask_bin,
            after_mask_bin,
            before_depth,
            after_depth,
            method=volumeMethod,
        )

        exec_time = time.time() - start_time

        # Pretty-print key metrics to the console for quick inspection.
        print(
            f"""
FOOD LEFTOVER RESULT
━━━━━━━━━━━━━━━━━━━━
Volume Before : {waste_info['before_volume (px)']:.2f} px
Volume After  : {waste_info['after_volume (px)']:.2f} px
Consumed      : {waste_info['consumed_volume (px)']:.2f} px

Area Before   : {waste_info['before_area (px)']:.2f} px
Area After    : {waste_info['after_area (px)']:.2f} px

Avg Depth Bef : {waste_info['before_average_depth']:.2f} px
Avg Depth Aft : {waste_info['after_average_depth']:.2f} px

Consumed %    : {waste_info['consumed_percentage']:.1f}%
Waste %       : {waste_info['waste_percentage']:.1f}%
Area Reduced  : {waste_info['area_reduction_percentage']:.1f}%

Execution Time: {exec_time:.2f}s
"""
        )

        if visualized:
            self._visualize_results(
                before_img,
                after_img,
                before_mask_bin,
                after_mask_bin,
                before_depth,
                after_depth,
                waste_info,
            )

        return {
            "Before Image": before_img,
            "After Image": after_img,
            "Before Mask": before_mask_bin,
            "After Mask": after_mask_bin,
            "Before Depth": before_depth,
            "After Depth": after_depth,
            "Execution Time": exec_time,
            **waste_info,
        }


if __name__ == "__main__":
    pipeline = main_pipeline(
        maskRCNN_backbone="resnet101",
        maskRCNN_weight=f"{ROOT_DIR}/model/resnet101/resnet101_fold3_best.pth",
        model_type="depthanything_v2",
        model_size="vitl",
        pixel_ratio=0.03,
        depth_factor=3.0,
    )

    result = pipeline._process_pair(
        beforePath=f"{ROOT_DIR}/dataset/preprocess/test/data_before/002_048_bef.JPG",
        afterPath=f"{ROOT_DIR}/dataset/preprocess/test/data_after/002_048_aft.JPG",
        volumeMethod="integration",
        visualized=True,
    )
