#================================================================================================================#
#   Image preprocessing utilities used before annotation and model training.
#   
#   This script resizes images to a fixed target resolution and writes them to a
#   mirrored output folder structure. It's intended to prepare images for the
#   annotation and training pipeline where a consistent image size is expected.
#================================================================================================================#

import os
import cv2
import numpy as np

# Input directories to scan for raw images (mirrored into OUTPUT_ROOT).
INPUT_DIRS = ['dataset/raw/data_after', 'dataset/raw/data_before']

# Output root where preprocessed images are written (mirrors relative paths).
OUTPUT_ROOT = 'dataset/preprocess_data'
os.makedirs(OUTPUT_ROOT, exist_ok=True)


def preprocess(img_path, save_path, target_size=(600, 500)):
    """Load, resize, normalize, and save an image.

    Args:
        img_path: Path to the input image file.
        save_path: Destination path where the processed image will be written.
        target_size: (width, height) tuple for the output image size.

    Notes:
        - Images are normalized to [0,1] internally but saved as 8-bit JPGs.
        - PNG inputs are saved as JPG to simplify downstream tooling.
    """

    img = cv2.imread(img_path)
    if img is None:
        # Skip unreadable files silently.
        return

    # Resize to the stable target size used throughout the pipeline.
    img = cv2.resize(img, target_size)

    # Optional blurring was disabled because it reduced useful detail.
    # img = cv2.GaussianBlur(img, (3,3), 0)

    # Normalize to float32 in [0, 1] for any further processing.
    img = img.astype('float32') / 255.0

    # Ensure output uses JPG extension for consistency.
    save_path = save_path.replace('.png', '.jpg')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Convert back to uint8 before writing.
    cv2.imwrite(save_path, (img * 255).astype(np.uint8))


for input_dir in INPUT_DIRS:
    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.lower().endswith((".png", ".jpg", ".jpeg")):
                img_path = os.path.join(root, file)

                print("Processing:", img_path)

                # Preserve the folder structure relative to the `dataset` root.
                relative_path = os.path.relpath(img_path, "dataset")
                save_path = os.path.join(OUTPUT_ROOT, relative_path)

                preprocess(img_path, save_path)