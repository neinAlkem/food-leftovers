#================================================================================================================#
#   Convert VIA annotations to LabelMe format with image resizing.

#   This script reads annotation JSON files created by VIA from a source directory,
#   finds the corresponding image file in the same folder, rescales polygon points
#   from the original image dimensions to a fixed target size, and writes out a
#   LabelMe-compatible JSON file preserving the folder structure.
   
#   The target output size is fixed by TARGET_W and TARGET_H, which is useful when
#   LabelMe expects all images/annotations to share the same resolution.
#================================================================================================================#

import os
import json
import cv2

ROOT_DIR = "dataset/raw/data_before"           # Root folder containing VIA json files.
OUTPUT_DIR = "dataset/labelme/data_before"     # Output folder for converted annotations.
TARGET_W, TARGET_H = 600, 500                   # Target image size for LabelMe annotations.

os.makedirs(OUTPUT_DIR, exist_ok=True)

def ensure_dir(path):
    """Ensure the output directory exists for the given file path."""
    os.makedirs(os.path.dirname(path), exist_ok=True)


def scale_polygon(xs, ys, orig_w, orig_h):
    """Scale polygon coordinates from original image size to target size.

    Args:
        xs: List of x-coordinates of the polygon.
        ys: List of y-coordinates of the polygon.
        orig_w: Original image width.
        orig_h: Original image height.

    Returns:
        List of scaled [x, y] points matching TARGET_W x TARGET_H.
    """
    scaled = []
    for x, y in zip(xs, ys):
        scaled.append([
            x * TARGET_W / orig_w,
            y * TARGET_H / orig_h
        ])
    return scaled


def find_image_in_same_folder(json_dir, base_name):
    """Find the image corresponding to a VIA annotation in the same folder."""
    possible_exts = [".jpg", ".JPG", ".png", ".PNG", ".jpeg", ".JPEG"]
    base_no_ext = os.path.splitext(base_name)[0]

    for ext in possible_exts:
        candidate = os.path.join(json_dir, base_no_ext + ext)
        if os.path.exists(candidate):
            return candidate
    return None

# Main function
for root, _, files in os.walk(ROOT_DIR):
    for file in files:
        if not file.endswith(".json"):
            continue

        json_path = os.path.join(root, file)
        print("Processing:", json_path)

        # Load VIA annotation JSON for a single image.
        with open(json_path, "r") as f:
            via = json.load(f)

        via_keys = list(via.keys())
        if len(via_keys) != 1:
            print("  ❌ Invalid VIA structure (multiple keys). Skipping.")
            continue

        image_filename = via_keys[0]
        regions = via[image_filename]["regions"]

        # Locate the corresponding image file.
        img_path = find_image_in_same_folder(root, image_filename)
        if img_path is None:
            print("  ❌ Image NOT found in same folder:", image_filename)
            continue

        # Load original image to get its dimensions for coordinate scaling.
        img = cv2.imread(img_path)
        if img is None:
            print("  ❌ Failed to load image:", img_path)
            continue

        orig_h, orig_w = img.shape[:2]

        # Build the LabelMe JSON structure for the resized annotation.
        labelme = {
            "version": "5.0.1",
            "flags": {},
            "shapes": [],
            "imagePath": os.path.basename(img_path),
            "imageHeight": TARGET_H,
            "imageWidth": TARGET_W
        }

        # Convert every VIA polygon region to LabelMe format.
        for region in regions.values():
            xs = region["shape_attributes"]["all_points_x"]
            ys = region["shape_attributes"]["all_points_y"]

            scaled_points = scale_polygon(xs, ys, orig_w, orig_h)

            labelme["shapes"].append({
                "label": region["region_attributes"].get("label", "object"),
                "points": scaled_points,
                "group_id": None,
                "shape_type": "polygon",
                "flags": {}
            })

        # Save the converted annotation in the mirrored output folder.
        relative_path = os.path.relpath(root, ROOT_DIR)
        out_dir = os.path.join(OUTPUT_DIR, relative_path)
        out_path = os.path.join(out_dir, file)

        ensure_dir(out_path)

        with open(out_path, "w") as f:
            json.dump(labelme, f, indent=2)

        print("  ✔ Saved:", out_path)

print("\n DONE — All Convert")
