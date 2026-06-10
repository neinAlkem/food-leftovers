#================================================================================================================#
#   Dataset loader for Mask R-CNN training and evaluation.

#   This module defines a PyTorch Dataset that reads image files and their
#   corresponding annotation JSON files. Each annotation is converted into
#   bounding boxes, instance masks, and class labels suitable for Mask R-CNN.
#================================================================================================================#

import os
import json

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class load_data(Dataset):
    """PyTorch dataset for loading images and polygon annotations.

    The dataset loads JPG images from two directories (before and after),
    matches each image with a JSON annotation file, and converts polygon
    annotations into masks, bounding boxes, and labels.
    """

    def __init__(self, before_dir, after_dir, transform=None):
        self.items = []
        self.transform = transform

        # Muat pasangan image + annotation dari kedua folder.
        self._load_folder(before_dir)
        self._load_folder(after_dir)

    def _load_folder(self, root_dir):
        """Scan folder untuk menemukan gambar JPG dan file JSON yang sesuai."""
        root_dir = os.path.abspath(root_dir)

        for file in os.listdir(root_dir):
            if file.endswith('.JPG'):
                img_path = os.path.join(root_dir, file)
                ann_path = os.path.join(root_dir, file.rsplit('.', 1)[0] + '.json')
                if os.path.exists(ann_path):
                    self.items.append((img_path, ann_path))

    def __len__(self):
        """Return jumlah pasangan image + annotation di dataset."""
        return len(self.items)

    def __getitem__(self, index):
        """Baca image dan annotation, lalu konversi ke format Mask R-CNN."""
        img_path, ann_path = self.items[index]

        # Baca gambar dan ubah ke format RGB.
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        # Muat anotasi JSON yang berisi polygon shapes.
        with open(ann_path, 'r') as f:
            data = json.load(f)

        shapes = data.get('shapes', [])

        masks = []
        boxes = []
        labels = []

        for shape in shapes:
            pts = np.array(shape['points'], dtype=np.int32)
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 1)
            masks.append(mask)

            # Hitung bounding box dari polygon shape.
            x_min, y_min = pts[:, 0].min(), pts[:, 1].min()
            x_max, y_max = pts[:, 0].max(), pts[:, 1].max()
            boxes.append([x_min, y_min, x_max, y_max])

            # Semua objek diberi label kelas 1 karena dataset hanya memiliki satu kategori.
            labels.append(1)

        if masks:
            masks = torch.as_tensor(np.stack(masks), dtype=torch.uint8)
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
        else:
            # Jika tidak ada objek terdeteksi, buat tensor kosong dengan ukuran yang benar.
            masks = torch.zeros((0, h, w), dtype=torch.uint8)
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)

        target = {
            'boxes': boxes,
            'labels': labels,
            'masks': masks,
            'image_id': torch.tensor([index])
        }

        if self.transform:
            img, target = self.transform(img, target)

        return img, target
