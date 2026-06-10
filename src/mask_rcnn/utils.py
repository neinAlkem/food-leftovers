#================================================================================================================#
#   Transform utilities for Mask R-CNN dataset preprocessing.

#   Utilities in this module wrap image and target transforms so they can be
#   applied together to both the image tensor and the corresponding target
#   dictionary expected by Mask R-CNN.
#================================================================================================================#

import random
import torchvision.transforms.functional as F


class ComposeWithTarget:
    """Compose several transforms together and apply them to image + target."""

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img, target):
        for t in self.transforms:
            img, target = t(img, target)
        return img, target


class ToTensor:
    """Convert an image from NumPy/PIL format to a PyTorch tensor."""

    def __call__(self, img, target):
        return F.to_tensor(img), target


class RandomHorizontalFlip:
    """Randomly flip image and target horizontally with a given probability."""

    def __init__(self, prob=0.5):
        self.prob = prob

    def __call__(self, img, target):
        if random.random() < self.prob:
            img = F.hflip(img)

            if 'masks' in target:
                # Flip instance masks horizontally.
                target['masks'] = target['masks'].flip(-1)

                # Adjust bounding box x-coordinates after horizontal flip.
                boxes = target['boxes']
                boxes[:, [0, 2]] = img.shape[2] - boxes[:, [2, 0]]
                target['boxes'] = boxes

        return img, target


def get_transform(train):
    """Return a composed transform for training or evaluation.

    Args:
        train: If True, include training augmentations such as random flip.

    Returns:
        A ComposeWithTarget transform object.
    """
    transforms = [ToTensor()]
    if train:
        transforms.append(RandomHorizontalFlip(0.4))
    return ComposeWithTarget(transforms)
