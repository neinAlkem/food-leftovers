#================================================================================================================#
#   Mask R-CNN model builder.
    
#   This module constructs a Mask R-CNN model with a configurable backbone and
#   adapted classifier/mask head for the target number of classes.
#================================================================================================================#

import torchvision
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


def get_model(num_classes, backbone='resnet50'):
    """Create a Mask R-CNN model ready for training or inference.

    Args:
        num_classes: Total number of output classes, including background.
        backbone: Backbone model name to use. Supported values: 'resnet50', 'resnet101'.

    Returns:
        A torchvision MaskRCNN model with adapted box and mask predictors.
    """

    if backbone == 'resnet50':
        # Muat model pre-trained Mask R-CNN dengan backbone ResNet-50 + FPN.
        model = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT)
    elif backbone == 'resnet101':
        # Bangun backbone ResNet-101 + FPN secara manual, kemudian wrap ke MaskRCNN.
        backbone = resnet_fpn_backbone('resnet101', pretrained=True)
        model = MaskRCNN(backbone, num_classes=num_classes)
    else:
        raise ValueError(f"Unsupported backbone '{backbone}'. Use 'resnet50' or 'resnet101'.")

    # Ganti box predictor untuk menyesuaikan jumlah kelas target.
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    # Ganti mask predictor dengan kepala mask baru untuk jumlah kelas target.
    mask_in_features = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = torchvision.models.detection.mask_rcnn.MaskRCNNPredictor(
        mask_in_features,
        256,
        num_classes
    )

    return model