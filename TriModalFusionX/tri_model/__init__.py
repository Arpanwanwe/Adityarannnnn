"""
TriModalFusionX - Multimodal Breast Cancer Detection Framework

A PyTorch-based deep learning framework for fusing mammography, ultrasound,
and thermography imaging modalities for breast cancer detection.

DISCLAIMER: This is a RESEARCH PROTOTYPE only. It is NOT intended for clinical use
and must undergo IRB approval and regulatory review before any deployment in a
clinical setting.
"""

__version__ = "0.1.0"
__author__ = "TriModalFusionX Research Team"

from .models import TriModalFusionX, TriModalFusionX_v2, TimmEncoder, CrossModalTransformer
from .datasets import UnpairedTriModalDataset, PairedTriModalDataset, UnpairedBatchSampler
from .losses import FocalLoss, supcon_loss, dice_loss, segmentation_loss
from .utils import set_seed, get_device, load_checkpoint, save_checkpoint

__all__ = [
    'TriModalFusionX',
    'TriModalFusionX_v2',
    'TimmEncoder',
    'CrossModalTransformer',
    'UnpairedTriModalDataset',
    'PairedTriModalDataset',
    'UnpairedBatchSampler',
    'FocalLoss',
    'supcon_loss',
    'dice_loss',
    'segmentation_loss',
    'set_seed',
    'get_device',
    'load_checkpoint',
    'save_checkpoint',
]
