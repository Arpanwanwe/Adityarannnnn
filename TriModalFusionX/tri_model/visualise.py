#!/usr/bin/env python3
"""
Visualization Script for TriModalFusionX

This script provides explainability visualizations including:
- Grad-CAM heatmaps for each modality encoder
- Attention rollout for cross-attention layers
- Cross-modal attribution maps

Usage:
    python visualise.py --checkpoint path/to/checkpoint.pt --sample path/to/sample.png
    python visualise.py --checkpoint demo_checkpoint.pt --demo

DISCLAIMER: Research prototype only - NOT for clinical use.
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
import cv2

sys.path.insert(0, str(Path(__file__).parent.parent))

from tri_model.models import TriModalFusionX_v2
from tri_model.datasets import SyntheticTriModalDataset, get_default_transforms
from tri_model.utils import get_device, set_seed


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Visualize TriModalFusionX model predictions',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--mamm_image', type=str, default=None,
                        help='Path to mammography image')
    parser.add_argument('--us_image', type=str, default=None,
                        help='Path to ultrasound image')
    parser.add_argument('--therm_image', type=str, default=None,
                        help='Path to thermography image')
    parser.add_argument('--output_dir', type=str, default='visualizations/',
                        help='Output directory')
    parser.add_argument('--sample', type=str, default=None,
                        help='Output filename for sample visualization')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda/cpu)')
    parser.add_argument('--demo', action='store_true',
                        help='Run on synthetic demo data')
    parser.add_argument('--img_size', type=int, default=224,
                        help='Image size')

    return parser.parse_args()


class GradCAM:
    """
    Grad-CAM visualization for CNN encoders.

    Reference: https://arxiv.org/abs/1610.02391
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        """
        Args:
            model: Full model
            target_layer: Target convolutional layer for CAM
        """
        self.model = model
        self.target_layer = target_layer

        self.gradients = None
        self.activations = None

        # Register hooks
        self._register_hooks()

    def _register_hooks(self):
        """Register forward and backward hooks."""
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def __call__(
        self,
        mamm: torch.Tensor,
        us: torch.Tensor,
        therm: torch.Tensor,
        target_class: Optional[int] = None
    ) -> np.ndarray:
        """
        Compute Grad-CAM.

        Args:
            mamm, us, therm: Input images
            target_class: Target class (None = predicted class)

        Returns:
            CAM heatmap as numpy array
        """
        self.model.eval()

        # Forward pass
        outputs = self.model(mamm, us, therm)
        logits = outputs['logits']

        if target_class is None:
            target_class = logits.argmax(dim=1)

        # Backward pass
        self.model.zero_grad()
        one_hot = torch.zeros_like(logits)
        one_hot[0, target_class] = 1
        logits.backward(gradient=one_hot, retain_graph=True)

        # Compute CAM
        pooled_gradients = torch.mean(self.gradients, dim=[0, 2, 3])
        activations = self.activations[0]

        for i in range(activations.shape[0]):
            activations[i] *= pooled_gradients[i]

        cam = torch.mean(activations, dim=0).cpu().numpy()
        cam = np.maximum(cam, 0)  # ReLU
        cam = cam / (cam.max() + 1e-8)  # Normalize

        return cam


def get_encoder_last_conv(encoder: nn.Module) -> nn.Module:
    """Get the last convolutional layer from an encoder."""
    last_conv = None
    for name, module in encoder.backbone.named_modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    return last_conv


def attention_rollout(
    attention_weights: Dict[str, torch.Tensor],
    discard_ratio: float = 0.1
) -> Dict[str, np.ndarray]:
    """
    Compute attention rollout from cross-attention weights.

    This aggregates attention across layers to show how information
    flows between modalities.

    Args:
        attention_weights: Dict of attention weights from model
        discard_ratio: Ratio of lowest attentions to discard

    Returns:
        Dict of aggregated attention maps
    """
    rollout_maps = {}

    for key, attn in attention_weights.items():
        # attn shape: (B, num_heads, Tq, Tk)
        attn = attn.mean(dim=1)  # Average over heads: (B, Tq, Tk)
        attn = attn[0].cpu().numpy()  # Get first sample

        # Apply discard ratio
        flat = attn.flatten()
        threshold = np.percentile(flat, discard_ratio * 100)
        attn = np.where(attn > threshold, attn, 0)

        # Normalize
        attn = attn / (attn.sum(axis=-1, keepdims=True) + 1e-8)

        rollout_maps[key] = attn

    return rollout_maps


def create_heatmap_overlay(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5,
    colormap: str = 'jet'
) -> np.ndarray:
    """
    Create overlay of heatmap on image.

    Args:
        image: Original image (H, W, 3)
        heatmap: Heatmap (H', W')
        alpha: Blending factor
        colormap: Matplotlib colormap

    Returns:
        Overlay image as numpy array
    """
    # Resize heatmap to image size
    heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))

    # Apply colormap
    cmap = cm.get_cmap(colormap)
    heatmap_colored = cmap(heatmap)[:, :, :3]  # Remove alpha channel
    heatmap_colored = (heatmap_colored * 255).astype(np.uint8)

    # Ensure image is in correct format
    if image.max() <= 1:
        image = (image * 255).astype(np.uint8)

    # Blend
    overlay = cv2.addWeighted(image, 1 - alpha, heatmap_colored, alpha, 0)

    return overlay


def denormalize_image(
    tensor: torch.Tensor,
    mean: List[float] = [0.485, 0.456, 0.406],
    std: List[float] = [0.229, 0.224, 0.225]
) -> np.ndarray:
    """
    Denormalize image tensor to numpy array.

    Args:
        tensor: Image tensor (C, H, W)
        mean: Normalization mean
        std: Normalization std

    Returns:
        Denormalized image as numpy array (H, W, C)
    """
    tensor = tensor.clone()
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)

    image = tensor.permute(1, 2, 0).cpu().numpy()
    image = np.clip(image, 0, 1)
    return image


def visualize_sample(
    model: TriModalFusionX_v2,
    mamm: torch.Tensor,
    us: torch.Tensor,
    therm: torch.Tensor,
    output_dir: str,
    sample_name: str = 'sample',
    device: torch.device = None
) -> None:
    """
    Generate comprehensive visualizations for a sample.

    Args:
        model: Trained model
        mamm, us, therm: Input tensors (1, 3, H, W)
        output_dir: Output directory
        sample_name: Name for output files
        device: Device
    """
    os.makedirs(output_dir, exist_ok=True)

    if device is None:
        device = next(model.parameters()).device

    mamm = mamm.to(device)
    us = us.to(device)
    therm = therm.to(device)

    # Get model prediction
    model.eval()
    with torch.no_grad():
        outputs = model(mamm, us, therm, collect_attention=True)

    pred_class = outputs['logits'].argmax(dim=1).item()
    pred_prob = F.softmax(outputs['logits'], dim=1)[0, pred_class].item()
    class_names = ['Benign', 'Malignant']

    print(f"Prediction: {class_names[pred_class]} ({pred_prob*100:.1f}%)")

    # Create Grad-CAM for each modality
    modality_cams = {}

    for modality, encoder in [('mamm', model.mamm_encoder),
                               ('us', model.us_encoder),
                               ('therm', model.therm_encoder)]:
        target_layer = get_encoder_last_conv(encoder)
        if target_layer is not None:
            gradcam = GradCAM(model, target_layer)

            with torch.enable_grad():
                cam = gradcam(mamm, us, therm, pred_class)
                modality_cams[modality] = cam

    # Get attention weights
    cross_attn = model.cross_attn_weights

    # Compute attention rollout
    rollout = attention_rollout(cross_attn) if cross_attn else {}

    # Create visualizations
    fig, axes = plt.subplots(3, 4, figsize=(20, 15))

    # Row 1: Original images
    images = {'mamm': mamm, 'us': us, 'therm': therm}
    titles = {'mamm': 'Mammography', 'us': 'Ultrasound', 'therm': 'Thermography'}

    for idx, (modality, img) in enumerate(images.items()):
        ax = axes[0, idx]
        img_np = denormalize_image(img[0])
        ax.imshow(img_np)
        ax.set_title(f'{titles[modality]} - Original')
        ax.axis('off')

    # Add prediction info
    axes[0, 3].text(0.5, 0.5, f"Prediction:\n{class_names[pred_class]}\n({pred_prob*100:.1f}%)",
                     ha='center', va='center', fontsize=20,
                     transform=axes[0, 3].transAxes)
    if outputs['gate_weights'] is not None:
        gw = outputs['gate_weights'][0].cpu().numpy()
        gate_text = f"\nGate Weights:\nMamm: {gw[0]:.3f}\nUS: {gw[1]:.3f}\nTherm: {gw[2]:.3f}"
        axes[0, 3].text(0.5, 0.2, gate_text, ha='center', va='center', fontsize=14,
                         transform=axes[0, 3].transAxes)
    axes[0, 3].axis('off')

    # Row 2: Grad-CAM overlays
    for idx, (modality, img) in enumerate(images.items()):
        ax = axes[1, idx]
        img_np = denormalize_image(img[0])

        if modality in modality_cams:
            cam = modality_cams[modality]
            overlay = create_heatmap_overlay(img_np, cam)
            ax.imshow(overlay)
            ax.set_title(f'{titles[modality]} - Grad-CAM')
        else:
            ax.imshow(img_np)
            ax.set_title(f'{titles[modality]} - No CAM')
        ax.axis('off')

    # Add colorbar for CAM
    cax = fig.add_axes([0.76, 0.4, 0.02, 0.2])
    cbar = fig.colorbar(cm.ScalarMappable(cmap='jet'), cax=cax)
    cbar.set_label('Attention Intensity')

    axes[1, 3].axis('off')

    # Row 3: Cross-attention heatmaps
    if rollout:
        # Show sample cross-attention matrices
        attn_keys = list(rollout.keys())[:3]
        for idx, key in enumerate(attn_keys):
            ax = axes[2, idx]
            attn_map = rollout[key]
            im = ax.imshow(attn_map, cmap='viridis', aspect='auto')
            ax.set_title(key.replace('_', ' ').title())
            ax.set_xlabel('Key Tokens')
            ax.set_ylabel('Query Tokens')
    else:
        for idx in range(3):
            axes[2, idx].text(0.5, 0.5, 'No attention\nweights collected',
                              ha='center', va='center', fontsize=12,
                              transform=axes[2, idx].transAxes)
            axes[2, idx].axis('off')

    axes[2, 3].axis('off')

    plt.suptitle(f'TriModalFusionX Visualization - {sample_name}', fontsize=16)
    plt.tight_layout()

    # Save figure
    output_path = os.path.join(output_dir, f'{sample_name}_visualization.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"Visualization saved: {output_path}")

    # Save individual CAM overlays
    for modality, img in images.items():
        if modality in modality_cams:
            img_np = denormalize_image(img[0])
            cam = modality_cams[modality]
            overlay = create_heatmap_overlay(img_np, cam)

            overlay_path = os.path.join(output_dir, f'{sample_name}_{modality}_gradcam.png')
            plt.figure(figsize=(8, 8))
            plt.imshow(overlay)
            plt.title(f'{titles[modality]} Grad-CAM')
            plt.axis('off')
            plt.savefig(overlay_path, dpi=150, bbox_inches='tight')
            plt.close()


def main():
    """Main visualization function."""
    args = parse_args()
    set_seed(42)

    device = get_device(args.device)
    print(f"Using device: {device}")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    config = checkpoint.get('config', {})

    # Create model
    model = TriModalFusionX_v2(
        backbone_name=config.get('backbone', 'efficientnetv2_s'),
        embed_dim=config.get('embed_dim', 512),
        num_classes=config.get('num_classes', 2),
        num_heads=config.get('num_heads', 8),
        num_intra_layers=config.get('num_intra_layers', 2),
        num_cross_layers=config.get('num_cross_layers', 2),
        num_global_layers=config.get('num_global_layers', 2),
        pretrained=False,
        modality_dropout_prob=0.0,
        use_gating=config.get('use_gating', True)
    ).to(device)

    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("Model loaded successfully")

    if args.demo:
        # Demo mode: use synthetic data
        print("Using synthetic demo data")
        dataset = SyntheticTriModalDataset(
            num_samples=5,
            img_size=args.img_size
        )

        for i in range(min(3, len(dataset))):
            sample = dataset[i]
            mamm = sample['mamm'].unsqueeze(0)
            us = sample['us'].unsqueeze(0)
            therm = sample['therm'].unsqueeze(0)

            sample_name = args.sample if args.sample else f'demo_sample_{i}'
            visualize_sample(model, mamm, us, therm, str(output_dir), sample_name, device)

    else:
        # Load real images
        transform = get_default_transforms(args.img_size, is_train=False)

        def load_image(path):
            if path is None:
                return torch.zeros(1, 3, args.img_size, args.img_size)
            img = Image.open(path).convert('RGB')
            return transform(img).unsqueeze(0)

        mamm = load_image(args.mamm_image)
        us = load_image(args.us_image)
        therm = load_image(args.therm_image)

        sample_name = args.sample if args.sample else 'custom_sample'
        visualize_sample(model, mamm, us, therm, str(output_dir), sample_name, device)

    print("\nVisualization complete!")


if __name__ == '__main__':
    main()
