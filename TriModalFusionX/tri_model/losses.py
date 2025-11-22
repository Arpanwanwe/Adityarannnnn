"""
Loss Functions for TriModalFusionX

This module provides various loss functions for training the multimodal
breast cancer detection model.

Loss Functions:
- FocalLoss: Class-balanced focal loss for handling imbalanced data
- supcon_loss: Supervised contrastive loss for multimodal alignment
- dice_loss: Dice loss for segmentation tasks
- segmentation_loss: Combined Dice + BCE loss for segmentation

DISCLAIMER: Research prototype only - NOT for clinical use.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Tuple


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        alpha: Weighting factor for classes. Can be:
            - float: Applied to positive class (binary)
            - Tensor: Per-class weights
            - None: No weighting
        gamma: Focusing parameter (reduces loss for well-classified samples)
        reduction: 'none', 'mean', or 'sum'
        label_smoothing: Label smoothing factor
    """

    def __init__(
        self,
        alpha: Optional[float] = 0.25,
        gamma: float = 2.0,
        reduction: str = 'mean',
        label_smoothing: float = 0.0
    ):
        super().__init__()

        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.label_smoothing = label_smoothing

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute focal loss.

        Args:
            inputs: Predicted logits of shape (N, C) or (N,)
            targets: Ground truth labels of shape (N,)

        Returns:
            Loss value
        """
        # Handle binary vs multi-class
        if inputs.dim() == 1 or inputs.shape[1] == 1:
            # Binary classification
            inputs = inputs.view(-1)
            probs = torch.sigmoid(inputs)
            targets = targets.float()

            # Apply label smoothing
            if self.label_smoothing > 0:
                targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing

            # Compute focal weight
            p_t = probs * targets + (1 - probs) * (1 - targets)
            focal_weight = (1 - p_t) ** self.gamma

            # Compute cross entropy
            ce_loss = F.binary_cross_entropy_with_logits(
                inputs, targets, reduction='none'
            )

            # Apply alpha weighting
            if self.alpha is not None:
                alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
                focal_weight = alpha_t * focal_weight

            loss = focal_weight * ce_loss

        else:
            # Multi-class classification
            num_classes = inputs.shape[1]
            ce_loss = F.cross_entropy(inputs, targets, reduction='none')

            # Get probabilities
            probs = F.softmax(inputs, dim=1)
            p_t = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

            # Compute focal weight
            focal_weight = (1 - p_t) ** self.gamma

            # Apply alpha weighting
            if self.alpha is not None:
                if isinstance(self.alpha, (float, int)):
                    alpha_t = torch.ones_like(targets, dtype=torch.float32) * self.alpha
                else:
                    alpha_t = self.alpha.to(inputs.device)[targets]
                focal_weight = alpha_t * focal_weight

            loss = focal_weight * ce_loss

        # Reduction
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class ClassBalancedFocalLoss(nn.Module):
    """
    Class-balanced focal loss that uses effective number of samples.

    CB(p, y) = (1-β) / (1 - β^n_y) * FL(p, y)

    Args:
        samples_per_class: Number of samples for each class
        beta: Hyperparameter for effective samples (default 0.999)
        gamma: Focal loss gamma parameter
        reduction: 'none', 'mean', or 'sum'
    """

    def __init__(
        self,
        samples_per_class: torch.Tensor,
        beta: float = 0.999,
        gamma: float = 2.0,
        reduction: str = 'mean'
    ):
        super().__init__()

        self.gamma = gamma
        self.reduction = reduction

        # Compute effective number of samples
        effective_num = 1.0 - torch.pow(beta, samples_per_class)
        weights = (1.0 - beta) / (effective_num + 1e-8)

        # Normalize weights
        weights = weights / weights.sum() * len(weights)

        self.register_buffer('weights', weights)

        self.focal_loss = FocalLoss(alpha=None, gamma=gamma, reduction='none')

    def forward(
        self,
        inputs: torch.Tensor,
        targets: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute class-balanced focal loss.

        Args:
            inputs: Predicted logits of shape (N, C)
            targets: Ground truth labels of shape (N,)

        Returns:
            Loss value
        """
        focal = self.focal_loss(inputs, targets)

        # Apply class-balanced weights
        cb_weights = self.weights[targets]
        loss = focal * cb_weights

        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


def supcon_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
    base_temperature: float = 0.07,
    contrast_mode: str = 'all'
) -> torch.Tensor:
    """
    Supervised Contrastive Loss.

    Reference: https://arxiv.org/abs/2004.11362

    Args:
        features: Feature vectors of shape (N, D) or (N, V, D) for V views
        labels: Ground truth labels of shape (N,)
        temperature: Temperature for scaling
        base_temperature: Base temperature for normalization
        contrast_mode: 'one' or 'all' for contrast against one or all samples

    Returns:
        SupCon loss value
    """
    device = features.device

    if features.dim() == 2:
        features = features.unsqueeze(1)  # (N, 1, D)

    batch_size = features.shape[0]
    num_views = features.shape[1]

    # Flatten features for contrast
    contrast_features = features.reshape(-1, features.shape[-1])  # (N*V, D)

    # Normalize features
    contrast_features = F.normalize(contrast_features, dim=1)

    # Compute similarity matrix
    anchor_count = num_views
    anchor_features = contrast_features

    # Similarity matrix
    similarity_matrix = torch.matmul(anchor_features, contrast_features.T) / temperature

    # Create masks
    labels = labels.contiguous().view(-1, 1)
    if labels.shape[0] != batch_size:
        raise ValueError('Num of labels does not match num of features')

    # Expand labels for views
    labels = labels.repeat(num_views, 1)

    # Positive mask: same label, different sample
    mask = torch.eq(labels, labels.T).float().to(device)

    # Self-contrast mask
    logits_mask = torch.scatter(
        torch.ones_like(mask),
        1,
        torch.arange(batch_size * num_views).view(-1, 1).to(device),
        0
    )
    mask = mask * logits_mask

    # Compute log-softmax
    exp_logits = torch.exp(similarity_matrix) * logits_mask
    log_prob = similarity_matrix - torch.log(exp_logits.sum(1, keepdim=True) + 1e-8)

    # Compute mean of log-likelihood over positive pairs
    mask_pos_pairs = mask.sum(1)
    mask_pos_pairs = torch.where(mask_pos_pairs < 1e-6, torch.ones_like(mask_pos_pairs), mask_pos_pairs)

    mean_log_prob_pos = (mask * log_prob).sum(1) / mask_pos_pairs

    # Loss
    loss = -(temperature / base_temperature) * mean_log_prob_pos
    loss = loss.view(num_views, batch_size).mean()

    return loss


def multimodal_contrastive_loss(
    modality_features: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    temperature: float = 0.1
) -> torch.Tensor:
    """
    Multimodal contrastive loss for aligning representations across modalities.

    Pulls together features from the same patient/class across modalities.

    Args:
        modality_features: Dict of modality features {'mamm', 'us', 'therm'}
        labels: Ground truth labels
        temperature: Temperature for scaling

    Returns:
        Contrastive loss value
    """
    # Stack available modalities
    available = []
    for key in ['mamm', 'us', 'therm']:
        if key in modality_features:
            available.append(modality_features[key])

    if len(available) < 2:
        return torch.tensor(0.0, device=labels.device)

    # Stack as views
    features = torch.stack(available, dim=1)  # (B, num_modalities, D)

    return supcon_loss(features, labels, temperature=temperature)


def dice_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    smooth: float = 1.0,
    reduction: str = 'mean'
) -> torch.Tensor:
    """
    Dice loss for segmentation.

    Dice = 2 * |A ∩ B| / (|A| + |B|)

    Args:
        pred: Predicted logits or probabilities of shape (N, 1, H, W)
        target: Ground truth masks of shape (N, 1, H, W)
        smooth: Smoothing factor to avoid division by zero
        reduction: 'none', 'mean', or 'sum'

    Returns:
        Dice loss value
    """
    # Apply sigmoid if needed
    if pred.min() < 0 or pred.max() > 1:
        pred = torch.sigmoid(pred)

    # Flatten
    pred_flat = pred.view(pred.shape[0], -1)
    target_flat = target.view(target.shape[0], -1)

    # Compute intersection and union
    intersection = (pred_flat * target_flat).sum(dim=1)
    union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)

    # Dice coefficient
    dice = (2.0 * intersection + smooth) / (union + smooth)

    # Dice loss
    loss = 1.0 - dice

    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    return loss


def segmentation_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    dice_weight: float = 0.5,
    bce_weight: float = 0.5,
    pos_weight: Optional[float] = None
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Combined segmentation loss (Dice + BCE).

    Args:
        pred: Predicted logits of shape (N, 1, H, W)
        target: Ground truth masks of shape (N, 1, H, W)
        dice_weight: Weight for Dice loss
        bce_weight: Weight for BCE loss
        pos_weight: Positive class weight for BCE

    Returns:
        total_loss: Combined loss value
        loss_dict: Dict with individual loss components
    """
    # Dice loss
    dice = dice_loss(pred, target, reduction='mean')

    # BCE loss
    if pos_weight is not None:
        pos_weight_tensor = torch.tensor([pos_weight], device=pred.device)
        bce = F.binary_cross_entropy_with_logits(
            pred, target, pos_weight=pos_weight_tensor
        )
    else:
        bce = F.binary_cross_entropy_with_logits(pred, target)

    # Combined loss
    total = dice_weight * dice + bce_weight * bce

    loss_dict = {
        'dice': dice,
        'bce': bce,
        'total': total
    }

    return total, loss_dict


class MultiTaskLoss(nn.Module):
    """
    Multi-task loss for TriModalFusionX.

    Combines:
    - Main classification loss (focal)
    - Auxiliary classification losses per modality
    - Contrastive loss for multimodal alignment
    - Segmentation loss (if masks provided)

    Args:
        focal_alpha: Alpha for focal loss
        focal_gamma: Gamma for focal loss
        aux_weight: Weight for auxiliary classification losses
        contrastive_weight: Weight for contrastive loss
        segmentation_weight: Weight for segmentation loss
    """

    def __init__(
        self,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
        aux_weight: float = 0.2,
        contrastive_weight: float = 0.1,
        segmentation_weight: float = 0.1
    ):
        super().__init__()

        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.aux_weight = aux_weight
        self.contrastive_weight = contrastive_weight
        self.segmentation_weight = segmentation_weight

    def forward(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        masks: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute multi-task loss.

        Args:
            outputs: Model outputs dict with keys:
                - 'logits': Main classification logits
                - 'aux_logits': Dict of auxiliary logits
                - 'modality_features': Dict of modality features
                - 'seg_pred': Segmentation predictions (optional)
            targets: Ground truth labels
            masks: Ground truth segmentation masks (optional)

        Returns:
            total_loss: Combined loss value
            loss_dict: Dict with individual loss components
        """
        loss_dict = {}

        # Main classification loss
        main_loss = self.focal_loss(outputs['logits'], targets)
        loss_dict['main'] = main_loss

        total_loss = main_loss

        # Auxiliary classification losses
        if 'aux_logits' in outputs and outputs['aux_logits']:
            aux_loss = 0.0
            aux_count = 0
            for modality, aux_logits in outputs['aux_logits'].items():
                if aux_logits is not None:
                    aux_l = self.focal_loss(aux_logits, targets)
                    loss_dict[f'aux_{modality}'] = aux_l
                    aux_loss += aux_l
                    aux_count += 1

            if aux_count > 0:
                aux_loss = aux_loss / aux_count
                loss_dict['aux_total'] = aux_loss
                total_loss = total_loss + self.aux_weight * aux_loss

        # Contrastive loss
        if 'modality_features' in outputs and self.contrastive_weight > 0:
            con_loss = multimodal_contrastive_loss(
                outputs['modality_features'],
                targets
            )
            loss_dict['contrastive'] = con_loss
            total_loss = total_loss + self.contrastive_weight * con_loss

        # Segmentation loss
        if masks is not None and 'seg_pred' in outputs:
            seg_loss, seg_dict = segmentation_loss(
                outputs['seg_pred'],
                masks
            )
            loss_dict['seg_dice'] = seg_dict['dice']
            loss_dict['seg_bce'] = seg_dict['bce']
            loss_dict['seg_total'] = seg_loss
            total_loss = total_loss + self.segmentation_weight * seg_loss

        loss_dict['total'] = total_loss

        return total_loss, loss_dict


if __name__ == '__main__':
    # Test losses
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Test focal loss
    focal = FocalLoss(alpha=0.25, gamma=2.0)
    logits = torch.randn(8, 2).to(device)
    targets = torch.randint(0, 2, (8,)).to(device)
    loss = focal(logits, targets)
    print(f"Focal loss: {loss.item():.4f}")

    # Test supcon loss
    features = torch.randn(8, 2, 256).to(device)  # 8 samples, 2 views, 256 dim
    con_loss = supcon_loss(features, targets)
    print(f"SupCon loss: {con_loss.item():.4f}")

    # Test dice loss
    pred = torch.randn(4, 1, 64, 64).to(device)
    mask = (torch.randn(4, 1, 64, 64) > 0).float().to(device)
    d_loss = dice_loss(pred, mask)
    print(f"Dice loss: {d_loss.item():.4f}")

    # Test segmentation loss
    seg_loss, seg_dict = segmentation_loss(pred, mask)
    print(f"Segmentation loss: {seg_loss.item():.4f}")

    print("All loss tests passed!")
