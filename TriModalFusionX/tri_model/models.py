"""
TriModalFusionX Model Architecture

This module implements the TriModalFusionX architecture for multimodal breast cancer
detection, fusing mammography, ultrasound, and thermography modalities.

Architecture Components:
- TimmEncoder: Modality-specific CNN encoders using timm backbones
- CrossModalTransformer: Cross-modal fusion transformer with attention
- ModalityGating: Learnable per-sample modality weighting
- TriModalFusionX_v2: Complete fusion model with modality dropout

DISCLAIMER: Research prototype only - NOT for clinical use.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union
import timm
import math


class TimmEncoder(nn.Module):
    """
    Modality-specific CNN encoder using timm backbones.

    Returns spatial patch tokens and a pooled feature vector.

    Args:
        backbone_name: Name of timm model (e.g., 'efficientnetv2_s', 'regnetx_016')
        pretrained: Whether to use pretrained weights
        output_stride: Output stride for feature extraction
        freeze_bn: Whether to freeze batch normalization layers
    """

    def __init__(
        self,
        backbone_name: str = 'efficientnetv2_s',
        pretrained: bool = True,
        output_stride: int = 32,
        freeze_bn: bool = False,
        drop_rate: float = 0.0
    ):
        super().__init__()

        self.backbone_name = backbone_name

        # Create model with features_only=True to get intermediate features
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            features_only=True,
            drop_rate=drop_rate
        )

        # Get feature info
        self.feature_info = self.backbone.feature_info
        self.num_features = self.feature_info[-1]['num_chs']

        # Global average pooling for pooled vector
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        if freeze_bn:
            self._freeze_bn()

    def _freeze_bn(self):
        """Freeze batch normalization layers."""
        for module in self.modules():
            if isinstance(module, (nn.BatchNorm2d, nn.SyncBatchNorm)):
                module.eval()
                for param in module.parameters():
                    param.requires_grad = False

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (B, C, H, W)

        Returns:
            patch_tokens: Spatial feature map of shape (B, num_features, h, w)
            pooled: Pooled vector of shape (B, num_features)
        """
        features = self.backbone(x)
        patch_tokens = features[-1]  # Last feature map

        pooled = self.global_pool(patch_tokens).flatten(1)

        return patch_tokens, pooled

    def get_last_conv_layer(self) -> nn.Module:
        """Get the last convolutional layer for Grad-CAM."""
        # Navigate to the last convolutional layer
        for name, module in reversed(list(self.backbone.named_modules())):
            if isinstance(module, nn.Conv2d):
                return module
        raise ValueError("No Conv2d layer found in backbone")


class ModalityProjection(nn.Module):
    """
    Projects modality features to a common embedding space.

    Args:
        input_dim: Input feature dimension
        embed_dim: Output embedding dimension
        dropout: Dropout rate
    """

    def __init__(
        self,
        input_dim: int,
        embed_dim: int,
        dropout: float = 0.1
    ):
        super().__init__()

        self.projection = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projection(x)


class MultiHeadCrossAttention(nn.Module):
    """
    Multi-head cross-attention layer that returns attention weights.

    Args:
        embed_dim: Embedding dimension
        num_heads: Number of attention heads
        dropout: Dropout rate
        bias: Whether to use bias in projections
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        dropout: float = 0.1,
        bias: bool = True
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

        self.dropout = nn.Dropout(dropout)

        # Store attention weights for visualization
        self.attn_weights = None

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        need_weights: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass.

        Args:
            query: Query tensor of shape (B, Tq, D)
            key: Key tensor of shape (B, Tk, D)
            value: Value tensor of shape (B, Tk, D)
            need_weights: Whether to return attention weights

        Returns:
            output: Output tensor of shape (B, Tq, D)
            attn_weights: Attention weights of shape (B, num_heads, Tq, Tk) if need_weights
        """
        B, Tq, _ = query.shape
        Tk = key.shape[1]

        # Project and reshape
        q = self.q_proj(query).view(B, Tq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, Tk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, Tk, self.num_heads, self.head_dim).transpose(1, 2)

        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        self.attn_weights = attn.detach()  # Store for visualization
        attn = self.dropout(attn)

        # Output
        out = (attn @ v).transpose(1, 2).reshape(B, Tq, self.embed_dim)
        out = self.out_proj(out)

        if need_weights:
            return out, self.attn_weights
        return out, None


class IntraModalityBlock(nn.Module):
    """
    Intra-modality refinement block using self-attention.

    Args:
        embed_dim: Embedding dimension
        num_heads: Number of attention heads
        mlp_ratio: MLP hidden dimension ratio
        dropout: Dropout rate
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(embed_dim)
        self.self_attn = MultiHeadCrossAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)

        mlp_hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, embed_dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Self-attention block with residual connections."""
        normed = self.norm1(x)
        attn_out, _ = self.self_attn(normed, normed, normed)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class CrossModalityBlock(nn.Module):
    """
    Cross-modality attention block where one modality queries others.

    Args:
        embed_dim: Embedding dimension
        num_heads: Number of attention heads
        mlp_ratio: MLP hidden dimension ratio
        dropout: Dropout rate
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1
    ):
        super().__init__()

        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.cross_attn = MultiHeadCrossAttention(embed_dim, num_heads, dropout)
        self.norm_mlp = nn.LayerNorm(embed_dim)

        mlp_hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, embed_dim),
            nn.Dropout(dropout)
        )

        # Store attention weights for visualization
        self.attn_weights = None

    def forward(
        self,
        query_modality: torch.Tensor,
        key_value_modality: torch.Tensor,
        need_weights: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Cross-attention from query modality to key-value modality.

        Args:
            query_modality: Query modality features (B, Tq, D)
            key_value_modality: Key-value modality features (B, Tkv, D)
            need_weights: Whether to return attention weights

        Returns:
            output: Updated query modality features
            attn_weights: Cross-attention weights if need_weights
        """
        q = self.norm_q(query_modality)
        kv = self.norm_kv(key_value_modality)

        attn_out, attn_weights = self.cross_attn(q, kv, kv, need_weights=need_weights)
        self.attn_weights = attn_weights

        x = query_modality + attn_out
        x = x + self.mlp(self.norm_mlp(x))

        return x, attn_weights


class CrossModalTransformer(nn.Module):
    """
    Cross-Modal Fusion Transformer (CMF) for multimodal feature fusion.

    Architecture:
    1. Intra-modality refinement blocks
    2. Cross-attention blocks (each modality queries others)
    3. Global self-attention blocks

    Args:
        embed_dim: Embedding dimension
        num_heads: Number of attention heads
        num_intra_layers: Number of intra-modality layers
        num_cross_layers: Number of cross-modality layers
        num_global_layers: Number of global self-attention layers
        mlp_ratio: MLP hidden dimension ratio
        dropout: Dropout rate
    """

    def __init__(
        self,
        embed_dim: int = 512,
        num_heads: int = 8,
        num_intra_layers: int = 2,
        num_cross_layers: int = 2,
        num_global_layers: int = 2,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1
    ):
        super().__init__()

        self.embed_dim = embed_dim

        # Learnable modality tokens
        self.mamm_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.us_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.therm_token = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        # Modality positional encodings
        self.mamm_pos = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.us_pos = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.therm_pos = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        # Intra-modality blocks
        self.intra_mamm = nn.ModuleList([
            IntraModalityBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(num_intra_layers)
        ])
        self.intra_us = nn.ModuleList([
            IntraModalityBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(num_intra_layers)
        ])
        self.intra_therm = nn.ModuleList([
            IntraModalityBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(num_intra_layers)
        ])

        # Cross-modality blocks
        self.cross_layers = nn.ModuleList()
        for _ in range(num_cross_layers):
            layer = nn.ModuleDict({
                'mamm_to_us': CrossModalityBlock(embed_dim, num_heads, mlp_ratio, dropout),
                'mamm_to_therm': CrossModalityBlock(embed_dim, num_heads, mlp_ratio, dropout),
                'us_to_mamm': CrossModalityBlock(embed_dim, num_heads, mlp_ratio, dropout),
                'us_to_therm': CrossModalityBlock(embed_dim, num_heads, mlp_ratio, dropout),
                'therm_to_mamm': CrossModalityBlock(embed_dim, num_heads, mlp_ratio, dropout),
                'therm_to_us': CrossModalityBlock(embed_dim, num_heads, mlp_ratio, dropout),
            })
            self.cross_layers.append(layer)

        # Global self-attention blocks
        self.global_layers = nn.ModuleList([
            IntraModalityBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(num_global_layers)
        ])

        # Final layer norm
        self.final_norm = nn.LayerNorm(embed_dim)

        # Store cross-attention weights for visualization
        self.cross_attn_weights = {}

    def forward(
        self,
        mamm_features: torch.Tensor,
        us_features: torch.Tensor,
        therm_features: torch.Tensor,
        present_mask: Optional[Dict[str, bool]] = None,
        collect_attention: bool = False
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Forward pass for cross-modal fusion.

        Args:
            mamm_features: Mammography features (B, T, D)
            us_features: Ultrasound features (B, T, D)
            therm_features: Thermography features (B, T, D)
            present_mask: Dict indicating which modalities are present
            collect_attention: Whether to collect cross-attention weights

        Returns:
            fused_features: Fused multimodal features (B, D)
            modality_features: Dict of per-modality features
        """
        B = mamm_features.shape[0]

        if present_mask is None:
            present_mask = {'mamm': True, 'us': True, 'therm': True}

        # Add modality tokens and positional encodings
        mamm_token = self.mamm_token.expand(B, -1, -1)
        us_token = self.us_token.expand(B, -1, -1)
        therm_token = self.therm_token.expand(B, -1, -1)

        mamm = torch.cat([mamm_token, mamm_features + self.mamm_pos], dim=1)
        us = torch.cat([us_token, us_features + self.us_pos], dim=1)
        therm = torch.cat([therm_token, therm_features + self.therm_pos], dim=1)

        # Intra-modality refinement
        if present_mask.get('mamm', True):
            for block in self.intra_mamm:
                mamm = block(mamm)

        if present_mask.get('us', True):
            for block in self.intra_us:
                us = block(us)

        if present_mask.get('therm', True):
            for block in self.intra_therm:
                therm = block(therm)

        # Cross-modality attention
        self.cross_attn_weights = {}
        for layer_idx, cross_layer in enumerate(self.cross_layers):
            mamm_new, us_new, therm_new = mamm, us, therm

            if present_mask.get('mamm', True) and present_mask.get('us', True):
                m2u, w = cross_layer['mamm_to_us'](mamm, us, need_weights=collect_attention)
                u2m, _ = cross_layer['us_to_mamm'](us, mamm, need_weights=collect_attention)
                mamm_new = mamm_new + m2u - mamm
                us_new = us_new + u2m - us
                if collect_attention and w is not None:
                    self.cross_attn_weights[f'layer{layer_idx}_mamm_to_us'] = w

            if present_mask.get('mamm', True) and present_mask.get('therm', True):
                m2t, w = cross_layer['mamm_to_therm'](mamm, therm, need_weights=collect_attention)
                t2m, _ = cross_layer['therm_to_mamm'](therm, mamm, need_weights=collect_attention)
                mamm_new = mamm_new + m2t - mamm
                therm_new = therm_new + t2m - therm
                if collect_attention and w is not None:
                    self.cross_attn_weights[f'layer{layer_idx}_mamm_to_therm'] = w

            if present_mask.get('us', True) and present_mask.get('therm', True):
                u2t, w = cross_layer['us_to_therm'](us, therm, need_weights=collect_attention)
                t2u, _ = cross_layer['therm_to_us'](therm, us, need_weights=collect_attention)
                us_new = us_new + u2t - us
                therm_new = therm_new + t2u - therm
                if collect_attention and w is not None:
                    self.cross_attn_weights[f'layer{layer_idx}_us_to_therm'] = w

            mamm, us, therm = mamm_new, us_new, therm_new

        # Concatenate modalities for global attention
        modalities_present = []
        if present_mask.get('mamm', True):
            modalities_present.append(mamm)
        if present_mask.get('us', True):
            modalities_present.append(us)
        if present_mask.get('therm', True):
            modalities_present.append(therm)

        if len(modalities_present) == 0:
            raise ValueError("At least one modality must be present")

        global_features = torch.cat(modalities_present, dim=1)

        # Global self-attention
        for block in self.global_layers:
            global_features = block(global_features)

        global_features = self.final_norm(global_features)

        # Pool to get final fused features (mean over sequence)
        fused = global_features.mean(dim=1)

        # Extract modality-specific features (first token is modality token)
        modality_features = {}
        if present_mask.get('mamm', True):
            modality_features['mamm'] = mamm[:, 0, :]
        if present_mask.get('us', True):
            modality_features['us'] = us[:, 0, :]
        if present_mask.get('therm', True):
            modality_features['therm'] = therm[:, 0, :]

        return fused, modality_features


class ModalityGating(nn.Module):
    """
    Learnable gating MLP that produces per-modality weights per sample.

    Args:
        embed_dim: Embedding dimension
        num_modalities: Number of modalities (default 3)
        hidden_dim: Hidden dimension of gating MLP
    """

    def __init__(
        self,
        embed_dim: int,
        num_modalities: int = 3,
        hidden_dim: int = 128
    ):
        super().__init__()

        self.num_modalities = num_modalities

        # Gate network: takes concatenated modality features, outputs weights
        self.gate_net = nn.Sequential(
            nn.Linear(embed_dim * num_modalities, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_modalities),
            nn.Softmax(dim=-1)
        )

    def forward(
        self,
        modality_features: Dict[str, torch.Tensor],
        present_mask: Optional[Dict[str, bool]] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute gating weights and weighted sum of modality features.

        Args:
            modality_features: Dict of modality features {'mamm', 'us', 'therm'}
            present_mask: Which modalities are present

        Returns:
            gated_features: Weighted combination of modality features (B, D)
            gate_weights: Gating weights (B, num_modalities)
        """
        if present_mask is None:
            present_mask = {k: True for k in modality_features.keys()}

        # Get features and handle missing modalities
        B = list(modality_features.values())[0].shape[0]
        D = list(modality_features.values())[0].shape[-1]
        device = list(modality_features.values())[0].device

        mamm = modality_features.get('mamm', torch.zeros(B, D, device=device))
        us = modality_features.get('us', torch.zeros(B, D, device=device))
        therm = modality_features.get('therm', torch.zeros(B, D, device=device))

        # Concatenate and compute gates
        concat_features = torch.cat([mamm, us, therm], dim=-1)
        gate_weights = self.gate_net(concat_features)

        # Mask out missing modalities and renormalize
        mask = torch.tensor([
            present_mask.get('mamm', True),
            present_mask.get('us', True),
            present_mask.get('therm', True)
        ], device=device, dtype=torch.float32)

        gate_weights = gate_weights * mask
        gate_weights = gate_weights / (gate_weights.sum(dim=-1, keepdim=True) + 1e-8)

        # Weighted combination
        stacked = torch.stack([mamm, us, therm], dim=1)  # (B, 3, D)
        gated_features = (stacked * gate_weights.unsqueeze(-1)).sum(dim=1)

        return gated_features, gate_weights


class ClassificationHead(nn.Module):
    """
    Classification head for binary or multi-class classification.

    Args:
        embed_dim: Input embedding dimension
        num_classes: Number of output classes
        dropout: Dropout rate
    """

    def __init__(
        self,
        embed_dim: int,
        num_classes: int = 2,
        dropout: float = 0.3
    ):
        super().__init__()

        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class SegmentationHead(nn.Module):
    """
    Segmentation head for auxiliary segmentation task.

    Args:
        embed_dim: Input embedding dimension
        spatial_size: Output spatial size
        num_classes: Number of segmentation classes
    """

    def __init__(
        self,
        embed_dim: int,
        spatial_size: int = 14,
        num_classes: int = 1
    ):
        super().__init__()

        self.spatial_size = spatial_size

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, 256, 4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, num_classes, 1)
        )

    def forward(self, x: torch.Tensor, target_size: Tuple[int, int] = (224, 224)) -> torch.Tensor:
        """
        Args:
            x: Feature tensor (B, D) or (B, T, D)
            target_size: Output spatial size
        """
        B = x.shape[0]
        D = x.shape[-1]

        # Reshape to spatial
        x = x.view(B, D, 1, 1)
        x = x.expand(-1, -1, self.spatial_size, self.spatial_size)

        # Decode
        x = self.decoder(x)

        # Resize to target
        x = F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)

        return x


class TriModalFusionX(nn.Module):
    """
    TriModalFusionX: Multimodal Breast Cancer Detection Model.

    This is a simpler version with concatenation-based fusion.
    For the full cross-attention version, use TriModalFusionX_v2.

    Args:
        backbone_name: Name of timm backbone
        embed_dim: Embedding dimension
        num_classes: Number of output classes
        pretrained: Whether to use pretrained backbones
        dropout: Dropout rate
    """

    def __init__(
        self,
        backbone_name: str = 'efficientnetv2_s',
        embed_dim: int = 512,
        num_classes: int = 2,
        pretrained: bool = True,
        dropout: float = 0.3
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_classes = num_classes

        # Modality-specific encoders
        self.mamm_encoder = TimmEncoder(backbone_name, pretrained)
        self.us_encoder = TimmEncoder(backbone_name, pretrained)
        self.therm_encoder = TimmEncoder(backbone_name, pretrained)

        encoder_dim = self.mamm_encoder.num_features

        # Projections
        self.mamm_proj = ModalityProjection(encoder_dim, embed_dim, dropout)
        self.us_proj = ModalityProjection(encoder_dim, embed_dim, dropout)
        self.therm_proj = ModalityProjection(encoder_dim, embed_dim, dropout)

        # Simple fusion (concatenation + MLP)
        self.fusion = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim * 2),
            nn.LayerNorm(embed_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim)
        )

        # Classification head
        self.classifier = ClassificationHead(embed_dim, num_classes, dropout)

    def forward(
        self,
        mamm: torch.Tensor,
        us: torch.Tensor,
        therm: torch.Tensor,
        present_mask: Optional[Dict[str, bool]] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            mamm: Mammography images (B, 3, H, W)
            us: Ultrasound images (B, 3, H, W)
            therm: Thermography images (B, 3, H, W)
            present_mask: Dict indicating which modalities are present

        Returns:
            Dict with 'logits', 'features', 'modality_features'
        """
        if present_mask is None:
            present_mask = {'mamm': True, 'us': True, 'therm': True}

        B = mamm.shape[0]
        device = mamm.device

        # Encode modalities
        modality_features = {}

        if present_mask.get('mamm', True):
            _, mamm_pool = self.mamm_encoder(mamm)
            modality_features['mamm'] = self.mamm_proj(mamm_pool)
        else:
            modality_features['mamm'] = torch.zeros(B, self.embed_dim, device=device)

        if present_mask.get('us', True):
            _, us_pool = self.us_encoder(us)
            modality_features['us'] = self.us_proj(us_pool)
        else:
            modality_features['us'] = torch.zeros(B, self.embed_dim, device=device)

        if present_mask.get('therm', True):
            _, therm_pool = self.therm_encoder(therm)
            modality_features['therm'] = self.therm_proj(therm_pool)
        else:
            modality_features['therm'] = torch.zeros(B, self.embed_dim, device=device)

        # Fuse
        concat = torch.cat([
            modality_features['mamm'],
            modality_features['us'],
            modality_features['therm']
        ], dim=-1)

        fused = self.fusion(concat)

        # Classify
        logits = self.classifier(fused)

        return {
            'logits': logits,
            'features': fused,
            'modality_features': modality_features
        }


class TriModalFusionX_v2(nn.Module):
    """
    TriModalFusionX_v2: Advanced Multimodal Breast Cancer Detection Model.

    Full architecture with:
    - Modality-specific CNN encoders (timm backbones)
    - Modality projection + learnable modality tokens
    - Cross-Modal Fusion Transformer (CMF)
    - Modality Gating
    - Modality Dropout during training
    - Multi-task heads (classification + optional auxiliary)

    DISCLAIMER: Research prototype only - NOT for clinical use.

    Args:
        backbone_name: Name of timm backbone
        embed_dim: Embedding dimension
        num_classes: Number of output classes
        num_heads: Number of attention heads
        num_intra_layers: Number of intra-modality layers
        num_cross_layers: Number of cross-modality layers
        num_global_layers: Number of global attention layers
        pretrained: Whether to use pretrained backbones
        dropout: Dropout rate
        modality_dropout_prob: Probability of dropping modalities during training
        use_gating: Whether to use modality gating
        auxiliary_heads: Whether to include auxiliary heads
    """

    def __init__(
        self,
        backbone_name: str = 'efficientnetv2_s',
        embed_dim: int = 512,
        num_classes: int = 2,
        num_heads: int = 8,
        num_intra_layers: int = 2,
        num_cross_layers: int = 2,
        num_global_layers: int = 2,
        pretrained: bool = True,
        dropout: float = 0.3,
        modality_dropout_prob: float = 0.3,
        use_gating: bool = True,
        auxiliary_heads: bool = True
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.modality_dropout_prob = modality_dropout_prob
        self.use_gating = use_gating
        self.auxiliary_heads = auxiliary_heads

        # Modality-specific encoders
        self.mamm_encoder = TimmEncoder(backbone_name, pretrained, drop_rate=dropout)
        self.us_encoder = TimmEncoder(backbone_name, pretrained, drop_rate=dropout)
        self.therm_encoder = TimmEncoder(backbone_name, pretrained, drop_rate=dropout)

        encoder_dim = self.mamm_encoder.num_features

        # Modality projections
        self.mamm_proj = ModalityProjection(encoder_dim, embed_dim, dropout)
        self.us_proj = ModalityProjection(encoder_dim, embed_dim, dropout)
        self.therm_proj = ModalityProjection(encoder_dim, embed_dim, dropout)

        # Spatial projections for patch tokens
        self.mamm_spatial_proj = nn.Conv2d(encoder_dim, embed_dim, 1)
        self.us_spatial_proj = nn.Conv2d(encoder_dim, embed_dim, 1)
        self.therm_spatial_proj = nn.Conv2d(encoder_dim, embed_dim, 1)

        # Cross-Modal Fusion Transformer
        self.cmf = CrossModalTransformer(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_intra_layers=num_intra_layers,
            num_cross_layers=num_cross_layers,
            num_global_layers=num_global_layers,
            dropout=dropout
        )

        # Modality Gating
        if use_gating:
            self.gating = ModalityGating(embed_dim, num_modalities=3)

        # Main classification head
        self.classifier = ClassificationHead(embed_dim, num_classes, dropout)

        # Auxiliary heads
        if auxiliary_heads:
            self.mamm_aux_classifier = ClassificationHead(embed_dim, num_classes, dropout)
            self.us_aux_classifier = ClassificationHead(embed_dim, num_classes, dropout)
            self.therm_aux_classifier = ClassificationHead(embed_dim, num_classes, dropout)

        # Store for visualization
        self.cross_attn_weights = {}

    def _apply_modality_dropout(
        self,
        present_mask: Dict[str, bool]
    ) -> Dict[str, bool]:
        """
        Apply modality dropout during training.
        Randomly drops 0, 1, or 2 modalities (always keeps at least 1).
        """
        if not self.training or self.modality_dropout_prob <= 0:
            return present_mask

        modalities = ['mamm', 'us', 'therm']
        present = [k for k in modalities if present_mask.get(k, True)]

        if len(present) <= 1:
            return present_mask

        # Randomly decide how many to drop (0, 1, or 2)
        if torch.rand(1).item() < self.modality_dropout_prob:
            num_to_drop = torch.randint(1, len(present), (1,)).item()
            to_drop = torch.randperm(len(present))[:num_to_drop].tolist()

            new_mask = present_mask.copy()
            for idx in to_drop:
                new_mask[present[idx]] = False

            return new_mask

        return present_mask

    def forward(
        self,
        mamm: torch.Tensor,
        us: torch.Tensor,
        therm: torch.Tensor,
        present_mask: Optional[Dict[str, bool]] = None,
        collect_attention: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            mamm: Mammography images (B, 3, H, W)
            us: Ultrasound images (B, 3, H, W)
            therm: Thermography images (B, 3, H, W)
            present_mask: Dict indicating which modalities are present
            collect_attention: Whether to collect attention weights for visualization

        Returns:
            Dict with keys:
                - 'logits': Main classification logits
                - 'features': Fused feature vector
                - 'gate_weights': Modality gating weights (if use_gating)
                - 'aux_logits': Dict of auxiliary logits (if auxiliary_heads)
                - 'modality_features': Dict of per-modality features
        """
        if present_mask is None:
            present_mask = {'mamm': True, 'us': True, 'therm': True}

        # Apply modality dropout during training
        effective_mask = self._apply_modality_dropout(present_mask)

        B = mamm.shape[0]
        device = mamm.device

        # Encode each modality
        mamm_tokens = us_tokens = therm_tokens = None
        modality_pools = {}

        if effective_mask.get('mamm', True):
            mamm_spatial, mamm_pool = self.mamm_encoder(mamm)
            mamm_spatial = self.mamm_spatial_proj(mamm_spatial)
            B, C, H, W = mamm_spatial.shape
            mamm_tokens = mamm_spatial.flatten(2).transpose(1, 2)  # (B, HW, C)
            modality_pools['mamm'] = self.mamm_proj(mamm_pool)
        else:
            mamm_tokens = torch.zeros(B, 1, self.embed_dim, device=device)
            modality_pools['mamm'] = torch.zeros(B, self.embed_dim, device=device)

        if effective_mask.get('us', True):
            us_spatial, us_pool = self.us_encoder(us)
            us_spatial = self.us_spatial_proj(us_spatial)
            us_tokens = us_spatial.flatten(2).transpose(1, 2)
            modality_pools['us'] = self.us_proj(us_pool)
        else:
            us_tokens = torch.zeros(B, 1, self.embed_dim, device=device)
            modality_pools['us'] = torch.zeros(B, self.embed_dim, device=device)

        if effective_mask.get('therm', True):
            therm_spatial, therm_pool = self.therm_encoder(therm)
            therm_spatial = self.therm_spatial_proj(therm_spatial)
            therm_tokens = therm_spatial.flatten(2).transpose(1, 2)
            modality_pools['therm'] = self.therm_proj(therm_pool)
        else:
            therm_tokens = torch.zeros(B, 1, self.embed_dim, device=device)
            modality_pools['therm'] = torch.zeros(B, self.embed_dim, device=device)

        # Cross-modal fusion
        fused, modality_features = self.cmf(
            mamm_tokens, us_tokens, therm_tokens,
            present_mask=effective_mask,
            collect_attention=collect_attention
        )

        if collect_attention:
            self.cross_attn_weights = self.cmf.cross_attn_weights

        # Modality gating
        gate_weights = None
        if self.use_gating:
            gated, gate_weights = self.gating(modality_features, effective_mask)
            # Combine gated features with transformer output
            fused = fused + gated

        # Main classification
        logits = self.classifier(fused)

        # Auxiliary classifications
        aux_logits = {}
        if self.auxiliary_heads:
            if effective_mask.get('mamm', True):
                aux_logits['mamm'] = self.mamm_aux_classifier(modality_features['mamm'])
            if effective_mask.get('us', True):
                aux_logits['us'] = self.us_aux_classifier(modality_features['us'])
            if effective_mask.get('therm', True):
                aux_logits['therm'] = self.therm_aux_classifier(modality_features['therm'])

        return {
            'logits': logits,
            'features': fused,
            'gate_weights': gate_weights,
            'aux_logits': aux_logits,
            'modality_features': modality_features,
            'effective_mask': effective_mask
        }

    def get_encoder_layers(self) -> Dict[str, nn.Module]:
        """Get encoder layers for Grad-CAM visualization."""
        return {
            'mamm': self.mamm_encoder,
            'us': self.us_encoder,
            'therm': self.therm_encoder
        }


def create_model(
    model_name: str = 'trimodalfusionx_v2',
    **kwargs
) -> nn.Module:
    """
    Factory function to create models.

    Args:
        model_name: Model name ('trimodalfusionx' or 'trimodalfusionx_v2')
        **kwargs: Model arguments

    Returns:
        Model instance
    """
    models = {
        'trimodalfusionx': TriModalFusionX,
        'trimodalfusionx_v2': TriModalFusionX_v2
    }

    if model_name.lower() not in models:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(models.keys())}")

    return models[model_name.lower()](**kwargs)


if __name__ == '__main__':
    # Quick test
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = TriModalFusionX_v2(
        backbone_name='efficientnetv2_s',
        embed_dim=256,
        num_classes=2,
        pretrained=False  # Use False for quick test
    ).to(device)

    # Dummy inputs
    B = 2
    mamm = torch.randn(B, 3, 224, 224).to(device)
    us = torch.randn(B, 3, 224, 224).to(device)
    therm = torch.randn(B, 3, 224, 224).to(device)

    model.eval()
    with torch.no_grad():
        output = model(mamm, us, therm, collect_attention=True)

    print(f"Logits shape: {output['logits'].shape}")
    print(f"Features shape: {output['features'].shape}")
    print(f"Gate weights: {output['gate_weights']}")
    print(f"Cross-attention layers: {list(model.cross_attn_weights.keys())}")
    print("Model test passed!")
