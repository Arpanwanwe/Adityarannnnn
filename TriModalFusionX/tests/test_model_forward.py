#!/usr/bin/env python3
"""
Unit Tests for TriModalFusionX Models

Tests basic functionality:
- Model instantiation
- Forward pass with synthetic data
- Output shape verification
- Checkpoint saving/loading

DISCLAIMER: Research prototype only - NOT for clinical use.
"""

import os
import sys
import tempfile
from pathlib import Path
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent))

from tri_model.models import (
    TimmEncoder,
    CrossModalTransformer,
    TriModalFusionX,
    TriModalFusionX_v2,
    ModalityGating,
    create_model
)
from tri_model.losses import FocalLoss, supcon_loss, dice_loss, MultiTaskLoss
from tri_model.datasets import SyntheticTriModalDataset


class TestTimmEncoder:
    """Tests for TimmEncoder."""

    def test_encoder_creation(self):
        """Test encoder instantiation."""
        encoder = TimmEncoder(
            backbone_name='efficientnetv2_s',
            pretrained=False
        )
        assert encoder is not None
        assert encoder.num_features > 0

    def test_encoder_forward(self):
        """Test encoder forward pass."""
        encoder = TimmEncoder(
            backbone_name='efficientnetv2_s',
            pretrained=False
        )

        x = torch.randn(2, 3, 224, 224)
        patch_tokens, pooled = encoder(x)

        assert patch_tokens.dim() == 4  # B, C, H, W
        assert pooled.dim() == 2  # B, C
        assert pooled.shape[0] == 2
        assert pooled.shape[1] == encoder.num_features


class TestCrossModalTransformer:
    """Tests for CrossModalTransformer."""

    def test_cmf_creation(self):
        """Test CMF instantiation."""
        cmf = CrossModalTransformer(
            embed_dim=256,
            num_heads=8,
            num_intra_layers=2,
            num_cross_layers=2,
            num_global_layers=2
        )
        assert cmf is not None

    def test_cmf_forward(self):
        """Test CMF forward pass."""
        cmf = CrossModalTransformer(
            embed_dim=256,
            num_heads=8,
            num_intra_layers=1,
            num_cross_layers=1,
            num_global_layers=1
        )

        B, T, D = 2, 49, 256  # batch, tokens, dim
        mamm = torch.randn(B, T, D)
        us = torch.randn(B, T, D)
        therm = torch.randn(B, T, D)

        fused, modality_features = cmf(mamm, us, therm)

        assert fused.shape == (B, D)
        assert 'mamm' in modality_features
        assert 'us' in modality_features
        assert 'therm' in modality_features


class TestTriModalFusionX:
    """Tests for TriModalFusionX models."""

    @pytest.fixture
    def device(self):
        return torch.device('cpu')

    @pytest.fixture
    def dummy_batch(self, device):
        B = 2
        return {
            'mamm': torch.randn(B, 3, 224, 224).to(device),
            'us': torch.randn(B, 3, 224, 224).to(device),
            'therm': torch.randn(B, 3, 224, 224).to(device),
            'labels': torch.randint(0, 2, (B,)).to(device)
        }

    def test_trimodalfusionx_creation(self, device):
        """Test simple model creation."""
        model = TriModalFusionX(
            backbone_name='efficientnetv2_s',
            embed_dim=256,
            num_classes=2,
            pretrained=False
        ).to(device)

        assert model is not None
        num_params = sum(p.numel() for p in model.parameters())
        assert num_params > 0

    def test_trimodalfusionx_forward(self, device, dummy_batch):
        """Test simple model forward pass."""
        model = TriModalFusionX(
            backbone_name='efficientnetv2_s',
            embed_dim=256,
            num_classes=2,
            pretrained=False
        ).to(device)

        model.eval()
        with torch.no_grad():
            outputs = model(
                dummy_batch['mamm'],
                dummy_batch['us'],
                dummy_batch['therm']
            )

        assert 'logits' in outputs
        assert outputs['logits'].shape == (2, 2)
        assert 'features' in outputs
        assert 'modality_features' in outputs

    def test_trimodalfusionx_v2_creation(self, device):
        """Test advanced model creation."""
        model = TriModalFusionX_v2(
            backbone_name='efficientnetv2_s',
            embed_dim=256,
            num_classes=2,
            num_heads=8,
            num_intra_layers=1,
            num_cross_layers=1,
            num_global_layers=1,
            pretrained=False,
            use_gating=True,
            auxiliary_heads=True
        ).to(device)

        assert model is not None

    def test_trimodalfusionx_v2_forward(self, device, dummy_batch):
        """Test advanced model forward pass."""
        model = TriModalFusionX_v2(
            backbone_name='efficientnetv2_s',
            embed_dim=256,
            num_classes=2,
            num_heads=8,
            num_intra_layers=1,
            num_cross_layers=1,
            num_global_layers=1,
            pretrained=False,
            modality_dropout_prob=0.0,  # Disable for testing
            use_gating=True,
            auxiliary_heads=True
        ).to(device)

        model.eval()
        with torch.no_grad():
            outputs = model(
                dummy_batch['mamm'],
                dummy_batch['us'],
                dummy_batch['therm'],
                collect_attention=True
            )

        assert 'logits' in outputs
        assert outputs['logits'].shape == (2, 2)
        assert 'features' in outputs
        assert 'gate_weights' in outputs
        assert 'aux_logits' in outputs
        assert 'modality_features' in outputs

    def test_modality_dropout(self, device, dummy_batch):
        """Test modality dropout during training."""
        model = TriModalFusionX_v2(
            backbone_name='efficientnetv2_s',
            embed_dim=256,
            num_classes=2,
            pretrained=False,
            modality_dropout_prob=0.5
        ).to(device)

        model.train()
        # Run multiple times to trigger dropout
        for _ in range(5):
            outputs = model(
                dummy_batch['mamm'],
                dummy_batch['us'],
                dummy_batch['therm']
            )
            assert 'logits' in outputs

    def test_checkpoint_save_load(self, device, dummy_batch, tmp_path):
        """Test checkpoint saving and loading."""
        model = TriModalFusionX_v2(
            backbone_name='efficientnetv2_s',
            embed_dim=256,
            num_classes=2,
            pretrained=False
        ).to(device)

        # Forward pass
        model.eval()
        with torch.no_grad():
            outputs1 = model(
                dummy_batch['mamm'],
                dummy_batch['us'],
                dummy_batch['therm']
            )

        # Save checkpoint
        checkpoint_path = tmp_path / 'test_checkpoint.pt'
        torch.save({
            'model_state_dict': model.state_dict(),
            'config': {'embed_dim': 256}
        }, checkpoint_path)

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model2 = TriModalFusionX_v2(
            backbone_name='efficientnetv2_s',
            embed_dim=256,
            num_classes=2,
            pretrained=False
        ).to(device)
        model2.load_state_dict(checkpoint['model_state_dict'])

        # Compare outputs
        model2.eval()
        with torch.no_grad():
            outputs2 = model2(
                dummy_batch['mamm'],
                dummy_batch['us'],
                dummy_batch['therm']
            )

        assert torch.allclose(outputs1['logits'], outputs2['logits'], atol=1e-5)


class TestLosses:
    """Tests for loss functions."""

    def test_focal_loss(self):
        """Test focal loss computation."""
        focal = FocalLoss(alpha=0.25, gamma=2.0)

        logits = torch.randn(8, 2)
        targets = torch.randint(0, 2, (8,))

        loss = focal(logits, targets)
        assert loss.dim() == 0  # Scalar
        assert loss.item() >= 0

    def test_supcon_loss(self):
        """Test supervised contrastive loss."""
        features = torch.randn(8, 2, 256)  # 8 samples, 2 views
        labels = torch.randint(0, 2, (8,))

        loss = supcon_loss(features, labels)
        assert loss.dim() == 0
        assert not torch.isnan(loss)

    def test_dice_loss(self):
        """Test dice loss."""
        pred = torch.randn(4, 1, 64, 64)
        target = (torch.randn(4, 1, 64, 64) > 0).float()

        loss = dice_loss(pred, target)
        assert loss.dim() == 0
        assert 0 <= loss.item() <= 1

    def test_multitask_loss(self):
        """Test multi-task loss."""
        criterion = MultiTaskLoss(
            focal_alpha=0.25,
            focal_gamma=2.0,
            aux_weight=0.2,
            contrastive_weight=0.1
        )

        outputs = {
            'logits': torch.randn(4, 2),
            'aux_logits': {
                'mamm': torch.randn(4, 2),
                'us': torch.randn(4, 2)
            },
            'modality_features': {
                'mamm': torch.randn(4, 256),
                'us': torch.randn(4, 256)
            }
        }
        targets = torch.randint(0, 2, (4,))

        total_loss, loss_dict = criterion(outputs, targets)
        assert total_loss.dim() == 0
        assert 'main' in loss_dict
        assert 'total' in loss_dict


class TestDataset:
    """Tests for dataset classes."""

    def test_synthetic_dataset(self):
        """Test synthetic dataset."""
        dataset = SyntheticTriModalDataset(
            num_samples=10,
            img_size=224
        )

        assert len(dataset) == 10

        sample = dataset[0]
        assert 'mamm' in sample
        assert 'us' in sample
        assert 'therm' in sample
        assert 'label' in sample

        assert sample['mamm'].shape == (3, 224, 224)
        assert sample['label'] in [0, 1]


class TestCreateModel:
    """Tests for model factory function."""

    def test_create_model_v1(self):
        """Test creating TriModalFusionX."""
        model = create_model(
            'trimodalfusionx',
            backbone_name='efficientnetv2_s',
            embed_dim=256,
            pretrained=False
        )
        assert isinstance(model, TriModalFusionX)

    def test_create_model_v2(self):
        """Test creating TriModalFusionX_v2."""
        model = create_model(
            'trimodalfusionx_v2',
            backbone_name='efficientnetv2_s',
            embed_dim=256,
            pretrained=False
        )
        assert isinstance(model, TriModalFusionX_v2)


def test_full_training_loop():
    """Integration test: full training loop on synthetic data."""
    device = torch.device('cpu')

    # Create model
    model = TriModalFusionX_v2(
        backbone_name='efficientnetv2_s',
        embed_dim=128,  # Small for speed
        num_classes=2,
        num_heads=4,
        num_intra_layers=1,
        num_cross_layers=1,
        num_global_layers=1,
        pretrained=False,
        modality_dropout_prob=0.0
    ).to(device)

    # Create dataset and loader
    dataset = SyntheticTriModalDataset(num_samples=8, img_size=224)
    loader = torch.utils.data.DataLoader(dataset, batch_size=4)

    # Create loss and optimizer
    criterion = MultiTaskLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Training step
    model.train()
    for batch in loader:
        mamm = batch['mamm'].to(device)
        us = batch['us'].to(device)
        therm = batch['therm'].to(device)
        labels = batch['label'].to(device)

        optimizer.zero_grad()
        outputs = model(mamm, us, therm)
        loss, _ = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        break  # Just one batch for test

    # Save checkpoint
    with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
        checkpoint_path = f.name

    torch.save({
        'model_state_dict': model.state_dict(),
        'epoch': 1,
        'config': {'embed_dim': 128}
    }, checkpoint_path)

    assert os.path.exists(checkpoint_path)
    os.unlink(checkpoint_path)

    print("Full training loop test passed!")


if __name__ == '__main__':
    # Run tests
    pytest.main([__file__, '-v', '--tb=short'])
