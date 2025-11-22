#!/usr/bin/env python3
"""
Ablation Studies for TriModalFusionX

This script provides functionality to run ablation experiments:
- No cross-attention (concatenation fusion only)
- No modality gating
- No modality dropout
- No contrastive pretraining/loss
- Single modality baselines

Usage:
    python ablations.py --config experiments/configs/default.yaml
    python ablations.py --demo --output_dir experiments/results/

DISCLAIMER: Research prototype only - NOT for clinical use.
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional
from datetime import datetime
import pandas as pd
import torch
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from tri_model.models import TriModalFusionX, TriModalFusionX_v2
from tri_model.datasets import SyntheticTriModalDataset, PairedTriModalDataset
from tri_model.losses import FocalLoss, MultiTaskLoss
from tri_model.train import train_one_epoch, validate
from tri_model.utils import (
    set_seed, get_device, load_config, save_config,
    get_optimizer, get_scheduler, AverageMeter
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Run ablation experiments for TriModalFusionX',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument('--config', type=str, default=None,
                        help='Path to base config file')
    parser.add_argument('--data_csv', type=str, default=None,
                        help='Path to data CSV')
    parser.add_argument('--data_root', type=str, default='data/',
                        help='Data root directory')
    parser.add_argument('--output_dir', type=str, default='experiments/results/',
                        help='Output directory for results')
    parser.add_argument('--epochs', type=int, default=20,
                        help='Number of training epochs per experiment')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data workers')
    parser.add_argument('--device', type=str, default=None,
                        help='Device')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--demo', action='store_true',
                        help='Run demo ablations on synthetic data')
    parser.add_argument('--demo_samples', type=int, default=200,
                        help='Number of demo samples')
    parser.add_argument('--ablations', type=str, nargs='+',
                        default=['all'],
                        choices=['all', 'no_cross_attention', 'no_gating',
                                 'no_modality_dropout', 'no_contrastive',
                                 'single_mamm', 'single_us', 'single_therm',
                                 'baseline'],
                        help='Which ablations to run')

    return parser.parse_args()


class AblationExperiment:
    """Class to manage ablation experiments."""

    def __init__(
        self,
        name: str,
        description: str,
        model_kwargs: Dict,
        loss_kwargs: Dict,
        train_kwargs: Optional[Dict] = None
    ):
        self.name = name
        self.description = description
        self.model_kwargs = model_kwargs
        self.loss_kwargs = loss_kwargs
        self.train_kwargs = train_kwargs or {}

    def __repr__(self):
        return f"AblationExperiment({self.name})"


def get_ablation_experiments(base_config: Dict) -> List[AblationExperiment]:
    """
    Define all ablation experiments.

    Args:
        base_config: Base configuration dict

    Returns:
        List of AblationExperiment objects
    """
    experiments = []

    # Baseline: Full model
    experiments.append(AblationExperiment(
        name='baseline_full',
        description='Full TriModalFusionX_v2 model with all components',
        model_kwargs={
            'backbone_name': base_config.get('backbone', 'efficientnetv2_s'),
            'embed_dim': base_config.get('embed_dim', 256),
            'num_classes': base_config.get('num_classes', 2),
            'num_heads': base_config.get('num_heads', 8),
            'num_intra_layers': base_config.get('num_intra_layers', 2),
            'num_cross_layers': base_config.get('num_cross_layers', 2),
            'num_global_layers': base_config.get('num_global_layers', 2),
            'modality_dropout_prob': base_config.get('modality_dropout', 0.3),
            'use_gating': True,
            'auxiliary_heads': True
        },
        loss_kwargs={
            'focal_alpha': 0.25,
            'focal_gamma': 2.0,
            'aux_weight': 0.2,
            'contrastive_weight': 0.1
        }
    ))

    # Ablation 1: No cross-attention (use simple concatenation fusion)
    experiments.append(AblationExperiment(
        name='no_cross_attention',
        description='Simple concatenation fusion without cross-attention transformer',
        model_kwargs={
            'backbone_name': base_config.get('backbone', 'efficientnetv2_s'),
            'embed_dim': base_config.get('embed_dim', 256),
            'num_classes': base_config.get('num_classes', 2),
            'num_heads': base_config.get('num_heads', 8),
            'num_intra_layers': 0,  # No intra-modality
            'num_cross_layers': 0,  # No cross-attention
            'num_global_layers': 1,  # Minimal global
            'modality_dropout_prob': base_config.get('modality_dropout', 0.3),
            'use_gating': True,
            'auxiliary_heads': True
        },
        loss_kwargs={
            'focal_alpha': 0.25,
            'focal_gamma': 2.0,
            'aux_weight': 0.2,
            'contrastive_weight': 0.1
        }
    ))

    # Ablation 2: No modality gating
    experiments.append(AblationExperiment(
        name='no_gating',
        description='Full cross-attention but no modality gating',
        model_kwargs={
            'backbone_name': base_config.get('backbone', 'efficientnetv2_s'),
            'embed_dim': base_config.get('embed_dim', 256),
            'num_classes': base_config.get('num_classes', 2),
            'num_heads': base_config.get('num_heads', 8),
            'num_intra_layers': base_config.get('num_intra_layers', 2),
            'num_cross_layers': base_config.get('num_cross_layers', 2),
            'num_global_layers': base_config.get('num_global_layers', 2),
            'modality_dropout_prob': base_config.get('modality_dropout', 0.3),
            'use_gating': False,  # Disable gating
            'auxiliary_heads': True
        },
        loss_kwargs={
            'focal_alpha': 0.25,
            'focal_gamma': 2.0,
            'aux_weight': 0.2,
            'contrastive_weight': 0.1
        }
    ))

    # Ablation 3: No modality dropout
    experiments.append(AblationExperiment(
        name='no_modality_dropout',
        description='Full model without modality dropout during training',
        model_kwargs={
            'backbone_name': base_config.get('backbone', 'efficientnetv2_s'),
            'embed_dim': base_config.get('embed_dim', 256),
            'num_classes': base_config.get('num_classes', 2),
            'num_heads': base_config.get('num_heads', 8),
            'num_intra_layers': base_config.get('num_intra_layers', 2),
            'num_cross_layers': base_config.get('num_cross_layers', 2),
            'num_global_layers': base_config.get('num_global_layers', 2),
            'modality_dropout_prob': 0.0,  # Disable modality dropout
            'use_gating': True,
            'auxiliary_heads': True
        },
        loss_kwargs={
            'focal_alpha': 0.25,
            'focal_gamma': 2.0,
            'aux_weight': 0.2,
            'contrastive_weight': 0.1
        }
    ))

    # Ablation 4: No contrastive loss
    experiments.append(AblationExperiment(
        name='no_contrastive',
        description='Full model without contrastive loss',
        model_kwargs={
            'backbone_name': base_config.get('backbone', 'efficientnetv2_s'),
            'embed_dim': base_config.get('embed_dim', 256),
            'num_classes': base_config.get('num_classes', 2),
            'num_heads': base_config.get('num_heads', 8),
            'num_intra_layers': base_config.get('num_intra_layers', 2),
            'num_cross_layers': base_config.get('num_cross_layers', 2),
            'num_global_layers': base_config.get('num_global_layers', 2),
            'modality_dropout_prob': base_config.get('modality_dropout', 0.3),
            'use_gating': True,
            'auxiliary_heads': True
        },
        loss_kwargs={
            'focal_alpha': 0.25,
            'focal_gamma': 2.0,
            'aux_weight': 0.2,
            'contrastive_weight': 0.0  # No contrastive loss
        }
    ))

    return experiments


def run_single_experiment(
    experiment: AblationExperiment,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float
) -> Dict:
    """
    Run a single ablation experiment.

    Args:
        experiment: AblationExperiment to run
        train_loader: Training data loader
        val_loader: Validation data loader
        device: Device
        epochs: Number of epochs
        lr: Learning rate

    Returns:
        Dict of results
    """
    print(f"\n{'='*60}")
    print(f"Running: {experiment.name}")
    print(f"Description: {experiment.description}")
    print(f"{'='*60}")

    set_seed(42)

    # Create model
    model = TriModalFusionX_v2(
        pretrained=False,  # For faster ablations
        **experiment.model_kwargs
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {num_params:,}")

    # Create loss
    criterion = MultiTaskLoss(**experiment.loss_kwargs)

    # Create optimizer
    optimizer = get_optimizer(model, 'adamw', lr=lr, weight_decay=0.01)
    scheduler = get_scheduler(optimizer, 'cosine', num_epochs=epochs, warmup_epochs=2)

    # Training loop
    best_auroc = 0.0
    history = {'train_loss': [], 'val_loss': [], 'val_auroc': [], 'val_acc': []}

    for epoch in range(epochs):
        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            scaler=None, use_amp=False, use_sam=False
        )

        # Validate
        val_metrics = validate(model, val_loader, criterion, device)

        scheduler.step()

        # Track history
        history['train_loss'].append(train_metrics['loss'])
        history['val_loss'].append(val_metrics['loss'])
        history['val_auroc'].append(val_metrics['auroc'])
        history['val_acc'].append(val_metrics['accuracy'])

        if val_metrics['auroc'] > best_auroc:
            best_auroc = val_metrics['auroc']

        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs} - "
                  f"Train Loss: {train_metrics['loss']:.4f}, "
                  f"Val AUROC: {val_metrics['auroc']:.4f}")

    print(f"Best AUROC: {best_auroc:.4f}")

    return {
        'experiment_name': experiment.name,
        'description': experiment.description,
        'num_parameters': num_params,
        'best_auroc': best_auroc,
        'final_train_loss': history['train_loss'][-1],
        'final_val_loss': history['val_loss'][-1],
        'final_val_auroc': history['val_auroc'][-1],
        'final_val_accuracy': history['val_acc'][-1],
        'history': history,
        'model_kwargs': experiment.model_kwargs,
        'loss_kwargs': experiment.loss_kwargs
    }


def main():
    """Main ablation study function."""
    args = parse_args()
    set_seed(args.seed)

    device = get_device(args.device)
    print(f"Device: {device}")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    results_file = output_dir / f'ablation_results_{timestamp}.csv'

    # Load or create config
    if args.config is not None:
        base_config = load_config(args.config)
    else:
        base_config = {
            'backbone': 'efficientnetv2_s',
            'embed_dim': 256,
            'num_classes': 2,
            'num_heads': 8,
            'num_intra_layers': 2,
            'num_cross_layers': 2,
            'num_global_layers': 2,
            'modality_dropout': 0.3,
            'img_size': 224
        }

    # Create datasets
    if args.demo or args.data_csv is None:
        print("Using synthetic demo data")
        train_dataset = SyntheticTriModalDataset(
            num_samples=args.demo_samples,
            img_size=base_config.get('img_size', 224)
        )
        val_dataset = SyntheticTriModalDataset(
            num_samples=max(50, args.demo_samples // 4),
            img_size=base_config.get('img_size', 224)
        )
    else:
        train_dataset = PairedTriModalDataset(
            csv_path=args.data_csv,
            img_size=base_config.get('img_size', 224),
            is_train=True,
            data_root=args.data_root
        )
        val_dataset = PairedTriModalDataset(
            csv_path=args.data_csv,
            img_size=base_config.get('img_size', 224),
            is_train=False,
            data_root=args.data_root
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers if not args.demo else 0,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers if not args.demo else 0,
        pin_memory=True
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    # Get experiments to run
    all_experiments = get_ablation_experiments(base_config)

    if 'all' in args.ablations:
        experiments = all_experiments
    else:
        experiments = [e for e in all_experiments if e.name in args.ablations or 'baseline' in args.ablations]

    print(f"\nRunning {len(experiments)} experiments:")
    for exp in experiments:
        print(f"  - {exp.name}")

    # Run experiments
    all_results = []

    for experiment in experiments:
        try:
            results = run_single_experiment(
                experiment, train_loader, val_loader,
                device, args.epochs, args.lr
            )
            all_results.append(results)

            # Save intermediate results
            results_df = pd.DataFrame([{
                'experiment': r['experiment_name'],
                'description': r['description'],
                'num_params': r['num_parameters'],
                'best_auroc': r['best_auroc'],
                'final_auroc': r['final_val_auroc'],
                'final_accuracy': r['final_val_accuracy']
            } for r in all_results])

            results_df.to_csv(results_file, index=False)

        except Exception as e:
            print(f"Error in {experiment.name}: {e}")
            all_results.append({
                'experiment_name': experiment.name,
                'error': str(e)
            })

    # Print final summary
    print("\n" + "="*80)
    print("ABLATION STUDY RESULTS")
    print("="*80)

    summary_data = []
    for r in all_results:
        if 'error' not in r:
            summary_data.append({
                'Experiment': r['experiment_name'],
                'Best AUROC': f"{r['best_auroc']:.4f}",
                'Final Acc': f"{r['final_val_accuracy']*100:.2f}%",
                'Params': f"{r['num_parameters']:,}"
            })
        else:
            summary_data.append({
                'Experiment': r['experiment_name'],
                'Best AUROC': 'ERROR',
                'Final Acc': r['error'][:20],
                'Params': 'N/A'
            })

    summary_df = pd.DataFrame(summary_data)
    print(summary_df.to_string(index=False))

    # Save detailed results
    detailed_path = output_dir / f'ablation_detailed_{timestamp}.json'
    with open(detailed_path, 'w') as f:
        # Remove non-serializable items
        clean_results = []
        for r in all_results:
            clean_r = {k: v for k, v in r.items() if k != 'history'}
            if 'history' in r:
                clean_r['history'] = {k: [float(x) for x in v] for k, v in r['history'].items()}
            clean_results.append(clean_r)
        json.dump(clean_results, f, indent=2)

    print(f"\nResults saved to: {results_file}")
    print(f"Detailed results: {detailed_path}")


if __name__ == '__main__':
    main()
