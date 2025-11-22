#!/usr/bin/env python3
"""
Training Script for TriModalFusionX

This script provides training functionality for the TriModalFusionX model
with support for:
- Configuration via YAML files or CLI arguments
- Mixed precision training (AMP)
- Checkpointing and logging (TensorBoard)
- Demo mode for testing on synthetic data
- Optional SAM optimizer integration

Usage:
    python train.py --config experiments/configs/default.yaml
    python train.py --demo  # Run demo training on synthetic data

DISCLAIMER: Research prototype only - NOT for clinical use.
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple
from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import yaml

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from tri_model.models import TriModalFusionX_v2, create_model
from tri_model.datasets import (
    PairedTriModalDataset,
    UnpairedTriModalDataset,
    UnpairedBatchSampler,
    SyntheticTriModalDataset
)
from tri_model.losses import MultiTaskLoss, FocalLoss
from tri_model.utils import (
    set_seed,
    get_device,
    save_checkpoint,
    load_checkpoint,
    load_config,
    save_config,
    AverageMeter,
    EarlyStopping,
    get_optimizer,
    get_scheduler,
    setup_logging,
    count_parameters
)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Train TriModalFusionX model',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    # Config
    parser.add_argument('--config', type=str, default=None,
                        help='Path to YAML config file')

    # Data
    parser.add_argument('--data_root', type=str, default='data/',
                        help='Root directory for data')
    parser.add_argument('--csv_mamm', type=str, default=None,
                        help='Path to mammography CSV')
    parser.add_argument('--csv_us', type=str, default=None,
                        help='Path to ultrasound CSV')
    parser.add_argument('--csv_therm', type=str, default=None,
                        help='Path to thermography CSV')
    parser.add_argument('--paired_csv', type=str, default=None,
                        help='Path to paired tri-modal CSV')

    # Model
    parser.add_argument('--backbone', type=str, default='efficientnetv2_s',
                        help='Backbone architecture from timm')
    parser.add_argument('--embed_dim', type=int, default=512,
                        help='Embedding dimension')
    parser.add_argument('--num_classes', type=int, default=2,
                        help='Number of classes')
    parser.add_argument('--num_heads', type=int, default=8,
                        help='Number of attention heads')
    parser.add_argument('--num_intra_layers', type=int, default=2,
                        help='Number of intra-modality layers')
    parser.add_argument('--num_cross_layers', type=int, default=2,
                        help='Number of cross-modality layers')
    parser.add_argument('--num_global_layers', type=int, default=2,
                        help='Number of global attention layers')
    parser.add_argument('--modality_dropout', type=float, default=0.3,
                        help='Modality dropout probability')
    parser.add_argument('--use_gating', action='store_true', default=True,
                        help='Use modality gating')
    parser.add_argument('--pretrained', action='store_true', default=True,
                        help='Use pretrained backbones')

    # Training
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                        help='Weight decay')
    parser.add_argument('--optimizer', type=str, default='adamw',
                        choices=['adamw', 'adam', 'sgd'],
                        help='Optimizer')
    parser.add_argument('--scheduler', type=str, default='cosine',
                        choices=['cosine', 'step', 'plateau'],
                        help='LR scheduler')
    parser.add_argument('--warmup_epochs', type=int, default=5,
                        help='Number of warmup epochs')
    parser.add_argument('--use_sam', action='store_true',
                        help='Use SAM optimizer')
    parser.add_argument('--sam_rho', type=float, default=0.05,
                        help='SAM rho parameter')

    # Loss
    parser.add_argument('--focal_alpha', type=float, default=0.25,
                        help='Focal loss alpha')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                        help='Focal loss gamma')
    parser.add_argument('--aux_weight', type=float, default=0.2,
                        help='Auxiliary loss weight')
    parser.add_argument('--contrastive_weight', type=float, default=0.1,
                        help='Contrastive loss weight')

    # Misc
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--img_size', type=int, default=224,
                        help='Image size')
    parser.add_argument('--use_amp', action='store_true', default=True,
                        help='Use automatic mixed precision')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda/cpu)')

    # Output
    parser.add_argument('--output_dir', type=str, default='outputs/',
                        help='Output directory')
    parser.add_argument('--exp_name', type=str, default=None,
                        help='Experiment name')
    parser.add_argument('--save_every', type=int, default=10,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--patience', type=int, default=15,
                        help='Early stopping patience')

    # Demo mode
    parser.add_argument('--demo', action='store_true',
                        help='Run demo training on synthetic data')
    parser.add_argument('--demo_samples', type=int, default=100,
                        help='Number of synthetic samples for demo')

    # Resume
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')

    return parser.parse_args()


def merge_config_args(args, config: Optional[Dict] = None) -> argparse.Namespace:
    """Merge config file with command line arguments."""
    if config is None:
        return args

    # Config values are defaults, CLI args override
    for key, value in config.items():
        if hasattr(args, key):
            # Only use config value if CLI arg was not explicitly set
            if getattr(args, key) == argparse.ArgumentParser().parse_args([]).get(key, None):
                setattr(args, key, value)
        else:
            setattr(args, key, value)

    return args


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[GradScaler],
    use_amp: bool = True,
    use_sam: bool = False
) -> Dict[str, float]:
    """
    Train for one epoch.

    Args:
        model: Model to train
        loader: DataLoader
        criterion: Loss function
        optimizer: Optimizer
        device: Device
        scaler: GradScaler for AMP
        use_amp: Whether to use AMP
        use_sam: Whether using SAM optimizer

    Returns:
        Dict of metrics
    """
    model.train()

    loss_meter = AverageMeter('loss')
    main_loss_meter = AverageMeter('main_loss')
    aux_loss_meter = AverageMeter('aux_loss')

    correct = 0
    total = 0

    pbar = tqdm(loader, desc='Training', leave=False)

    for batch in pbar:
        # Get data
        mamm = batch['mamm'].to(device)
        us = batch['us'].to(device)
        therm = batch['therm'].to(device)
        labels = batch['label'].to(device)
        present_mask = batch.get('present_mask', None)

        # Forward pass
        if use_sam:
            # SAM requires two forward passes
            def closure():
                optimizer.zero_grad()
                with autocast(enabled=use_amp):
                    outputs = model(mamm, us, therm, present_mask)
                    loss, _ = criterion(outputs, labels)
                if use_amp:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                return loss

            loss = closure()
            if use_amp:
                scaler.unscale_(optimizer)
            optimizer.first_step(zero_grad=True)

            with autocast(enabled=use_amp):
                outputs = model(mamm, us, therm, present_mask)
                loss, loss_dict = criterion(outputs, labels)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()
            optimizer.second_step(zero_grad=True)

            if use_amp:
                scaler.update()

        else:
            optimizer.zero_grad()

            with autocast(enabled=use_amp):
                outputs = model(mamm, us, therm, present_mask)
                loss, loss_dict = criterion(outputs, labels)

            if use_amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        # Update metrics
        batch_size = labels.size(0)
        loss_meter.update(loss.item(), batch_size)
        main_loss_meter.update(loss_dict.get('main', 0), batch_size)
        aux_loss_meter.update(loss_dict.get('aux_total', 0), batch_size)

        # Accuracy
        preds = outputs['logits'].argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

        pbar.set_postfix({
            'loss': f'{loss_meter.avg:.4f}',
            'acc': f'{100*correct/total:.2f}%'
        })

    return {
        'loss': loss_meter.avg,
        'main_loss': main_loss_meter.avg,
        'aux_loss': aux_loss_meter.avg,
        'accuracy': correct / total
    }


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Dict[str, float]:
    """
    Validate model.

    Args:
        model: Model to validate
        loader: DataLoader
        criterion: Loss function
        device: Device

    Returns:
        Dict of metrics
    """
    model.eval()

    loss_meter = AverageMeter('loss')
    correct = 0
    total = 0

    all_preds = []
    all_labels = []
    all_probs = []

    pbar = tqdm(loader, desc='Validating', leave=False)

    for batch in pbar:
        mamm = batch['mamm'].to(device)
        us = batch['us'].to(device)
        therm = batch['therm'].to(device)
        labels = batch['label'].to(device)
        present_mask = batch.get('present_mask', None)

        outputs = model(mamm, us, therm, present_mask)
        loss, _ = criterion(outputs, labels)

        batch_size = labels.size(0)
        loss_meter.update(loss.item(), batch_size)

        probs = torch.softmax(outputs['logits'], dim=1)
        preds = probs.argmax(dim=1)

        correct += (preds == labels).sum().item()
        total += batch_size

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())

    accuracy = correct / total

    # Compute additional metrics if sklearn available
    try:
        from sklearn.metrics import roc_auc_score, average_precision_score

        auroc = roc_auc_score(all_labels, all_probs)
        auprc = average_precision_score(all_labels, all_probs)
    except Exception:
        auroc = 0.0
        auprc = 0.0

    return {
        'loss': loss_meter.avg,
        'accuracy': accuracy,
        'auroc': auroc,
        'auprc': auprc
    }


def main():
    """Main training function."""
    args = parse_args()

    # Load config if provided
    if args.config is not None:
        config = load_config(args.config)
        args = merge_config_args(args, config)

    # Set seed
    set_seed(args.seed)

    # Setup device
    device = get_device(args.device)

    # Setup experiment directory
    if args.exp_name is None:
        args.exp_name = f"trimodalfusionx_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    exp_dir = Path(args.output_dir) / args.exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    # Setup logging
    setup_logging(str(exp_dir), 'train')
    logging.info(f"Starting training: {args.exp_name}")
    logging.info(f"Device: {device}")
    logging.info(f"Arguments: {vars(args)}")

    # Save config
    save_config(vars(args), str(exp_dir / 'config.yaml'))

    # Setup TensorBoard
    writer = SummaryWriter(str(exp_dir / 'tensorboard'))

    # Create model
    logging.info("Creating model...")
    model = TriModalFusionX_v2(
        backbone_name=args.backbone,
        embed_dim=args.embed_dim,
        num_classes=args.num_classes,
        num_heads=args.num_heads,
        num_intra_layers=args.num_intra_layers,
        num_cross_layers=args.num_cross_layers,
        num_global_layers=args.num_global_layers,
        pretrained=args.pretrained and not args.demo,  # Don't use pretrained for demo
        dropout=0.3,
        modality_dropout_prob=args.modality_dropout,
        use_gating=args.use_gating,
        auxiliary_heads=True
    ).to(device)

    num_params = count_parameters(model)
    logging.info(f"Model parameters: {num_params:,}")

    # Create datasets
    logging.info("Creating datasets...")

    if args.demo:
        # Demo mode: use synthetic data
        logging.info("Demo mode: using synthetic data")
        train_dataset = SyntheticTriModalDataset(
            num_samples=args.demo_samples,
            img_size=args.img_size,
            num_classes=args.num_classes
        )
        val_dataset = SyntheticTriModalDataset(
            num_samples=max(20, args.demo_samples // 5),
            img_size=args.img_size,
            num_classes=args.num_classes
        )
    elif args.paired_csv is not None:
        # Paired dataset
        train_dataset = PairedTriModalDataset(
            csv_path=args.paired_csv,
            img_size=args.img_size,
            is_train=True,
            data_root=args.data_root
        )
        val_dataset = PairedTriModalDataset(
            csv_path=args.paired_csv,  # In practice, use separate val CSV
            img_size=args.img_size,
            is_train=False,
            data_root=args.data_root
        )
    else:
        # Unpaired dataset - would need separate handling
        logging.warning("No dataset specified. Using synthetic data.")
        train_dataset = SyntheticTriModalDataset(
            num_samples=args.demo_samples,
            img_size=args.img_size
        )
        val_dataset = SyntheticTriModalDataset(
            num_samples=20,
            img_size=args.img_size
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

    logging.info(f"Train samples: {len(train_dataset)}")
    logging.info(f"Val samples: {len(val_dataset)}")

    # Create loss function
    criterion = MultiTaskLoss(
        focal_alpha=args.focal_alpha,
        focal_gamma=args.focal_gamma,
        aux_weight=args.aux_weight,
        contrastive_weight=args.contrastive_weight
    )

    # Create optimizer
    optimizer = get_optimizer(
        model,
        optimizer_name=args.optimizer,
        lr=args.lr,
        weight_decay=args.weight_decay,
        use_sam=args.use_sam,
        sam_rho=args.sam_rho
    )

    # Create scheduler
    scheduler = get_scheduler(
        optimizer,
        scheduler_name=args.scheduler,
        num_epochs=args.epochs,
        warmup_epochs=args.warmup_epochs
    )

    # Setup AMP
    scaler = GradScaler() if args.use_amp else None

    # Resume from checkpoint
    start_epoch = 0
    best_metric = 0.0

    if args.resume is not None:
        checkpoint = load_checkpoint(
            args.resume, model, optimizer, scheduler, device
        )
        start_epoch = checkpoint.get('epoch', 0) + 1
        best_metric = checkpoint.get('metrics', {}).get('val_auroc', 0.0)
        logging.info(f"Resumed from epoch {start_epoch}")

    # Early stopping
    early_stopping = EarlyStopping(patience=args.patience, mode='max')

    # Training loop
    logging.info("Starting training...")
    num_epochs = 1 if args.demo else args.epochs

    for epoch in range(start_epoch, num_epochs):
        logging.info(f"\nEpoch {epoch+1}/{num_epochs}")

        # Train
        train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            scaler, args.use_amp, args.use_sam
        )

        # Validate
        val_metrics = validate(model, val_loader, criterion, device)

        # Update scheduler
        if args.scheduler == 'plateau':
            scheduler.step(val_metrics['auroc'])
        else:
            scheduler.step()

        # Log metrics
        current_lr = optimizer.param_groups[0]['lr']
        logging.info(f"Train Loss: {train_metrics['loss']:.4f}, "
                     f"Train Acc: {train_metrics['accuracy']*100:.2f}%")
        logging.info(f"Val Loss: {val_metrics['loss']:.4f}, "
                     f"Val Acc: {val_metrics['accuracy']*100:.2f}%, "
                     f"Val AUROC: {val_metrics['auroc']:.4f}")
        logging.info(f"LR: {current_lr:.6f}")

        # TensorBoard
        writer.add_scalar('Train/Loss', train_metrics['loss'], epoch)
        writer.add_scalar('Train/Accuracy', train_metrics['accuracy'], epoch)
        writer.add_scalar('Val/Loss', val_metrics['loss'], epoch)
        writer.add_scalar('Val/Accuracy', val_metrics['accuracy'], epoch)
        writer.add_scalar('Val/AUROC', val_metrics['auroc'], epoch)
        writer.add_scalar('LR', current_lr, epoch)

        # Save best model
        if val_metrics['auroc'] > best_metric:
            best_metric = val_metrics['auroc']
            save_checkpoint(
                model, optimizer, scheduler, epoch,
                {'val_auroc': best_metric, **val_metrics},
                str(exp_dir / 'best_model.pt'),
                vars(args)
            )
            logging.info(f"New best model! AUROC: {best_metric:.4f}")

        # Save periodic checkpoint
        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(
                model, optimizer, scheduler, epoch,
                val_metrics,
                str(exp_dir / f'checkpoint_epoch{epoch+1}.pt'),
                vars(args)
            )

        # Early stopping
        if early_stopping(val_metrics['auroc']):
            logging.info("Early stopping triggered!")
            break

    # Save final model
    if args.demo:
        # Save demo checkpoint
        demo_path = str(exp_dir / 'demo_checkpoint.pt')
        save_checkpoint(
            model, optimizer, scheduler, num_epochs - 1,
            val_metrics,
            demo_path,
            vars(args)
        )
        # Also save to project root for convenience
        save_checkpoint(
            model, optimizer, scheduler, num_epochs - 1,
            val_metrics,
            'demo_checkpoint.pt',
            vars(args)
        )
        logging.info(f"Demo checkpoint saved: demo_checkpoint.pt")
    else:
        save_checkpoint(
            model, optimizer, scheduler, epoch,
            val_metrics,
            str(exp_dir / 'final_model.pt'),
            vars(args)
        )

    writer.close()
    logging.info(f"Training complete! Best AUROC: {best_metric:.4f}")
    logging.info(f"Results saved to: {exp_dir}")


if __name__ == '__main__':
    main()
