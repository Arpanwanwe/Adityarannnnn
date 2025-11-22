#!/usr/bin/env python3
"""
Evaluation Script for TriModalFusionX

This script provides comprehensive evaluation functionality including:
- AUROC, AUPRC metrics
- Sensitivity at specific specificity thresholds
- Confusion matrices
- Calibration analysis (ECE)
- ROC and PR curve plotting

Usage:
    python eval.py --checkpoint path/to/checkpoint.pt --data_csv path/to/data.csv
    python eval.py --checkpoint demo_checkpoint.pt --demo

DISCLAIMER: Research prototype only - NOT for clinical use.
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    confusion_matrix, classification_report, roc_auc_score
)
from sklearn.calibration import calibration_curve

sys.path.insert(0, str(Path(__file__).parent.parent))

from tri_model.models import TriModalFusionX_v2
from tri_model.datasets import PairedTriModalDataset, SyntheticTriModalDataset
from tri_model.utils import get_device, load_checkpoint, set_seed


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Evaluate TriModalFusionX model',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--data_csv', type=str, default=None,
                        help='Path to evaluation data CSV')
    parser.add_argument('--data_root', type=str, default='data/',
                        help='Root directory for data')
    parser.add_argument('--output_dir', type=str, default='eval_results/',
                        help='Output directory for results')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda/cpu)')
    parser.add_argument('--demo', action='store_true',
                        help='Run evaluation on synthetic demo data')
    parser.add_argument('--demo_samples', type=int, default=100,
                        help='Number of demo samples')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--save_predictions', action='store_true',
                        help='Save individual predictions to CSV')

    return parser.parse_args()


def sensitivity_at_specificity(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_specificity: float = 0.95
) -> Tuple[float, float]:
    """
    Calculate sensitivity at a given specificity threshold.

    Args:
        y_true: True binary labels
        y_score: Predicted probabilities for positive class
        target_specificity: Target specificity level

    Returns:
        sensitivity: Sensitivity at target specificity
        threshold: Decision threshold
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    specificities = 1 - fpr

    # Find threshold closest to target specificity
    idx = np.argmin(np.abs(specificities - target_specificity))

    return tpr[idx], thresholds[idx]


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10
) -> float:
    """
    Calculate Expected Calibration Error (ECE).

    Args:
        y_true: True binary labels
        y_prob: Predicted probabilities
        n_bins: Number of calibration bins

    Returns:
        ECE value
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            avg_confidence = np.mean(y_prob[in_bin])
            avg_accuracy = np.mean(y_true[in_bin])
            ece += np.abs(avg_confidence - avg_accuracy) * prop_in_bin

    return ece


def plot_roc_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    save_path: str
) -> None:
    """Plot and save ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_pr_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    save_path: str
) -> None:
    """Plot and save Precision-Recall curve."""
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)

    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, color='darkorange', lw=2,
             label=f'PR curve (AP = {ap:.4f})')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend(loc='lower left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: str,
    class_names: List[str] = ['Benign', 'Malignant']
) -> None:
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_calibration_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    save_path: str,
    n_bins: int = 10
) -> None:
    """Plot and save calibration curve."""
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)

    plt.figure(figsize=(8, 6))
    plt.plot([0, 1], [0, 1], 'k--', label='Perfectly calibrated')
    plt.plot(prob_pred, prob_true, 's-', label='Model')
    plt.xlabel('Mean Predicted Probability')
    plt.ylabel('Fraction of Positives')
    plt.title('Calibration Curve')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device
) -> Dict:
    """
    Comprehensive model evaluation.

    Args:
        model: Model to evaluate
        loader: DataLoader
        device: Device

    Returns:
        Dict with predictions and labels
    """
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []
    all_features = []
    all_gate_weights = []

    pbar = tqdm(loader, desc='Evaluating')

    for batch in pbar:
        mamm = batch['mamm'].to(device)
        us = batch['us'].to(device)
        therm = batch['therm'].to(device)
        labels = batch['label'].to(device)
        present_mask = batch.get('present_mask', None)

        outputs = model(mamm, us, therm, present_mask)

        probs = F.softmax(outputs['logits'], dim=1)
        preds = probs.argmax(dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs[:, 1].cpu().numpy())
        all_features.extend(outputs['features'].cpu().numpy())

        if outputs['gate_weights'] is not None:
            all_gate_weights.extend(outputs['gate_weights'].cpu().numpy())

    return {
        'predictions': np.array(all_preds),
        'labels': np.array(all_labels),
        'probabilities': np.array(all_probs),
        'features': np.array(all_features),
        'gate_weights': np.array(all_gate_weights) if all_gate_weights else None
    }


def compute_metrics(results: Dict) -> Dict:
    """
    Compute comprehensive evaluation metrics.

    Args:
        results: Dict from evaluate_model

    Returns:
        Dict of metrics
    """
    y_true = results['labels']
    y_pred = results['predictions']
    y_prob = results['probabilities']

    # Basic metrics
    accuracy = np.mean(y_pred == y_true)

    # ROC metrics
    auroc = roc_auc_score(y_true, y_prob)

    # PR metrics
    auprc = average_precision_score(y_true, y_prob)

    # Sensitivity at specific specificities
    sens_at_90, thresh_90 = sensitivity_at_specificity(y_true, y_prob, 0.90)
    sens_at_95, thresh_95 = sensitivity_at_specificity(y_true, y_prob, 0.95)
    sens_at_99, thresh_99 = sensitivity_at_specificity(y_true, y_prob, 0.99)

    # Calibration
    ece = expected_calibration_error(y_true, y_prob)

    # Confusion matrix metrics
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    f1 = 2 * (ppv * sensitivity) / (ppv + sensitivity) if (ppv + sensitivity) > 0 else 0

    # Gate weight statistics (if available)
    gate_stats = None
    if results['gate_weights'] is not None:
        gate_weights = results['gate_weights']
        gate_stats = {
            'mamm_mean': float(np.mean(gate_weights[:, 0])),
            'us_mean': float(np.mean(gate_weights[:, 1])),
            'therm_mean': float(np.mean(gate_weights[:, 2])),
            'mamm_std': float(np.std(gate_weights[:, 0])),
            'us_std': float(np.std(gate_weights[:, 1])),
            'therm_std': float(np.std(gate_weights[:, 2]))
        }

    metrics = {
        'accuracy': float(accuracy),
        'auroc': float(auroc),
        'auprc': float(auprc),
        'sensitivity': float(sensitivity),
        'specificity': float(specificity),
        'ppv': float(ppv),
        'npv': float(npv),
        'f1_score': float(f1),
        'ece': float(ece),
        'sensitivity_at_90_specificity': float(sens_at_90),
        'sensitivity_at_95_specificity': float(sens_at_95),
        'sensitivity_at_99_specificity': float(sens_at_99),
        'threshold_at_90_specificity': float(thresh_90),
        'threshold_at_95_specificity': float(thresh_95),
        'threshold_at_99_specificity': float(thresh_99),
        'confusion_matrix': {
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn),
            'tp': int(tp)
        }
    }

    if gate_stats:
        metrics['gate_weight_statistics'] = gate_stats

    return metrics


def main():
    """Main evaluation function."""
    args = parse_args()
    set_seed(args.seed)

    # Setup device
    device = get_device(args.device)
    print(f"Using device: {device}")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)

    # Get config from checkpoint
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
        pretrained=False,  # We're loading weights
        modality_dropout_prob=0.0,  # No dropout during eval
        use_gating=config.get('use_gating', True)
    ).to(device)

    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print("Model loaded successfully")

    # Create dataset
    if args.demo or args.data_csv is None:
        print("Using synthetic demo data for evaluation")
        dataset = SyntheticTriModalDataset(
            num_samples=args.demo_samples,
            img_size=config.get('img_size', 224)
        )
    else:
        dataset = PairedTriModalDataset(
            csv_path=args.data_csv,
            img_size=config.get('img_size', 224),
            is_train=False,
            data_root=args.data_root
        )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers if not args.demo else 0,
        pin_memory=True
    )

    print(f"Evaluating on {len(dataset)} samples")

    # Run evaluation
    results = evaluate_model(model, loader, device)

    # Compute metrics
    metrics = compute_metrics(results)

    # Print metrics
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"Accuracy: {metrics['accuracy']*100:.2f}%")
    print(f"AUROC: {metrics['auroc']:.4f}")
    print(f"AUPRC: {metrics['auprc']:.4f}")
    print(f"Sensitivity: {metrics['sensitivity']:.4f}")
    print(f"Specificity: {metrics['specificity']:.4f}")
    print(f"PPV: {metrics['ppv']:.4f}")
    print(f"NPV: {metrics['npv']:.4f}")
    print(f"F1 Score: {metrics['f1_score']:.4f}")
    print(f"ECE: {metrics['ece']:.4f}")
    print(f"\nSensitivity @ 90% Specificity: {metrics['sensitivity_at_90_specificity']:.4f}")
    print(f"Sensitivity @ 95% Specificity: {metrics['sensitivity_at_95_specificity']:.4f}")
    print(f"Sensitivity @ 99% Specificity: {metrics['sensitivity_at_99_specificity']:.4f}")

    if 'gate_weight_statistics' in metrics:
        print("\nGate Weight Statistics:")
        gs = metrics['gate_weight_statistics']
        print(f"  Mammography: {gs['mamm_mean']:.3f} ± {gs['mamm_std']:.3f}")
        print(f"  Ultrasound: {gs['us_mean']:.3f} ± {gs['us_std']:.3f}")
        print(f"  Thermography: {gs['therm_mean']:.3f} ± {gs['therm_std']:.3f}")

    print("="*50)

    # Save metrics
    metrics_path = output_dir / 'metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"\nMetrics saved to: {metrics_path}")

    # Generate plots
    print("Generating plots...")

    plot_roc_curve(
        results['labels'],
        results['probabilities'],
        str(output_dir / 'roc_curve.png')
    )

    plot_pr_curve(
        results['labels'],
        results['probabilities'],
        str(output_dir / 'pr_curve.png')
    )

    plot_confusion_matrix(
        results['labels'],
        results['predictions'],
        str(output_dir / 'confusion_matrix.png')
    )

    plot_calibration_curve(
        results['labels'],
        results['probabilities'],
        str(output_dir / 'calibration_curve.png')
    )

    print(f"Plots saved to: {output_dir}")

    # Save predictions
    if args.save_predictions:
        import pandas as pd
        pred_df = pd.DataFrame({
            'true_label': results['labels'],
            'predicted_label': results['predictions'],
            'probability': results['probabilities']
        })
        pred_path = output_dir / 'predictions.csv'
        pred_df.to_csv(pred_path, index=False)
        print(f"Predictions saved to: {pred_path}")

    print("\nEvaluation complete!")


if __name__ == '__main__':
    main()
