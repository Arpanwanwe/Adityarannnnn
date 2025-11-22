"""
Utility Functions for TriModalFusionX

This module provides utility functions for training, evaluation,
and general operations.

DISCLAIMER: Research prototype only - NOT for clinical use.
"""

import os
import random
import logging
from pathlib import Path
from typing import Dict, Optional, Any, Union, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler
import yaml
import json
from datetime import datetime


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility.

    Args:
        seed: Random seed
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device: Optional[str] = None) -> torch.device:
    """
    Get PyTorch device.

    Args:
        device: Device string ('cuda', 'cpu', 'cuda:0', etc.)
                If None, automatically selects CUDA if available.

    Returns:
        torch.device
    """
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return torch.device(device)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """
    Count model parameters.

    Args:
        model: PyTorch model
        trainable_only: Whether to count only trainable parameters

    Returns:
        Number of parameters
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(
    model: nn.Module,
    optimizer: Optional[Optimizer],
    scheduler: Optional[_LRScheduler],
    epoch: int,
    metrics: Dict[str, float],
    filepath: str,
    config: Optional[Dict] = None
) -> None:
    """
    Save training checkpoint.

    Args:
        model: Model to save
        optimizer: Optimizer state
        scheduler: Learning rate scheduler state
        epoch: Current epoch
        metrics: Current metrics
        filepath: Path to save checkpoint
        config: Training configuration
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'metrics': metrics,
        'timestamp': datetime.now().isoformat()
    }

    if optimizer is not None:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()

    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()

    if config is not None:
        checkpoint['config'] = config

    # Create directory if needed
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    torch.save(checkpoint, filepath)
    logging.info(f"Checkpoint saved: {filepath}")


def load_checkpoint(
    filepath: str,
    model: nn.Module,
    optimizer: Optional[Optimizer] = None,
    scheduler: Optional[_LRScheduler] = None,
    device: Optional[torch.device] = None
) -> Dict[str, Any]:
    """
    Load training checkpoint.

    Args:
        filepath: Path to checkpoint
        model: Model to load weights into
        optimizer: Optimizer to load state into
        scheduler: Scheduler to load state into
        device: Device to load to

    Returns:
        Checkpoint dict with metadata
    """
    if device is None:
        device = get_device()

    checkpoint = torch.load(filepath, map_location=device)

    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    logging.info(f"Checkpoint loaded: {filepath}")
    logging.info(f"Epoch: {checkpoint.get('epoch', 'N/A')}")

    return checkpoint


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.

    Args:
        config_path: Path to YAML config file

    Returns:
        Configuration dict
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_config(config: Dict[str, Any], filepath: str) -> None:
    """
    Save configuration to YAML file.

    Args:
        config: Configuration dict
        filepath: Path to save file
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)


def save_metrics(metrics: Dict[str, Any], filepath: str) -> None:
    """
    Save metrics to JSON file.

    Args:
        metrics: Metrics dict
        filepath: Path to save file
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    # Convert numpy/torch types to Python types
    def convert(obj):
        if isinstance(obj, (np.ndarray, torch.Tensor)):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return float(obj)
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj

    metrics = convert(metrics)

    with open(filepath, 'w') as f:
        json.dump(metrics, f, indent=2)


class AverageMeter:
    """
    Computes and stores the average and current value.
    """

    def __init__(self, name: str = 'Meter'):
        self.name = name
        self.reset()

    def reset(self) -> None:
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

    def __str__(self) -> str:
        return f"{self.name}: {self.avg:.4f}"


class EarlyStopping:
    """
    Early stopping to stop training when validation metric stops improving.

    Args:
        patience: Number of epochs to wait for improvement
        min_delta: Minimum change to qualify as improvement
        mode: 'min' or 'max' for minimizing/maximizing metric
        verbose: Whether to print messages
    """

    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = 'max',
        verbose: bool = True
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose

        self.counter = 0
        self.best_score = None
        self.early_stop = False

        if mode == 'min':
            self.is_better = lambda x, y: x < y - min_delta
        else:
            self.is_better = lambda x, y: x > y + min_delta

    def __call__(self, metric: float) -> bool:
        """
        Check if training should stop.

        Args:
            metric: Current metric value

        Returns:
            True if training should stop
        """
        if self.best_score is None:
            self.best_score = metric
            return False

        if self.is_better(metric, self.best_score):
            self.best_score = metric
            self.counter = 0
        else:
            self.counter += 1
            if self.verbose:
                logging.info(f"EarlyStopping counter: {self.counter}/{self.patience}")

            if self.counter >= self.patience:
                self.early_stop = True
                return True

        return False


class SAM(torch.optim.Optimizer):
    """
    Sharpness-Aware Minimization (SAM) optimizer wrapper.

    Reference: https://arxiv.org/abs/2010.01412

    Args:
        base_optimizer: Base optimizer (e.g., SGD, Adam)
        rho: Neighborhood size
        adaptive: Whether to use adaptive SAM
    """

    def __init__(
        self,
        params,
        base_optimizer: type,
        rho: float = 0.05,
        adaptive: bool = False,
        **kwargs
    ):
        assert rho >= 0.0, f"Invalid rho value: {rho}"

        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super(SAM, self).__init__(params, defaults)

        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups

    @torch.no_grad()
    def first_step(self, zero_grad: bool = False) -> None:
        """First step: compute perturbation and apply."""
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group['rho'] / (grad_norm + 1e-12)

            for p in group['params']:
                if p.grad is None:
                    continue
                self.state[p]['old_p'] = p.data.clone()
                e_w = (torch.pow(p, 2) if group['adaptive'] else 1.0) * p.grad * scale
                p.add_(e_w)

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False) -> None:
        """Second step: restore original parameters and apply update."""
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                p.data = self.state[p]['old_p']

        self.base_optimizer.step()

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        """Standard optimizer step (for compatibility)."""
        assert closure is not None, "SAM requires closure for step"
        closure()
        self.first_step(zero_grad=True)
        closure()
        self.second_step()

    def _grad_norm(self) -> torch.Tensor:
        """Compute gradient norm."""
        shared_device = self.param_groups[0]['params'][0].device
        norm = torch.norm(
            torch.stack([
                ((torch.abs(p) if group['adaptive'] else 1.0) * p.grad).norm(p=2).to(shared_device)
                for group in self.param_groups
                for p in group['params']
                if p.grad is not None
            ]),
            p=2
        )
        return norm

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups


def get_optimizer(
    model: nn.Module,
    optimizer_name: str = 'adamw',
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    use_sam: bool = False,
    sam_rho: float = 0.05,
    **kwargs
) -> Optimizer:
    """
    Get optimizer for model.

    Args:
        model: Model to optimize
        optimizer_name: 'adamw', 'adam', 'sgd'
        lr: Learning rate
        weight_decay: Weight decay
        use_sam: Whether to use SAM wrapper
        sam_rho: SAM rho parameter
        **kwargs: Additional optimizer arguments

    Returns:
        Optimizer instance
    """
    optimizers = {
        'adamw': torch.optim.AdamW,
        'adam': torch.optim.Adam,
        'sgd': torch.optim.SGD
    }

    if optimizer_name.lower() not in optimizers:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    base_optimizer = optimizers[optimizer_name.lower()]

    if use_sam:
        return SAM(
            model.parameters(),
            base_optimizer,
            lr=lr,
            weight_decay=weight_decay,
            rho=sam_rho,
            **kwargs
        )
    else:
        return base_optimizer(
            model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
            **kwargs
        )


def get_scheduler(
    optimizer: Optimizer,
    scheduler_name: str = 'cosine',
    num_epochs: int = 100,
    warmup_epochs: int = 5,
    min_lr: float = 1e-6,
    **kwargs
) -> _LRScheduler:
    """
    Get learning rate scheduler.

    Args:
        optimizer: Optimizer
        scheduler_name: 'cosine', 'step', 'plateau'
        num_epochs: Total number of epochs
        warmup_epochs: Number of warmup epochs
        min_lr: Minimum learning rate
        **kwargs: Additional scheduler arguments

    Returns:
        LR scheduler instance
    """
    if scheduler_name == 'cosine':
        main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=num_epochs - warmup_epochs,
            eta_min=min_lr
        )
    elif scheduler_name == 'step':
        main_scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=kwargs.get('step_size', 30),
            gamma=kwargs.get('gamma', 0.1)
        )
    elif scheduler_name == 'plateau':
        main_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.5,
            patience=5,
            min_lr=min_lr
        )
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_name}")

    # Add warmup
    if warmup_epochs > 0 and scheduler_name != 'plateau':
        warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_epochs
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, main_scheduler],
            milestones=[warmup_epochs]
        )
        return scheduler

    return main_scheduler


def setup_logging(
    log_dir: str,
    log_name: str = 'train',
    level: int = logging.INFO
) -> logging.Logger:
    """
    Setup logging to file and console.

    Args:
        log_dir: Directory for log files
        log_name: Name of log file
        level: Logging level

    Returns:
        Logger instance
    """
    os.makedirs(log_dir, exist_ok=True)

    log_file = os.path.join(log_dir, f"{log_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")

    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # File handler
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    # Setup root logger
    logger = logging.getLogger()
    logger.setLevel(level)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


def anonymize_dicom_metadata(dcm) -> None:
    """
    Anonymize PHI fields in DICOM metadata.

    WARNING: This is a basic anonymization. For clinical use, proper
    HIPAA-compliant anonymization tools should be used.

    Args:
        dcm: pydicom Dataset object (modified in place)
    """
    phi_tags = [
        'PatientName', 'PatientID', 'PatientBirthDate', 'PatientSex',
        'PatientAge', 'PatientAddress', 'PatientTelephoneNumbers',
        'InstitutionName', 'InstitutionAddress', 'ReferringPhysicianName',
        'PhysiciansOfRecord', 'PerformingPhysicianName', 'OperatorsName',
        'AccessionNumber', 'StudyID', 'StudyDate', 'SeriesDate',
        'ContentDate', 'AcquisitionDate', 'StudyTime', 'SeriesTime',
        'ContentTime', 'AcquisitionTime'
    ]

    for tag in phi_tags:
        if hasattr(dcm, tag):
            setattr(dcm, tag, 'ANONYMIZED')


if __name__ == '__main__':
    # Test utilities
    set_seed(42)
    print(f"Device: {get_device()}")

    # Test average meter
    meter = AverageMeter('loss')
    for i in range(10):
        meter.update(0.1 * i)
    print(meter)

    # Test early stopping
    es = EarlyStopping(patience=3, mode='max')
    for val in [0.5, 0.6, 0.7, 0.65, 0.64, 0.63, 0.62]:
        should_stop = es(val)
        print(f"Value: {val}, Stop: {should_stop}")

    print("Utility tests passed!")
