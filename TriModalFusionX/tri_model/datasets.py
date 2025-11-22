"""
Dataset Classes for TriModalFusionX

This module provides dataset classes for loading and processing multimodal
breast cancer imaging data (mammography, ultrasound, thermography).

Classes:
- UnpairedTriModalDataset: For unpaired datasets with separate CSVs per modality
- PairedTriModalDataset: For paired tri-modal data from a single CSV
- UnpairedBatchSampler: Sampler for yielding matched-size batches from multiple loaders

DISCLAIMER: Research prototype only - NOT for clinical use.
"""

import os
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Callable, Iterator
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
import torchvision.transforms as T

# Optional DICOM support
try:
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut
    HAS_PYDICOM = True
except ImportError:
    HAS_PYDICOM = False
    print("Warning: pydicom not installed. DICOM support disabled.")


def read_dicom_as_pil(path: str, apply_lut: bool = True) -> Image.Image:
    """
    Read a DICOM file and convert to PIL Image.

    Args:
        path: Path to DICOM file
        apply_lut: Whether to apply VOI LUT for proper windowing

    Returns:
        PIL Image in RGB format
    """
    if not HAS_PYDICOM:
        raise ImportError("pydicom is required for DICOM support")

    dcm = pydicom.dcmread(path)

    # Get pixel array
    if apply_lut:
        arr = apply_voi_lut(dcm.pixel_array, dcm)
    else:
        arr = dcm.pixel_array

    # Handle PhotometricInterpretation
    if hasattr(dcm, 'PhotometricInterpretation'):
        if dcm.PhotometricInterpretation == 'MONOCHROME1':
            arr = arr.max() - arr

    # Normalize to 0-255
    arr = arr.astype(np.float32)
    arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8) * 255
    arr = arr.astype(np.uint8)

    # Convert to PIL Image
    img = Image.fromarray(arr)

    # Convert to RGB
    if img.mode != 'RGB':
        img = img.convert('RGB')

    return img


def read_image(path: str) -> Image.Image:
    """
    Read an image file (DICOM or standard format) as PIL Image.

    Args:
        path: Path to image file

    Returns:
        PIL Image in RGB format
    """
    path = str(path)
    ext = Path(path).suffix.lower()

    if ext in ['.dcm', '.dicom'] or not ext:
        # Try DICOM
        try:
            return read_dicom_as_pil(path)
        except Exception:
            pass

    # Standard image formats
    img = Image.open(path)
    if img.mode != 'RGB':
        img = img.convert('RGB')
    return img


def compute_checksum(path: str, algorithm: str = 'md5') -> str:
    """
    Compute checksum of a file.

    Args:
        path: Path to file
        algorithm: Hash algorithm ('md5', 'sha256')

    Returns:
        Hex digest of checksum
    """
    h = hashlib.new(algorithm)
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()


def get_default_transforms(
    img_size: int = 224,
    is_train: bool = True,
    normalize: bool = True
) -> T.Compose:
    """
    Get default image transforms.

    Args:
        img_size: Target image size
        is_train: Whether to apply training augmentations
        normalize: Whether to apply ImageNet normalization

    Returns:
        Composed transforms
    """
    transforms = []

    if is_train:
        transforms.extend([
            T.RandomResizedCrop(img_size, scale=(0.8, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.1),
            T.RandomRotation(15),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            T.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        ])
    else:
        transforms.extend([
            T.Resize(int(img_size * 1.1)),
            T.CenterCrop(img_size),
        ])

    transforms.append(T.ToTensor())

    if normalize:
        transforms.append(
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        )

    return T.Compose(transforms)


class UnpairedTriModalDataset(Dataset):
    """
    Dataset for unpaired tri-modal data where each modality has a separate CSV.

    Each CSV should have columns:
    - patient_id: Unique patient identifier
    - label: Class label (0=benign, 1=malignant)
    - {modality}_path: Path to image file

    Args:
        csv_mamm: Path to mammography CSV
        csv_us: Path to ultrasound CSV
        csv_therm: Path to thermography CSV
        transform: Transform to apply to images
        img_size: Image size for default transforms
        is_train: Whether this is training data
        data_root: Root directory for relative paths in CSV
    """

    def __init__(
        self,
        csv_mamm: Optional[str] = None,
        csv_us: Optional[str] = None,
        csv_therm: Optional[str] = None,
        transform: Optional[Callable] = None,
        img_size: int = 224,
        is_train: bool = True,
        data_root: Optional[str] = None
    ):
        super().__init__()

        self.data_root = data_root or ''
        self.img_size = img_size
        self.is_train = is_train

        # Load CSVs
        self.mamm_df = pd.read_csv(csv_mamm) if csv_mamm else pd.DataFrame()
        self.us_df = pd.read_csv(csv_us) if csv_us else pd.DataFrame()
        self.therm_df = pd.read_csv(csv_therm) if csv_therm else pd.DataFrame()

        # Set transform
        if transform is not None:
            self.transform = transform
        else:
            self.transform = get_default_transforms(img_size, is_train)

        # Determine path columns
        self.mamm_path_col = self._find_path_col(self.mamm_df, 'mamm')
        self.us_path_col = self._find_path_col(self.us_df, 'us')
        self.therm_path_col = self._find_path_col(self.therm_df, 'therm')

        # Combine all samples
        self._build_combined_index()

    def _find_path_col(self, df: pd.DataFrame, modality: str) -> Optional[str]:
        """Find the path column in a dataframe."""
        if df.empty:
            return None

        possible_names = [
            f'{modality}_path', 'path', 'image_path', 'filepath', 'file_path'
        ]
        for name in possible_names:
            if name in df.columns:
                return name
        return df.columns[0] if len(df.columns) > 0 else None

    def _build_combined_index(self):
        """Build a combined index for iteration."""
        self.samples = []

        # Add mammography samples
        for idx, row in self.mamm_df.iterrows():
            self.samples.append({
                'modality': 'mamm',
                'row_idx': idx,
                'df': 'mamm'
            })

        # Add ultrasound samples
        for idx, row in self.us_df.iterrows():
            self.samples.append({
                'modality': 'us',
                'row_idx': idx,
                'df': 'us'
            })

        # Add thermography samples
        for idx, row in self.therm_df.iterrows():
            self.samples.append({
                'modality': 'therm',
                'row_idx': idx,
                'df': 'therm'
            })

    def __len__(self) -> int:
        return len(self.samples)

    def _load_image(self, path: str) -> torch.Tensor:
        """Load and transform an image."""
        full_path = os.path.join(self.data_root, path) if self.data_root else path
        img = read_image(full_path)
        return self.transform(img)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a sample.

        Returns:
            Dict with keys:
                - 'image': Transformed image tensor
                - 'label': Class label
                - 'modality': Modality name
                - 'patient_id': Patient ID (if available)
        """
        sample_info = self.samples[idx]
        modality = sample_info['modality']
        row_idx = sample_info['row_idx']

        if modality == 'mamm':
            df = self.mamm_df
            path_col = self.mamm_path_col
        elif modality == 'us':
            df = self.us_df
            path_col = self.us_path_col
        else:
            df = self.therm_df
            path_col = self.therm_path_col

        row = df.iloc[row_idx]

        # Load image
        image = self._load_image(row[path_col])

        # Get label
        label = row.get('label', -1)
        if pd.isna(label):
            label = -1
        else:
            label = int(label)

        # Get patient ID
        patient_id = row.get('patient_id', str(idx))

        return {
            'image': image,
            'label': label,
            'modality': modality,
            'patient_id': str(patient_id)
        }

    def get_modality_subset(self, modality: str) -> 'UnpairedTriModalDataset':
        """Get a subset containing only one modality."""
        new_dataset = UnpairedTriModalDataset.__new__(UnpairedTriModalDataset)
        new_dataset.data_root = self.data_root
        new_dataset.img_size = self.img_size
        new_dataset.is_train = self.is_train
        new_dataset.transform = self.transform
        new_dataset.mamm_df = self.mamm_df if modality == 'mamm' else pd.DataFrame()
        new_dataset.us_df = self.us_df if modality == 'us' else pd.DataFrame()
        new_dataset.therm_df = self.therm_df if modality == 'therm' else pd.DataFrame()
        new_dataset.mamm_path_col = self.mamm_path_col
        new_dataset.us_path_col = self.us_path_col
        new_dataset.therm_path_col = self.therm_path_col
        new_dataset._build_combined_index()
        return new_dataset


class PairedTriModalDataset(Dataset):
    """
    Dataset for paired tri-modal data where all modalities are in one CSV.

    CSV should have columns:
    - patient_id: Unique patient identifier
    - label: Class label (0=benign, 1=malignant)
    - mamm_path: Path to mammography image
    - us_path: Path to ultrasound image
    - therm_path: Path to thermography image
    - (optional) mask_path: Path to segmentation mask

    Args:
        csv_path: Path to CSV file
        transform: Transform to apply to images
        mask_transform: Transform for segmentation masks
        img_size: Image size for default transforms
        is_train: Whether this is training data
        data_root: Root directory for relative paths
    """

    def __init__(
        self,
        csv_path: str,
        transform: Optional[Callable] = None,
        mask_transform: Optional[Callable] = None,
        img_size: int = 224,
        is_train: bool = True,
        data_root: Optional[str] = None
    ):
        super().__init__()

        self.df = pd.read_csv(csv_path)
        self.data_root = data_root or ''
        self.img_size = img_size
        self.is_train = is_train

        # Set transforms
        if transform is not None:
            self.transform = transform
        else:
            self.transform = get_default_transforms(img_size, is_train)

        if mask_transform is not None:
            self.mask_transform = mask_transform
        else:
            self.mask_transform = T.Compose([
                T.Resize(img_size),
                T.CenterCrop(img_size),
                T.ToTensor()
            ])

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, path: str) -> torch.Tensor:
        """Load and transform an image."""
        if pd.isna(path) or not path:
            # Return zero tensor for missing modality
            return torch.zeros(3, self.img_size, self.img_size)

        full_path = os.path.join(self.data_root, path) if self.data_root else path
        if not os.path.exists(full_path):
            return torch.zeros(3, self.img_size, self.img_size)

        img = read_image(full_path)
        return self.transform(img)

    def _load_mask(self, path: str) -> Optional[torch.Tensor]:
        """Load and transform a segmentation mask."""
        if pd.isna(path) or not path:
            return None

        full_path = os.path.join(self.data_root, path) if self.data_root else path
        if not os.path.exists(full_path):
            return None

        mask = Image.open(full_path).convert('L')
        return self.mask_transform(mask)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a paired sample.

        Returns:
            Dict with keys:
                - 'mamm': Mammography image
                - 'us': Ultrasound image
                - 'therm': Thermography image
                - 'label': Class label
                - 'patient_id': Patient ID
                - 'present_mask': Which modalities are present
                - 'mask': Segmentation mask (if available)
        """
        row = self.df.iloc[idx]

        # Load images
        mamm = self._load_image(row.get('mamm_path', ''))
        us = self._load_image(row.get('us_path', ''))
        therm = self._load_image(row.get('therm_path', ''))

        # Determine which modalities are present
        present_mask = {
            'mamm': not (pd.isna(row.get('mamm_path', '')) or mamm.sum() == 0),
            'us': not (pd.isna(row.get('us_path', '')) or us.sum() == 0),
            'therm': not (pd.isna(row.get('therm_path', '')) or therm.sum() == 0)
        }

        # Get label
        label = row.get('label', -1)
        if pd.isna(label):
            label = -1
        else:
            label = int(label)

        # Get patient ID
        patient_id = row.get('patient_id', str(idx))

        # Load mask if available
        mask = self._load_mask(row.get('mask_path', ''))

        result = {
            'mamm': mamm,
            'us': us,
            'therm': therm,
            'label': label,
            'patient_id': str(patient_id),
            'present_mask': present_mask
        }

        if mask is not None:
            result['mask'] = mask

        return result


class UnpairedBatchSampler:
    """
    Sampler/Iterator for yielding matched-size batches from three separate loaders.

    This creates an iterator that yields batches with samples from all three modalities,
    handling different dataset sizes through oversampling of smaller datasets.

    Args:
        mamm_loader: DataLoader for mammography
        us_loader: DataLoader for ultrasound
        therm_loader: DataLoader for thermography
        oversample: Whether to oversample smaller datasets
    """

    def __init__(
        self,
        mamm_loader: DataLoader,
        us_loader: DataLoader,
        therm_loader: DataLoader,
        oversample: bool = True
    ):
        self.mamm_loader = mamm_loader
        self.us_loader = us_loader
        self.therm_loader = therm_loader
        self.oversample = oversample

        # Determine the longest loader
        self.max_len = max(
            len(mamm_loader) if mamm_loader else 0,
            len(us_loader) if us_loader else 0,
            len(therm_loader) if therm_loader else 0
        )

    def __len__(self) -> int:
        return self.max_len

    def __iter__(self) -> Iterator[Dict[str, Dict]]:
        """
        Iterate over batches from all three loaders.

        Yields:
            Dict with keys 'mamm', 'us', 'therm', each containing batch dict
        """
        mamm_iter = iter(self.mamm_loader) if self.mamm_loader and len(self.mamm_loader) > 0 else None
        us_iter = iter(self.us_loader) if self.us_loader and len(self.us_loader) > 0 else None
        therm_iter = iter(self.therm_loader) if self.therm_loader and len(self.therm_loader) > 0 else None

        for _ in range(self.max_len):
            batch = {}

            # Get mammography batch
            if mamm_iter:
                try:
                    batch['mamm'] = next(mamm_iter)
                except StopIteration:
                    if self.oversample:
                        mamm_iter = iter(self.mamm_loader)
                        batch['mamm'] = next(mamm_iter)
                    else:
                        batch['mamm'] = None
            else:
                batch['mamm'] = None

            # Get ultrasound batch
            if us_iter:
                try:
                    batch['us'] = next(us_iter)
                except StopIteration:
                    if self.oversample:
                        us_iter = iter(self.us_loader)
                        batch['us'] = next(us_iter)
                    else:
                        batch['us'] = None
            else:
                batch['us'] = None

            # Get thermography batch
            if therm_iter:
                try:
                    batch['therm'] = next(therm_iter)
                except StopIteration:
                    if self.oversample:
                        therm_iter = iter(self.therm_loader)
                        batch['therm'] = next(therm_iter)
                    else:
                        batch['therm'] = None
            else:
                batch['therm'] = None

            yield batch


def create_unpaired_loaders(
    csv_mamm: Optional[str] = None,
    csv_us: Optional[str] = None,
    csv_therm: Optional[str] = None,
    batch_size: int = 16,
    img_size: int = 224,
    is_train: bool = True,
    num_workers: int = 4,
    data_root: Optional[str] = None
) -> Tuple[Optional[DataLoader], Optional[DataLoader], Optional[DataLoader]]:
    """
    Create separate DataLoaders for each modality.

    Args:
        csv_mamm: Path to mammography CSV
        csv_us: Path to ultrasound CSV
        csv_therm: Path to thermography CSV
        batch_size: Batch size
        img_size: Image size
        is_train: Whether this is training data
        num_workers: Number of data loading workers
        data_root: Root directory for relative paths

    Returns:
        Tuple of (mamm_loader, us_loader, therm_loader)
    """
    loaders = []

    for csv_path, modality in [(csv_mamm, 'mamm'), (csv_us, 'us'), (csv_therm, 'therm')]:
        if csv_path and os.path.exists(csv_path):
            dataset = UnpairedTriModalDataset(
                csv_mamm=csv_path if modality == 'mamm' else None,
                csv_us=csv_path if modality == 'us' else None,
                csv_therm=csv_path if modality == 'therm' else None,
                img_size=img_size,
                is_train=is_train,
                data_root=data_root
            )
            loader = DataLoader(
                dataset.get_modality_subset(modality),
                batch_size=batch_size,
                shuffle=is_train,
                num_workers=num_workers,
                pin_memory=True,
                drop_last=is_train
            )
            loaders.append(loader)
        else:
            loaders.append(None)

    return tuple(loaders)


class SyntheticTriModalDataset(Dataset):
    """
    Synthetic dataset for testing and demos.

    Generates random images with labels for all three modalities.

    Args:
        num_samples: Number of samples per modality
        img_size: Image size
        num_classes: Number of classes
    """

    def __init__(
        self,
        num_samples: int = 100,
        img_size: int = 224,
        num_classes: int = 2
    ):
        super().__init__()

        self.num_samples = num_samples
        self.img_size = img_size
        self.num_classes = num_classes

        # Generate labels
        self.labels = torch.randint(0, num_classes, (num_samples,))

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Generate a synthetic paired sample."""
        # Generate random images (with some structure based on label)
        label = self.labels[idx].item()

        # Add slight bias based on label for learnable patterns
        base = 0.1 * label

        mamm = torch.randn(3, self.img_size, self.img_size) * 0.5 + base
        us = torch.randn(3, self.img_size, self.img_size) * 0.5 + base
        therm = torch.randn(3, self.img_size, self.img_size) * 0.5 + base

        # Normalize to valid range
        mamm = torch.clamp(mamm, -2, 2)
        us = torch.clamp(us, -2, 2)
        therm = torch.clamp(therm, -2, 2)

        return {
            'mamm': mamm,
            'us': us,
            'therm': therm,
            'label': label,
            'patient_id': f'synthetic_{idx}',
            'present_mask': {'mamm': True, 'us': True, 'therm': True}
        }


if __name__ == '__main__':
    # Test synthetic dataset
    dataset = SyntheticTriModalDataset(num_samples=10, img_size=224)
    sample = dataset[0]

    print(f"Mammography shape: {sample['mamm'].shape}")
    print(f"Ultrasound shape: {sample['us'].shape}")
    print(f"Thermography shape: {sample['therm'].shape}")
    print(f"Label: {sample['label']}")
    print(f"Patient ID: {sample['patient_id']}")
    print("Dataset test passed!")
