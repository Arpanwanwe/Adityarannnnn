#!/usr/bin/env python3
"""
Build CSV Files for Dataset Organization

This script scans local dataset folders and produces three CSVs:
- mammography.csv
- ultrasound.csv
- thermography.csv

Supports DICOM and standard image formats (PNG, JPG, etc.)

Expected Dataset Structure:
- MAMOS (Mammography): https://ibdc.dbtindia.gov.in/ibia/study_details_browse/MAMOS_1000000004/
- Thermography (Mendeley): https://data.mendeley.com/datasets/mhrt4svjxc/3
- Ultrasound (BUSI): https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset

Usage:
    python build_csvs_for_paper.py \\
        --mamm_root /path/to/MAMOS \\
        --therm_root /path/to/thermography \\
        --us_root /path/to/BUSI \\
        --output_dir data/csvs/

DISCLAIMER: Research prototype only - NOT for clinical use.
"""

import os
import sys
import argparse
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd
from tqdm import tqdm

# Optional DICOM support
try:
    import pydicom
    HAS_PYDICOM = True
except ImportError:
    HAS_PYDICOM = False


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Build CSV files for multimodal breast cancer datasets',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument('--mamm_root', type=str, default=None,
                        help='Root directory for MAMOS mammography dataset')
    parser.add_argument('--therm_root', type=str, default=None,
                        help='Root directory for Mendeley thermography dataset')
    parser.add_argument('--us_root', type=str, default=None,
                        help='Root directory for BUSI ultrasound dataset')
    parser.add_argument('--output_dir', type=str, default='data/csvs/',
                        help='Output directory for CSV files')
    parser.add_argument('--compute_checksums', action='store_true',
                        help='Compute MD5 checksums for each file')

    return parser.parse_args()


def compute_checksum(filepath: str) -> str:
    """Compute MD5 checksum of a file."""
    h = hashlib.md5()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()


def is_image_file(path: str) -> bool:
    """Check if file is an image."""
    ext = Path(path).suffix.lower()
    return ext in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif',
                   '.dcm', '.dicom', '']


def infer_label_from_path(path: str) -> Optional[int]:
    """
    Infer label from folder name.

    Common patterns:
    - benign/malignant folders
    - normal/abnormal folders
    - 0/1 folders
    """
    path_lower = path.lower()

    if any(x in path_lower for x in ['malignant', 'cancer', 'positive', 'abnormal']):
        return 1
    elif any(x in path_lower for x in ['benign', 'normal', 'negative', 'healthy']):
        return 0

    # Check for numeric folder names
    parts = Path(path).parts
    for part in parts:
        if part in ['0', '1']:
            return int(part)

    return None


def extract_patient_id_from_path(path: str, prefix: str = '') -> str:
    """Extract patient ID from file path."""
    filename = Path(path).stem

    # Remove common prefixes/suffixes
    for rem in ['_mask', '_segmentation', '_seg', '_roi']:
        filename = filename.replace(rem, '')

    return f"{prefix}_{filename}" if prefix else filename


def scan_mammography_dataset(
    root: str,
    compute_checksums: bool = False
) -> pd.DataFrame:
    """
    Scan MAMOS mammography dataset.

    MAMOS structure expected:
    root/
    ├── benign/
    │   └── patient_id/
    │       └── images...
    └── malignant/
        └── patient_id/
            └── images...

    Args:
        root: Root directory
        compute_checksums: Whether to compute checksums

    Returns:
        DataFrame with columns: patient_id, label, mamm_path, site, checksum, notes
    """
    records = []

    print(f"Scanning mammography dataset: {root}")

    for dirpath, dirnames, filenames in tqdm(os.walk(root), desc="Mammography"):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)

            if not is_image_file(filepath):
                continue

            # Skip masks
            if 'mask' in filename.lower() or 'seg' in filename.lower():
                continue

            label = infer_label_from_path(filepath)
            patient_id = extract_patient_id_from_path(filepath, 'MAMOS')
            checksum = compute_checksum(filepath) if compute_checksums else ''

            records.append({
                'patient_id': patient_id,
                'label': label if label is not None else '',
                'mamm_path': filepath,
                'site': 'MAMOS',
                'checksum': checksum,
                'notes': ''
            })

    df = pd.DataFrame(records)
    print(f"Found {len(df)} mammography images")
    return df


def scan_thermography_dataset(
    root: str,
    compute_checksums: bool = False
) -> pd.DataFrame:
    """
    Scan Mendeley thermography dataset.

    Expected structure:
    root/
    ├── Healthy/
    │   └── images...
    └── Sick/
        └── images...

    Or similar benign/malignant structure.

    Args:
        root: Root directory
        compute_checksums: Whether to compute checksums

    Returns:
        DataFrame with columns
    """
    records = []

    print(f"Scanning thermography dataset: {root}")

    for dirpath, dirnames, filenames in tqdm(os.walk(root), desc="Thermography"):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)

            if not is_image_file(filepath):
                continue

            label = infer_label_from_path(filepath)
            patient_id = extract_patient_id_from_path(filepath, 'THERM')
            checksum = compute_checksum(filepath) if compute_checksums else ''

            records.append({
                'patient_id': patient_id,
                'label': label if label is not None else '',
                'therm_path': filepath,
                'site': 'Mendeley',
                'checksum': checksum,
                'notes': ''
            })

    df = pd.DataFrame(records)
    print(f"Found {len(df)} thermography images")
    return df


def scan_ultrasound_dataset(
    root: str,
    compute_checksums: bool = False
) -> pd.DataFrame:
    """
    Scan BUSI ultrasound dataset.

    Expected structure:
    root/
    ├── benign/
    │   └── images...
    ├── malignant/
    │   └── images...
    └── normal/
        └── images...

    Args:
        root: Root directory
        compute_checksums: Whether to compute checksums

    Returns:
        DataFrame with columns
    """
    records = []

    print(f"Scanning ultrasound dataset: {root}")

    for dirpath, dirnames, filenames in tqdm(os.walk(root), desc="Ultrasound"):
        for filename in filenames:
            filepath = os.path.join(dirpath, filename)

            if not is_image_file(filepath):
                continue

            # Skip masks in BUSI
            if 'mask' in filename.lower():
                continue

            label = infer_label_from_path(filepath)

            # BUSI specific: normal is often considered benign (label=0)
            if 'normal' in filepath.lower():
                label = 0

            patient_id = extract_patient_id_from_path(filepath, 'BUSI')
            checksum = compute_checksum(filepath) if compute_checksums else ''

            # Check for corresponding mask
            mask_path = ''
            possible_mask = filepath.replace('.png', '_mask.png')
            if os.path.exists(possible_mask):
                mask_path = possible_mask

            records.append({
                'patient_id': patient_id,
                'label': label if label is not None else '',
                'us_path': filepath,
                'site': 'BUSI',
                'checksum': checksum,
                'notes': f'mask:{mask_path}' if mask_path else ''
            })

    df = pd.DataFrame(records)
    print(f"Found {len(df)} ultrasound images")
    return df


def main():
    """Main function."""
    args = parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("="*60)
    print("Building CSV files for multimodal breast cancer datasets")
    print("="*60)

    # Process each dataset
    if args.mamm_root and os.path.exists(args.mamm_root):
        mamm_df = scan_mammography_dataset(args.mamm_root, args.compute_checksums)
        mamm_path = output_dir / 'mammography.csv'
        mamm_df.to_csv(mamm_path, index=False)
        print(f"Saved: {mamm_path}")
    else:
        print("Mammography root not provided or doesn't exist, skipping...")

    if args.therm_root and os.path.exists(args.therm_root):
        therm_df = scan_thermography_dataset(args.therm_root, args.compute_checksums)
        therm_path = output_dir / 'thermography.csv'
        therm_df.to_csv(therm_path, index=False)
        print(f"Saved: {therm_path}")
    else:
        print("Thermography root not provided or doesn't exist, skipping...")

    if args.us_root and os.path.exists(args.us_root):
        us_df = scan_ultrasound_dataset(args.us_root, args.compute_checksums)
        us_path = output_dir / 'ultrasound.csv'
        us_df.to_csv(us_path, index=False)
        print(f"Saved: {us_path}")
    else:
        print("Ultrasound root not provided or doesn't exist, skipping...")

    print("\n" + "="*60)
    print("CSV generation complete!")
    print("="*60)

    # Print summary
    print("\nDataset Links (for downloading):")
    print("  MAMOS (Mammography): https://ibdc.dbtindia.gov.in/ibia/study_details_browse/MAMOS_1000000004/")
    print("  Thermography (Mendeley): https://data.mendeley.com/datasets/mhrt4svjxc/3")
    print("  Ultrasound (BUSI): https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset")


if __name__ == '__main__':
    main()
