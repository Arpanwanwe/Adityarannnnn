#!/usr/bin/env python3
"""
Generate Minimal CSV Files

This script generates stable unique IDs (MD5-based or counter), computes checksums,
and extracts minimal metadata when dataset sources lack structured metadata.

Useful for:
- Creating initial CSV files for datasets without metadata
- Generating deterministic patient IDs from file content
- Extracting labels from folder structure

Usage:
    python generate_minimal_csvs.py \\
        --input_dir /path/to/images \\
        --modality mammography \\
        --output_csv mammography_minimal.csv

DISCLAIMER: Research prototype only - NOT for clinical use.
"""

import os
import sys
import argparse
import hashlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import Counter
import pandas as pd
from tqdm import tqdm


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='Generate minimal CSV with stable IDs and checksums',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument('--input_dir', type=str, required=True,
                        help='Input directory containing images')
    parser.add_argument('--modality', type=str, required=True,
                        choices=['mammography', 'ultrasound', 'thermography'],
                        help='Modality type')
    parser.add_argument('--output_csv', type=str, required=True,
                        help='Output CSV file path')
    parser.add_argument('--id_method', type=str, default='md5',
                        choices=['md5', 'counter', 'filename'],
                        help='Method for generating patient IDs')
    parser.add_argument('--site_name', type=str, default='unknown',
                        help='Site/source name')
    parser.add_argument('--recursive', action='store_true', default=True,
                        help='Recursively search subdirectories')
    parser.add_argument('--include_extensions', type=str, nargs='+',
                        default=['.png', '.jpg', '.jpeg', '.dcm', '.tif', '.bmp'],
                        help='Image extensions to include')

    return parser.parse_args()


def compute_file_md5(filepath: str) -> str:
    """Compute MD5 hash of file contents."""
    h = hashlib.md5()
    with open(filepath, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()


def generate_stable_id(filepath: str, method: str, counter: int) -> str:
    """
    Generate a stable, reproducible patient ID.

    Args:
        filepath: Path to file
        method: 'md5', 'counter', or 'filename'
        counter: Current counter value

    Returns:
        Stable ID string
    """
    if method == 'md5':
        # Use first 12 characters of MD5 hash
        file_hash = compute_file_md5(filepath)
        return f"ID_{file_hash[:12]}"

    elif method == 'counter':
        return f"PAT_{counter:06d}"

    elif method == 'filename':
        # Use filename (sanitized)
        stem = Path(filepath).stem
        # Remove common suffixes
        for suffix in ['_mask', '_seg', '_roi', '_crop']:
            stem = stem.replace(suffix, '')
        return stem

    else:
        raise ValueError(f"Unknown ID method: {method}")


def infer_label_from_path(filepath: str) -> Tuple[Optional[int], str]:
    """
    Infer label from folder structure.

    Returns:
        Tuple of (label, label_source)
    """
    path_lower = filepath.lower()

    # Check for common label indicators
    if any(x in path_lower for x in ['malignant', 'cancer', 'positive', 'tumor', 'sick']):
        return 1, 'folder_name'
    elif any(x in path_lower for x in ['benign', 'normal', 'negative', 'healthy']):
        return 0, 'folder_name'

    # Check parent folder
    parent = Path(filepath).parent.name.lower()
    if parent in ['0', 'benign', 'normal', 'healthy', 'negative']:
        return 0, 'parent_folder'
    elif parent in ['1', 'malignant', 'cancer', 'positive', 'tumor', 'sick']:
        return 1, 'parent_folder'

    return None, 'unknown'


def find_images(
    root: str,
    extensions: List[str],
    recursive: bool = True
) -> List[str]:
    """
    Find all image files in directory.

    Args:
        root: Root directory
        extensions: List of valid extensions
        recursive: Search recursively

    Returns:
        List of file paths
    """
    images = []
    extensions = [e.lower() for e in extensions]

    if recursive:
        for dirpath, dirnames, filenames in os.walk(root):
            for filename in filenames:
                if Path(filename).suffix.lower() in extensions:
                    images.append(os.path.join(dirpath, filename))
    else:
        for filename in os.listdir(root):
            filepath = os.path.join(root, filename)
            if os.path.isfile(filepath) and Path(filename).suffix.lower() in extensions:
                images.append(filepath)

    return sorted(images)


def main():
    """Main function."""
    args = parse_args()

    print("="*60)
    print("Generating Minimal CSV with Stable IDs")
    print("="*60)
    print(f"Input directory: {args.input_dir}")
    print(f"Modality: {args.modality}")
    print(f"ID method: {args.id_method}")
    print(f"Output: {args.output_csv}")

    # Find all images
    print("\nScanning for images...")
    images = find_images(
        args.input_dir,
        args.include_extensions,
        args.recursive
    )

    print(f"Found {len(images)} images")

    if len(images) == 0:
        print("No images found. Exiting.")
        return

    # Process each image
    records = []
    label_sources = Counter()

    path_column = {
        'mammography': 'mamm_path',
        'ultrasound': 'us_path',
        'thermography': 'therm_path'
    }[args.modality]

    print("Processing images...")
    for counter, filepath in enumerate(tqdm(images), 1):
        # Generate stable ID
        patient_id = generate_stable_id(filepath, args.id_method, counter)

        # Infer label
        label, label_source = infer_label_from_path(filepath)
        label_sources[label_source] += 1

        # Compute checksum
        checksum = compute_file_md5(filepath)

        # Get relative path
        try:
            rel_path = os.path.relpath(filepath, args.input_dir)
        except ValueError:
            rel_path = filepath

        # Build record
        record = {
            'patient_id': patient_id,
            'label': label if label is not None else '',
            path_column: rel_path,
            'site': args.site_name,
            'checksum': checksum,
            'notes': f'label_source:{label_source}'
        }

        records.append(record)

    # Create DataFrame
    df = pd.DataFrame(records)

    # Ensure output directory exists
    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save CSV
    df.to_csv(args.output_csv, index=False)

    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Total images: {len(df)}")
    print(f"\nLabel distribution:")
    print(df['label'].value_counts(dropna=False).to_string())
    print(f"\nLabel sources:")
    for source, count in label_sources.items():
        print(f"  {source}: {count}")
    print(f"\nOutput saved to: {args.output_csv}")

    # Print first few rows
    print(f"\nSample records:")
    print(df.head().to_string())


if __name__ == '__main__':
    main()
