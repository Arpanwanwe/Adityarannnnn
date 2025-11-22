# TriModalFusionX

**Multimodal Breast Cancer Detection using Mammography, Ultrasound, and Thermography**

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12+-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **DISCLAIMER**: This is a **RESEARCH PROTOTYPE ONLY**. It is NOT intended for clinical use and must undergo IRB approval and regulatory review before any deployment in a clinical setting.

## Overview

TriModalFusionX is a PyTorch-based deep learning framework for fusing three breast imaging modalities:
- **Mammography** - X-ray imaging of breast tissue
- **Ultrasound** - High-frequency sound wave imaging
- **Thermography** - Infrared thermal imaging

The architecture leverages cross-modal attention mechanisms to effectively combine information from all three modalities for improved breast cancer detection.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        TriModalFusionX_v2                           │
├─────────────────────────────────────────────────────────────────────┤
│  ┌───────────┐   ┌───────────┐   ┌───────────┐                     │
│  │ Mammogram │   │ Ultrasound│   │Thermograph│                     │
│  └─────┬─────┘   └─────┬─────┘   └─────┬─────┘                     │
│        │               │               │                            │
│  ┌─────▼─────┐   ┌─────▼─────┐   ┌─────▼─────┐                     │
│  │   Timm    │   │   Timm    │   │   Timm    │  Modality Encoders  │
│  │  Encoder  │   │  Encoder  │   │  Encoder  │  (EfficientNetV2)   │
│  └─────┬─────┘   └─────┬─────┘   └─────┬─────┘                     │
│        │               │               │                            │
│  ┌─────▼─────────────────────────────────▼─────┐                   │
│  │         Cross-Modal Fusion Transformer       │                   │
│  │  ┌─────────────────────────────────────┐    │                   │
│  │  │   Intra-Modality Self-Attention     │    │                   │
│  │  ├─────────────────────────────────────┤    │                   │
│  │  │   Cross-Modality Attention          │    │                   │
│  │  ├─────────────────────────────────────┤    │                   │
│  │  │   Global Self-Attention             │    │                   │
│  │  └─────────────────────────────────────┘    │                   │
│  └──────────────────┬──────────────────────────┘                   │
│                     │                                               │
│  ┌──────────────────▼──────────────────┐                           │
│  │          Modality Gating            │                           │
│  │   (Learnable per-sample weights)    │                           │
│  └──────────────────┬──────────────────┘                           │
│                     │                                               │
│  ┌──────────────────▼──────────────────┐                           │
│  │      Classification Head            │                           │
│  │   (+ Auxiliary per-modality heads)  │                           │
│  └──────────────────┬──────────────────┘                           │
│                     │                                               │
│              ┌──────▼──────┐                                       │
│              │  Prediction │                                       │
│              │ (Benign/Mal)│                                       │
│              └─────────────┘                                       │
└─────────────────────────────────────────────────────────────────────┘
```

## Key Features

- **Cross-Modal Attention**: Each modality can attend to and learn from others
- **Modality Gating**: Learnable per-sample weights for each modality
- **Modality Dropout**: Robust training with missing modalities
- **Multi-Task Learning**: Main + auxiliary classification heads
- **Explainability**: Grad-CAM and attention rollout visualizations
- **Flexible Backbones**: Support for timm models (EfficientNetV2, RegNet, etc.)

## Baseline Comparison

Based on results from the reference paper ([Deep Learning-Based Multimodal Breast Cancer Detection](Deep_Learning-Based_Multimodal_Breast_Cancer_Detection.pdf)):

| Modality | Best Model | Test Accuracy |
|----------|------------|---------------|
| Mammography | InceptionV3 | **83.58%** |
| Ultrasound | DenseNet121 | **83.86%** |
| Thermography | InceptionV3 | **79.60%** |

TriModalFusionX aims to surpass these single-modality baselines through effective multimodal fusion.

## Installation

### Prerequisites

- Python 3.8+
- CUDA 11.0+ (recommended for GPU training)

### Quick Setup

```bash
# Clone the repository
git clone https://github.com/your-repo/TriModalFusionX.git
cd TriModalFusionX

# Run setup script
chmod +x setup.sh
./setup.sh

# Or manual installation
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Dataset Download

Download the following datasets:

1. **MAMOS (Mammography)**
   - URL: https://ibdc.dbtindia.gov.in/ibia/study_details_browse/MAMOS_1000000004/
   - Registration required

2. **Thermography (Mendeley)**
   - URL: https://data.mendeley.com/datasets/mhrt4svjxc/3
   - Direct download available

3. **Ultrasound (BUSI - Kaggle)**
   - URL: https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset
   - Kaggle account required

### Generate CSV Files

After downloading, generate CSV metadata files:

```bash
python data_prep/build_csvs_for_paper.py \
    --mamm_root /path/to/MAMOS \
    --therm_root /path/to/thermography \
    --us_root /path/to/BUSI \
    --output_dir data/csvs/
```

## Quick Start

### Demo Training (Synthetic Data)

```bash
# Run demo training (1 epoch on synthetic data)
python tri_model/train.py --demo --demo_samples 100

# This creates demo_checkpoint.pt
```

### Full Training

```bash
# Train with default config
python tri_model/train.py \
    --config experiments/configs/default.yaml \
    --paired_csv data/csvs/paired_data.csv \
    --data_root data/

# Or with individual modality CSVs
python tri_model/train.py \
    --csv_mamm data/csvs/mammography.csv \
    --csv_us data/csvs/ultrasound.csv \
    --csv_therm data/csvs/thermography.csv
```

### Evaluation

```bash
python tri_model/eval.py \
    --checkpoint outputs/best_model.pt \
    --data_csv data/csvs/test.csv \
    --output_dir eval_results/
```

### Visualization

```bash
python tri_model/visualise.py \
    --checkpoint outputs/best_model.pt \
    --mamm_image sample_mammogram.png \
    --us_image sample_ultrasound.png \
    --therm_image sample_thermography.png \
    --output_dir visualizations/
```

### Ablation Studies

```bash
python tri_model/ablations.py \
    --config experiments/configs/default.yaml \
    --ablations all \
    --output_dir experiments/results/
```

## Project Structure

```
TriModalFusionX/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── LICENSE                      # MIT License
├── setup.sh                     # Setup script
├── baseline_report.txt          # Baseline comparison report
├── data_prep/
│   ├── build_csvs_for_paper.py  # Generate CSVs from datasets
│   └── generate_minimal_csvs.py # Minimal CSV generation
├── tri_model/
│   ├── __init__.py
│   ├── models.py                # Model architectures
│   ├── datasets.py              # Dataset classes
│   ├── losses.py                # Loss functions
│   ├── train.py                 # Training script
│   ├── eval.py                  # Evaluation script
│   ├── ablations.py             # Ablation studies
│   ├── visualise.py             # Visualization tools
│   └── utils.py                 # Utility functions
├── experiments/
│   ├── configs/
│   │   ├── default.yaml         # Default configuration
│   │   └── fusion_big.yaml      # Large model config
│   └── run_example.sh           # Example run script
├── notebooks/
│   └── demo_training.ipynb      # Jupyter notebook demo
└── tests/
    └── test_model_forward.py    # Unit tests
```

## Configuration

Key hyperparameters in `experiments/configs/default.yaml`:

```yaml
# Model
backbone: efficientnetv2_s
embed_dim: 512
num_heads: 8
num_cross_layers: 2

# Training
epochs: 100
batch_size: 16
lr: 0.0001
modality_dropout: 0.3

# Loss
focal_alpha: 0.25
focal_gamma: 2.0
contrastive_weight: 0.1
```

## IRB/Clinical Validation Checklist

Before any clinical use, the following must be completed:

- [ ] **IRB Approval**: Obtain Institutional Review Board approval
- [ ] **Patient Consent**: Ensure proper consent for data usage
- [ ] **Data De-identification**: Verify all PHI is removed/anonymized
- [ ] **Regulatory Compliance**: FDA 510(k) or equivalent approval
- [ ] **Clinical Validation**: Multi-site prospective validation study
- [ ] **Performance Benchmarking**: Compare against radiologist performance
- [ ] **Bias Assessment**: Evaluate performance across demographics
- [ ] **Failure Mode Analysis**: Document limitations and failure cases
- [ ] **Monitoring Plan**: Establish post-deployment monitoring
- [ ] **Documentation**: Complete clinical documentation package

## Limitations

1. **Research Only**: Not validated for clinical use
2. **Dataset Bias**: Trained on specific populations; may not generalize
3. **Missing Modalities**: Performance may degrade with missing data
4. **Hardware Requirements**: Requires GPU for efficient training
5. **Image Quality**: Sensitive to image quality variations

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{trimodalfusionx2025,
  title={TriModalFusionX: Cross-Modal Attention for Multimodal Breast Cancer Detection},
  author={TriModalFusionX Research Team},
  booktitle={Research Prototype},
  year={2025}
}
```

And the baseline reference paper:

```bibtex
@inproceedings{shankar2025deep,
  title={Deep Learning-Based Multimodal Breast Cancer Detection},
  author={Shankar, Nithya S and Adithya, R and Oviya, IR and others},
  booktitle={2025 International Conference on Computational Robotics, Testing and Engineering Evaluation (ICCRTEE)},
  year={2025},
  organization={IEEE}
}
```

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgments

- [timm](https://github.com/huggingface/pytorch-image-models) for pretrained backbones
- Dataset providers: MAMOS, Mendeley, Kaggle BUSI
- Reference paper authors

## Contact

For questions or issues, please open a GitHub issue.
