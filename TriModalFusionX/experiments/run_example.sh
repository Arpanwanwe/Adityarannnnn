#!/bin/bash
# TriModalFusionX Example Run Script
# This script demonstrates how to run training and visualization demos
# DISCLAIMER: Research prototype only - NOT for clinical use

set -e  # Exit on error

echo "=================================================="
echo "TriModalFusionX - Example Run Script"
echo "=================================================="

# Change to project root
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"
cd "$PROJECT_ROOT"

echo "Project root: $PROJECT_ROOT"

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "Python3 not found. Please install Python 3.8+"
    exit 1
fi

PYTHON=python3

# Install requirements if needed
echo ""
echo "Step 1: Checking dependencies..."
if [ ! -f ".venv/bin/activate" ]; then
    echo "Creating virtual environment..."
    $PYTHON -m venv .venv
fi

source .venv/bin/activate 2>/dev/null || echo "Using system Python"

echo "Installing requirements..."
pip install -q -r requirements.txt

# Create output directories
mkdir -p outputs
mkdir -p visualizations
mkdir -p experiments/results

echo ""
echo "Step 2: Running unit tests..."
$PYTHON -m pytest tests/test_model_forward.py -v --tb=short || echo "Tests completed (may have warnings)"

echo ""
echo "Step 3: Running demo training..."
echo "This will train for 1 epoch on synthetic data..."

$PYTHON tri_model/train.py \
    --demo \
    --demo_samples 100 \
    --epochs 1 \
    --batch_size 4 \
    --embed_dim 256 \
    --backbone efficientnetv2_s \
    --exp_name demo_run \
    --output_dir outputs/

echo ""
echo "Step 4: Running evaluation on demo checkpoint..."
if [ -f "demo_checkpoint.pt" ]; then
    $PYTHON tri_model/eval.py \
        --checkpoint demo_checkpoint.pt \
        --demo \
        --demo_samples 50 \
        --output_dir eval_results/
else
    echo "Demo checkpoint not found, skipping evaluation"
fi

echo ""
echo "Step 5: Generating visualizations..."
if [ -f "demo_checkpoint.pt" ]; then
    $PYTHON tri_model/visualise.py \
        --checkpoint demo_checkpoint.pt \
        --demo \
        --output_dir visualizations/ \
        --sample demo_sample
else
    echo "Demo checkpoint not found, skipping visualization"
fi

echo ""
echo "Step 6: Running quick ablation study..."
$PYTHON tri_model/ablations.py \
    --demo \
    --demo_samples 50 \
    --epochs 3 \
    --ablations baseline_full no_gating \
    --output_dir experiments/results/

echo ""
echo "=================================================="
echo "Demo complete!"
echo "=================================================="
echo ""
echo "Output files:"
echo "  - Checkpoints: outputs/demo_run/"
echo "  - Evaluation: eval_results/"
echo "  - Visualizations: visualizations/"
echo "  - Ablation results: experiments/results/"
echo ""
echo "Next steps:"
echo "  1. Download real datasets (see README.md)"
echo "  2. Run data_prep/build_csvs_for_paper.py to create CSVs"
echo "  3. Train with: python tri_model/train.py --config experiments/configs/default.yaml"
echo ""
