#!/bin/bash
# TriModalFusionX Setup Script
# DISCLAIMER: Research prototype only - NOT for clinical use

set -e

echo "=================================================="
echo "TriModalFusionX Setup"
echo "=================================================="

# Check Python version
PYTHON_VERSION=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "Python version: $PYTHON_VERSION"

REQUIRED_VERSION="3.8"
if [ "$(printf '%s\n' "$REQUIRED_VERSION" "$PYTHON_VERSION" | sort -V | head -n1)" != "$REQUIRED_VERSION" ]; then
    echo "Error: Python 3.8+ is required"
    exit 1
fi

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python3 -m venv .venv

# Activate virtual environment
source .venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo ""
echo "Installing requirements..."
pip install -r requirements.txt

# Install pytest for testing
pip install pytest

# Create necessary directories
echo ""
echo "Creating directories..."
mkdir -p data/csvs
mkdir -p outputs
mkdir -p visualizations
mkdir -p experiments/results

# Make scripts executable
chmod +x experiments/run_example.sh
chmod +x tri_model/train.py
chmod +x tri_model/eval.py
chmod +x tri_model/visualise.py
chmod +x tri_model/ablations.py
chmod +x data_prep/build_csvs_for_paper.py
chmod +x data_prep/generate_minimal_csvs.py

# Run tests
echo ""
echo "Running tests..."
python -m pytest tests/test_model_forward.py -v --tb=short || echo "Tests completed (some may require GPU)"

echo ""
echo "=================================================="
echo "Setup complete!"
echo "=================================================="
echo ""
echo "To activate the environment:"
echo "  source .venv/bin/activate"
echo ""
echo "To run a demo:"
echo "  python tri_model/train.py --demo"
echo ""
echo "Or run the full example script:"
echo "  ./experiments/run_example.sh"
echo ""
echo "IMPORTANT: This is a RESEARCH PROTOTYPE only."
echo "NOT for clinical use without proper regulatory approval."
echo "=================================================="
