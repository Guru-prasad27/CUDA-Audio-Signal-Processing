#!/bin/bash
set -e

cd "$(dirname "$0")"

echo "=================================="
echo " CUDA Audio Signal Processing"
echo "=================================="

# Generate dataset if it does not exist
if [ ! -f dataset/audio_input.bin ]; then
    echo "Dataset not found. Generating dataset..."
    python3 src/generate_dataset.py
fi

# Build CUDA program
make

# Create output directories
mkdir -p output results

# Run GPU processing
make run

echo "=================================="
echo " Processing completed successfully"
echo "=================================="
