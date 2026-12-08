
# GPU-Accelerated Audio Signal Processing

## Project Overview

This project demonstrates GPU-accelerated audio signal processing using NVIDIA CUDA and cuFFT.

It processes 120 audio files, applies moving average noise reduction, performs frequency analysis, and calculates signal statistics.

The project also includes a CPU implementation for comparison.

## Technologies Used

- C++ and NVIDIA CUDA
- cuFFT (CUDA Fast Fourier Transform)
- Python
- NumPy, SciPy, Pandas
- SoundFile
- Matplotlib

## Dataset

- Number of audio files: 120
- Sample rate: 16,000 Hz
- Duration per file: 2 seconds
- Channels: Mono
- Samples per file: 32,000
- Total samples: 3,840,000

The dataset is synthetically generated using sinusoidal signals and noise.

## Processing Operations

1. Moving average noise reduction
2. Frequency spectrum analysis
3. Dominant frequency detection
4. RMS calculation
5. Peak amplitude calculation

## GPU Implementation

The CUDA implementation uses:

- A custom CUDA kernel for moving average filtering.
- cuFFT for batched frequency transformation.
- GPU memory allocation and data transfer.
- Batch processing of 120 audio files.

## CPU Implementation

The Python CPU implementation uses NumPy and SciPy to perform filtering and frequency analysis.

It supports command-line arguments for input, output, and results directories.

Example:

```bash
python3 src/cpu_processing.py \
    --input-dir dataset/samples \
    --output-dir output/cpu \
    --result-dir results
```

# Dataset Information

This project uses a synthetically generated audio dataset.

- Number of audio files: 120
- Sample rate: 16,000 Hz
- Duration: 2 seconds per file
- Channels: Mono
- Samples per file: 32,000

## Generate Dataset

Run:

```bash
python3 src/generate_dataset.py
```

The script generates the WAV files inside `dataset/samples/` and the packed binary input file used by the CUDA program.
