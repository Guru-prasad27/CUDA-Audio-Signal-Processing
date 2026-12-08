
import os
import glob
import time
import argparse
import numpy as np
import soundfile as sf
import pandas as pd
from scipy.fft import rfft


def process_audio(audio, sample_rate):

    # Moving average noise reduction
    kernel = np.ones(5) / 5
    filtered = np.convolve(audio, kernel, mode="same")

    # Frequency analysis
    spectrum = np.abs(rfft(filtered))
    frequencies = np.fft.rfftfreq(
        len(filtered), 1 / sample_rate
    )

    dominant_frequency = frequencies[np.argmax(spectrum)]

    # Signal statistics
    rms = np.sqrt(np.mean(filtered ** 2))
    peak = np.max(np.abs(filtered))

    return filtered, dominant_frequency, rms, peak


def main():

    parser = argparse.ArgumentParser(
        description="CPU Audio Signal Processing"
    )

    parser.add_argument(
        "--input-dir",
        default="dataset/samples",
        help="Input WAV directory"
    )

    parser.add_argument(
        "--output-dir",
        default="output/cpu",
        help="Processed audio output directory"
    )

    parser.add_argument(
        "--result-dir",
        default="results",
        help="Results CSV directory"
    )

    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.result_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.input_dir, "*.wav")))

    if not files:
        raise SystemExit("Error: No WAV files found in input directory.")

    results = []

    start = time.perf_counter()

    for file in files:

        audio, sample_rate = sf.read(file)

        processed, dominant_freq, rms, peak = process_audio(
            audio, sample_rate
        )

        output_file = os.path.join(
            args.output_dir, os.path.basename(file)
        )

        sf.write(output_file, processed, sample_rate)

        results.append({
            "filename": os.path.basename(file),
            "dominant_frequency": dominant_freq,
            "rms": rms,
            "peak": peak
        })

    elapsed = time.perf_counter() - start

    df = pd.DataFrame(results)
    df.to_csv(
        os.path.join(args.result_dir, "cpu_results.csv"),
        index=False
    )

    print("========== CPU PROCESSING ==========")
    print("Total files processed:", len(files))
    print("Execution time:", round(elapsed, 4), "seconds")
    print("Average time per file:",
          round(elapsed / len(files), 6), "seconds")
    print("Results saved: cpu_results.csv")
    print("====================================")


if __name__ == "__main__":
    main()
