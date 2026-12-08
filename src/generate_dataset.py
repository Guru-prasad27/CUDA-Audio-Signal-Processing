import os
import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000
DURATION = 2
FILE_COUNT = 120

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES_DIR = os.path.join(BASE_DIR, "dataset", "samples")
BINARY_FILE = os.path.join(BASE_DIR, "dataset", "audio_input.bin")

def main():
    os.makedirs(SAMPLES_DIR, exist_ok=True)

    all_audio = []

    for i in range(FILE_COUNT):
        frequency = 200 + (i * 25)
        sample_count = SAMPLE_RATE * DURATION

        t = np.arange(sample_count) / SAMPLE_RATE
        rng = np.random.default_rng(seed=i)

        signal = (
            0.5 * np.sin(2 * np.pi * frequency * t)
            + 0.02 * rng.normal(size=sample_count)
        )

        signal = signal.astype(np.float32)

        filename = f"audio_{i + 1:03d}.wav"
        sf.write(os.path.join(SAMPLES_DIR, filename),
                 signal, SAMPLE_RATE)

        all_audio.append(signal)

    audio_array = np.stack(all_audio).astype(np.float32)
    audio_array.tofile(BINARY_FILE)

    print("Dataset generated successfully!")
    print(f"Files: {FILE_COUNT}")
    print(f"Sample rate: {SAMPLE_RATE} Hz")
    print(f"Samples per file: {SAMPLE_RATE * DURATION}")
    print(f"Binary dataset: {BINARY_FILE}")

if __name__ == "__main__":
    main()
