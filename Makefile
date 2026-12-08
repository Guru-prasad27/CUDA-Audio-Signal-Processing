NVCC = nvcc
NVCCFLAGS = -O2 -std=c++17
TARGET = gpu_processor
SOURCE = src/gpu_processing.cu
LIBS = -lcufft

INPUT = dataset/audio_input.bin
OUTPUT = output/gpu_audio.bin
SPECTRUM = results/gpu_spectrum.bin
FILES = 120

all: $(TARGET)

$(TARGET): $(SOURCE)
	$(NVCC) $(NVCCFLAGS) $(SOURCE) -o $(TARGET) $(LIBS)

run: $(TARGET)
	mkdir -p output results
	./$(TARGET) $(INPUT) $(OUTPUT) $(SPECTRUM) $(FILES)

clean:
	rm -f $(TARGET)

.PHONY: all run clean
