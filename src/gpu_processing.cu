
#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <vector>
#include <cstdlib>

#define CUDA_CHECK(call)                                      \
    do {                                                      \
        cudaError_t error = call;                             \
        if (error != cudaSuccess) {                           \
            std::cerr << cudaGetErrorString(error) << '\n';   \
            return 1;                                         \
        }                                                     \
    } while (0)

#define CUFFT_CHECK(call)                                     \
    do {                                                      \
        cufftResult error = call;                             \
        if (error != CUFFT_SUCCESS) {                         \
            std::cerr << "cuFFT error: " << error << '\n';     \
            return 1;                                         \
        }                                                     \
    } while (0)

// CUDA moving-average filtering kernel
__global__ void movingAverage(
    const float* input,
    float* output,
    int samplesPerFile,
    int totalSamples)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= totalSamples) return;

    int position = idx % samplesPerFile;
    int base = idx - position;

    float sum = 0.0f;

    for (int k = -2; k <= 2; k++) {
        int neighbor = position + k;

        if (neighbor >= 0 && neighbor < samplesPerFile) {
            sum += input[base + neighbor];
        }
    }

    output[idx] = sum / 5.0f;
}

int main(int argc, char* argv[]) {

    if (argc != 5) {
        std::cerr << "Usage: " << argv[0]
                  << " input.bin output.bin spectrum.bin file_count\n";
        return 1;
    }

    const char* inputPath = argv[1];
    const char* outputPath = argv[2];
    const char* spectrumPath = argv[3];

    int fileCount = std::atoi(argv[4]);
    const int samplesPerFile = 32000;

    if (fileCount <= 0) {
        std::cerr << "Invalid file count\n";
        return 1;
    }

    int totalSamples = fileCount * samplesPerFile;
    int spectrumSize = samplesPerFile / 2 + 1;

    size_t inputBytes = totalSamples * sizeof(float);
    size_t spectrumBytes =
        fileCount * spectrumSize * sizeof(cufftComplex);

    std::vector<float> hostInput(totalSamples);
    std::vector<float> hostOutput(totalSamples);
    std::vector<cufftComplex> hostSpectrum(
        fileCount * spectrumSize
    );

    std::ifstream inputFile(inputPath, std::ios::binary);

    if (!inputFile.read(
        reinterpret_cast<char*>(hostInput.data()), inputBytes)) {
        std::cerr << "Could not read input dataset\n";
        return 1;
    }

    inputFile.close();

    float *deviceInput = nullptr;
    float *deviceOutput = nullptr;
    cufftComplex *deviceSpectrum = nullptr;

    CUDA_CHECK(cudaMalloc(&deviceInput, inputBytes));
    CUDA_CHECK(cudaMalloc(&deviceOutput, inputBytes));
    CUDA_CHECK(cudaMalloc(&deviceSpectrum, spectrumBytes));

    CUDA_CHECK(cudaMemcpy(
        deviceInput,
        hostInput.data(),
        inputBytes,
        cudaMemcpyHostToDevice
    ));

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    CUDA_CHECK(cudaEventRecord(start));

    int threads = 256;
    int blocks = (totalSamples + threads - 1) / threads;

    movingAverage<<<blocks, threads>>>(
        deviceInput,
        deviceOutput,
        samplesPerFile,
        totalSamples
    );

    CUDA_CHECK(cudaGetLastError());

    cufftHandle plan;

    CUFFT_CHECK(cufftPlan1d(
        &plan,
        samplesPerFile,
        CUFFT_R2C,
        fileCount
    ));

    CUFFT_CHECK(cufftExecR2C(
        plan,
        deviceOutput,
        deviceSpectrum
    ));

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float gpuTime = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpuTime, start, stop));

    CUDA_CHECK(cudaMemcpy(
        hostOutput.data(),
        deviceOutput,
        inputBytes,
        cudaMemcpyDeviceToHost
    ));

    CUDA_CHECK(cudaMemcpy(
        hostSpectrum.data(),
        deviceSpectrum,
        spectrumBytes,
        cudaMemcpyDeviceToHost
    ));

    std::ofstream outputFile(outputPath, std::ios::binary);
    outputFile.write(
        reinterpret_cast<const char*>(hostOutput.data()),
        inputBytes
    );
    outputFile.close();

    std::ofstream spectrumFile(spectrumPath, std::ios::binary);
    spectrumFile.write(
        reinterpret_cast<const char*>(hostSpectrum.data()),
        spectrumBytes
    );
    spectrumFile.close();

    std::cout << "\n========== CUDA AUDIO PROCESSING ==========\n";
    std::cout << "GPU batch files: " << fileCount << '\n';
    std::cout << "Samples per file: " << samplesPerFile << '\n';
    std::cout << "Total samples: " << totalSamples << '\n';
    std::cout << "CUDA filter + cuFFT time: "
              << gpuTime << " ms\n";
    std::cout << "Processed audio saved successfully\n";
    std::cout << "Frequency spectrum saved successfully\n";
    std::cout << "===========================================\n";

    cufftDestroy(plan);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    cudaFree(deviceInput);
    cudaFree(deviceOutput);
    cudaFree(deviceSpectrum);

    return 0;
}
