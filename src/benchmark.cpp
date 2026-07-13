#include "gaussian_blur.hpp"
#include "benchmark.hpp"

#include <chrono>
#include <fstream>
#include <iostream>
#include <iomanip>

namespace gb {

namespace {

double timeCPU(const Image& img, int radius, float sigma, Image& outResult) {
    auto start = std::chrono::high_resolution_clock::now();
    outResult = gaussianBlurCPU(img, radius, sigma);
    auto end = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
}

// TODO once CUDA kernels are implemented: replace this with proper
// cudaEventRecord/cudaEventElapsedTime timing (wall-clock via
// chrono is NOT accurate for GPU work because kernel launches are
// asynchronous - you'll under-measure without a device sync or events).
double timeGPU(const Image& img, int radius, float sigma, Image& outResult,
                bool useSharedMem) {
    auto start = std::chrono::high_resolution_clock::now();
    outResult = useSharedMem
        ? gaussianBlurCUDA_SharedMem(img, radius, sigma)
        : gaussianBlurCUDA_Naive(img, radius, sigma);
    auto end = std::chrono::high_resolution_clock::now();
    return std::chrono::duration<double, std::milli>(end - start).count();
}

} // namespace

void runBenchmarkSuite(const std::vector<int>& resolutions,
                        int kernelRadius, float sigma,
                        const std::string& csvOutputPath) {
    std::ofstream csv(csvOutputPath);
    csv << "resolution,cpu_ms,gpu_naive_ms,gpu_shared_ms,"
           "speedup_naive,speedup_shared,max_diff_naive,max_diff_shared\n";

    for (int res : resolutions) {
        std::cout << "Benchmarking " << res << "x" << res << "...\n";

        Image input = generateSyntheticImage(res, res);
        Image cpuResult, gpuNaiveResult, gpuSharedResult;

        double cpuMs = timeCPU(input, kernelRadius, sigma, cpuResult);

        double naiveMs = -1, sharedMs = -1;
        int diffNaive = -1, diffShared = -1;

        try {
            naiveMs = timeGPU(input, kernelRadius, sigma, gpuNaiveResult, false);
            diffNaive = maxAbsDifference(cpuResult, gpuNaiveResult);
        } catch (const std::exception& e) {
            std::cout << "  [naive GPU kernel not ready] " << e.what() << "\n";
        }

        try {
            sharedMs = timeGPU(input, kernelRadius, sigma, gpuSharedResult, true);
            diffShared = maxAbsDifference(cpuResult, gpuSharedResult);
        } catch (const std::exception& e) {
            std::cout << "  [shared-mem GPU kernel not ready] " << e.what() << "\n";
        }

        double speedupNaive = (naiveMs > 0) ? cpuMs / naiveMs : -1;
        double speedupShared = (sharedMs > 0) ? cpuMs / sharedMs : -1;

        csv << res << "," << cpuMs << "," << naiveMs << "," << sharedMs << ","
            << speedupNaive << "," << speedupShared << ","
            << diffNaive << "," << diffShared << "\n";
    }

    std::cout << "Results written to " << csvOutputPath << "\n";
}

} // namespace gb
