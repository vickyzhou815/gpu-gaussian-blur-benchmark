#include "benchmark.hpp"
#include <iostream>
#include <vector>
#include <string>

int main(int argc, char** argv) {
    // Defaults: 512 -> 4K, matching the project plan
    std::vector<int> resolutions = {512, 1024, 2048, 4096};
    int kernelRadius = 5;      // -> 11x11 kernel
    float sigma = 2.0f;
    std::string csvOutputPath = "results/benchmark_results.csv";

    // Minimal manual arg parsing - swap for a proper CLI lib later if needed.
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--radius" && i + 1 < argc) {
            kernelRadius = std::stoi(argv[++i]);
        } else if (arg == "--sigma" && i + 1 < argc) {
            sigma = std::stof(argv[++i]);
        } else if (arg == "--out" && i + 1 < argc) {
            csvOutputPath = argv[++i];
        } else if (arg == "--help") {
            std::cout << "Usage: benchmark [--radius N] [--sigma F] [--out path.csv]\n";
            return 0;
        }
    }

    std::cout << "Gaussian Blur Benchmark: CPU vs CUDA (naive) vs CUDA (shared memory)\n";
    std::cout << "Kernel radius: " << kernelRadius << ", sigma: " << sigma << "\n\n";

    gb::runBenchmarkSuite(resolutions, kernelRadius, sigma, csvOutputPath);

    return 0;
}
