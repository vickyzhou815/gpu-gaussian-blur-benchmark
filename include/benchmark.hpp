#pragma once

#include <vector>
#include <string>

namespace gb {

// Runs CPU vs GPU (naive + shared-memory) benchmarks across the given
// list of square image resolutions, validates GPU output against the
// CPU reference, and writes a CSV with timings, speedups, and max
// pixel differences.
void runBenchmarkSuite(const std::vector<int>& resolutions,
                        int kernelRadius, float sigma,
                        const std::string& csvOutputPath);

} // namespace gb
