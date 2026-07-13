#pragma once

#include <cstddef>
#include <vector>
#include <string>

namespace gb {

// Simple 8-bit single-channel (grayscale) image container.
// Row-major layout: data[y * width + x]
struct Image {
    int width = 0;
    int height = 0;
    std::vector<unsigned char> data;

    Image() = default;
    Image(int w, int h) : width(w), height(h), data(static_cast<size_t>(w) * h, 0) {}

    unsigned char& at(int x, int y) { return data[static_cast<size_t>(y) * width + x]; }
    unsigned char at(int x, int y) const { return data[static_cast<size_t>(y) * width + x]; }
};

// ---- I/O helpers -----------------------------------------------------
// PGM is the simplest possible format (plain-text header + raw bytes),
// which keeps this project dependency-free even without OpenCV.
Image loadPGM(const std::string& path);
void savePGM(const std::string& path, const Image& image);

// Generates a synthetic test image (random noise) for benchmarking
// when you don't want to depend on external test image files.
Image generateSyntheticImage(int width, int height, unsigned int seed = 42);

// ---- Step 1: CPU reference implementation -----------------------------
// A straightforward, unoptimized separable-or-2D Gaussian blur.
// This is the ground truth every GPU kernel must match.
Image gaussianBlurCPU(const Image& input, int kernelRadius, float sigma);

// ---- Step 3: naive CUDA kernel -----------------------------------------
// One thread per output pixel. Reads directly from global memory for
// every pixel in the convolution window (no shared memory reuse).
Image gaussianBlurCUDA_Naive(const Image& input, int kernelRadius, float sigma);

// ---- Step 4: shared-memory optimized CUDA kernel ------------------------
// Loads a tile + halo region into shared memory once per block, then
// every thread convolves from shared memory instead of global memory.
Image gaussianBlurCUDA_SharedMem(const Image& input, int kernelRadius, float sigma);

// ---- Validation ---------------------------------------------------------
// Returns the maximum absolute per-pixel difference between two images.
// Use this to confirm GPU output matches the CPU reference before you
// trust any benchmark numbers.
int maxAbsDifference(const Image& a, const Image& b);

} // namespace gb
