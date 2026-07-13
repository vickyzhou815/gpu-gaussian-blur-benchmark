#include "gaussian_blur.hpp"

#include <cmath>
#include <fstream>
#include <stdexcept>
#include <random>
#include <algorithm>

namespace gb {

// ---------------------------------------------------------------------
// PGM I/O (plain "P5" binary grayscale format - no external deps needed)
// ---------------------------------------------------------------------
Image loadPGM(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Could not open PGM file: " + path);

    std::string magic;
    file >> magic;
    if (magic != "P5") throw std::runtime_error("Unsupported PGM format (expected P5): " + path);

    int width, height, maxVal;
    file >> width >> height >> maxVal;
    file.get(); // consume the single whitespace char after maxVal

    Image img(width, height);
    file.read(reinterpret_cast<char*>(img.data.data()), img.data.size());
    if (!file) throw std::runtime_error("Unexpected EOF reading PGM data: " + path);

    return img;
}

void savePGM(const std::string& path, const Image& image) {
    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Could not open PGM file for writing: " + path);

    file << "P5\n" << image.width << " " << image.height << "\n255\n";
    file.write(reinterpret_cast<const char*>(image.data.data()), image.data.size());
}

Image generateSyntheticImage(int width, int height, unsigned int seed) {
    Image img(width, height);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> dist(0, 255);

    // Random noise plus a few soft gradients/shapes so the blur has
    // visible structure to smooth out (pure noise blurs less interestingly).
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int gradient = static_cast<int>(255.0 * (0.5 + 0.5 * std::sin(x * 0.02) * std::cos(y * 0.02)));
            int noise = dist(rng) / 4; // dampen noise so gradient structure survives
            img.at(x, y) = static_cast<unsigned char>(std::clamp(gradient + noise - 32, 0, 255));
        }
    }
    return img;
}

// ---------------------------------------------------------------------
// CPU reference Gaussian blur
// ---------------------------------------------------------------------
// This is intentionally the "obvious" 2D convolution, not the separable
// (two 1D passes) optimization. Keeping it naive on purpose: it's the
// ground truth, and its simplicity makes it easy to trust.
Image gaussianBlurCPU(const Image& input, int kernelRadius, float sigma) {
    const int kSize = 2 * kernelRadius + 1;

    // Build the 2D Gaussian kernel
    std::vector<float> kernel(static_cast<size_t>(kSize) * kSize);
    float sum = 0.0f;
    for (int ky = -kernelRadius; ky <= kernelRadius; ++ky) {
        for (int kx = -kernelRadius; kx <= kernelRadius; ++kx) {
            float value = std::exp(-(kx * kx + ky * ky) / (2.0f * sigma * sigma));
            kernel[(ky + kernelRadius) * kSize + (kx + kernelRadius)] = value;
            sum += value;
        }
    }
    for (auto& v : kernel) v /= sum; // normalize so brightness is preserved

    Image output(input.width, input.height);

    for (int y = 0; y < input.height; ++y) {
        for (int x = 0; x < input.width; ++x) {
            float acc = 0.0f;
            for (int ky = -kernelRadius; ky <= kernelRadius; ++ky) {
                for (int kx = -kernelRadius; kx <= kernelRadius; ++kx) {
                    // Clamp-to-edge boundary handling
                    int sx = std::clamp(x + kx, 0, input.width - 1);
                    int sy = std::clamp(y + ky, 0, input.height - 1);
                    float w = kernel[(ky + kernelRadius) * kSize + (kx + kernelRadius)];
                    acc += w * static_cast<float>(input.at(sx, sy));
                }
            }
            output.at(x, y) = static_cast<unsigned char>(std::clamp(acc, 0.0f, 255.0f));
        }
    }
    return output;
}

int maxAbsDifference(const Image& a, const Image& b) {
    if (a.width != b.width || a.height != b.height) {
        throw std::runtime_error("maxAbsDifference: image dimensions do not match");
    }
    int maxDiff = 0;
    for (size_t i = 0; i < a.data.size(); ++i) {
        int diff = std::abs(static_cast<int>(a.data[i]) - static_cast<int>(b.data[i]));
        maxDiff = std::max(maxDiff, diff);
    }
    return maxDiff;
}

} // namespace gb
