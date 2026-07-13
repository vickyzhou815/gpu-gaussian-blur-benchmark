#include "gaussian_blur.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace gb {

// -------------------------------------------------------------------------
// Helper: build a normalized 1D or 2D Gaussian kernel on the host, to be
// copied to device memory (or __constant__ memory - worth trying later).
// -------------------------------------------------------------------------
static std::vector<float> buildGaussianKernel2D(int radius, float sigma) {
    const int kSize = 2 * radius + 1;
    std::vector<float> kernel(static_cast<size_t>(kSize) * kSize);
    float sum = 0.0f;
    for (int ky = -radius; ky <= radius; ++ky) {
        for (int kx = -radius; kx <= radius; ++kx) {
            float value = std::exp(-(kx * kx + ky * ky) / (2.0f * sigma * sigma));
            kernel[(ky + radius) * kSize + (kx + radius)] = value;
            sum += value;
        }
    }
    for (auto& v : kernel) v /= sum;
    return kernel;
}

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err = (call);                                               \
        if (err != cudaSuccess) {                                               \
            throw std::runtime_error(std::string("CUDA error: ") +              \
                                      cudaGetErrorString(err));                  \
        }                                                                        \
    } while (0)

// =========================================================================
// STEP 3: Naive kernel - one thread per pixel, all reads from global memory
// =========================================================================
//
// TODO (this is where we start):
//   1. Each thread computes its own (x, y) from blockIdx/blockDim/threadIdx.
//   2. Guard against out-of-bounds threads (image dims may not divide
//      evenly by block size).
//   3. Loop over the kernel window, clamp-to-edge for boundary pixels,
//      accumulate weighted sum directly from `input` (global memory).
//   4. Write the clamped result to `output`.
//
// __global__ void gaussianBlurNaiveKernel(
//     const unsigned char* input, unsigned char* output,
//     int width, int height,
//     const float* kernelWeights, int radius)
// {
//     // TODO: implement
// }

Image gaussianBlurCUDA_Naive(const Image& input, int kernelRadius, float sigma) {
    (void)input; (void)kernelRadius; (void)sigma;
    throw std::runtime_error(
        "gaussianBlurCUDA_Naive: not implemented yet - this is Step 3. "
        "See the TODO block above gaussianBlurNaiveKernel().");

    // Expected structure once implemented:
    //   1. auto kernel = buildGaussianKernel2D(kernelRadius, sigma);
    //   2. cudaMalloc device buffers for input, output, kernel weights
    //   3. cudaMemcpy input + kernel to device
    //   4. dim3 block(16, 16); dim3 grid(ceil(w/16), ceil(h/16));
    //   5. gaussianBlurNaiveKernel<<<grid, block>>>(...);
    //   6. cudaMemcpy result back to host
    //   7. cudaFree everything
}

// =========================================================================
// STEP 4: Shared-memory optimized kernel
// =========================================================================
//
// TODO (this is Step 4 - do this after the naive kernel works and is
// validated against the CPU reference):
//   1. Each block loads a (blockDim + 2*radius) x (blockDim + 2*radius)
//      tile - the output tile plus a "halo" of radius pixels on each
//      side - into a __shared__ buffer.
//   2. Some threads will need to load more than one element each, since
//      the tile-plus-halo is larger than the block itself.
//   3. __syncthreads() after loading, before any thread reads shared
//      memory for its own convolution.
//   4. Each thread then convolves using ONLY the shared memory tile,
//      not global memory.
//
// __global__ void gaussianBlurSharedMemKernel(
//     const unsigned char* input, unsigned char* output,
//     int width, int height,
//     const float* kernelWeights, int radius)
// {
//     extern __shared__ unsigned char tile[];
//     // TODO: implement tile loading with halo, then convolution
// }

Image gaussianBlurCUDA_SharedMem(const Image& input, int kernelRadius, float sigma) {
    (void)input; (void)kernelRadius; (void)sigma;
    throw std::runtime_error(
        "gaussianBlurCUDA_SharedMem: not implemented yet - this is Step 4. "
        "Implement gaussianBlurCUDA_Naive first and validate it, then come back here.");
}

} // namespace gb
