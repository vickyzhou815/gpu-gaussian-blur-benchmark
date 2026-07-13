# GPU-Accelerated Gaussian Blur Benchmark

A from-scratch CUDA implementation of Gaussian blur, benchmarked against a
CPU reference implementation across image resolutions from 512x512 to 4K.
Built to explore GPU memory hierarchy (global vs. shared memory) and its
impact on performance.

## Status

- [x] Project scaffold, build system, CPU reference implementation
- [ ] Naive CUDA kernel (global memory) - validated against CPU reference
- [ ] Shared-memory optimized CUDA kernel - validated against CPU reference
- [ ] Full benchmark suite run on Colab T4
- [ ] Benchmark suite run on AWS g4dn.xlarge
- [ ] Results + plots committed, README updated with findings

## Project Structure

```
gpu-gaussian-blur-benchmark/
├── CMakeLists.txt
├── include/
│   ├── gaussian_blur.hpp   # Image type + all function signatures
│   └── benchmark.hpp
├── src/
│   ├── cpu_reference.cpp  # CPU baseline + PGM I/O (implemented)
│   ├── cuda_kernels.cu    # Naive + shared-mem kernels (TODO)
│   ├── benchmark.cpp      # Timing harness, CSV output
│   └── main.cpp           # CLI entry point
├── scripts/
│   └── plot_results.py    # Generates speedup/latency plots from CSV
├── notebooks/
│   └── colab_setup.md     # Step-by-step Colab T4 setup
└── results/                # Benchmark CSVs + plots land here
```

## Building

Requires a CUDA-capable GPU, the CUDA toolkit, and CMake >= 3.18.

```bash
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=75   # 75 = T4 (Colab / g4dn.xlarge)
cmake --build build -j
./build/benchmark --radius 5 --sigma 2.0 --out results/benchmark_results.csv
python scripts/plot_results.py results/benchmark_results.csv
```

No local GPU? See `notebooks/colab_setup.md` for running this on Google
Colab's free T4 instance.

## Approach

1. **CPU reference** - straightforward 2D convolution with a normalized
   Gaussian kernel and clamp-to-edge boundary handling. This is the ground
   truth every GPU kernel is validated against.
2. **Naive CUDA kernel** - one thread per output pixel, reading directly
   from global memory for every tap in the convolution window.
3. **Shared-memory kernel** - each thread block cooperatively loads a tile
   plus a halo region into shared memory once, then every thread convolves
   from shared memory instead of re-fetching from global memory repeatedly.
4. **Benchmarking** - latency and throughput measured across 512x512,
   1024x1024, 2048x2048, and 4096x4096 (4K) images, comparing CPU, naive
   GPU, and shared-memory GPU implementations. GPU output is validated
   pixel-for-pixel against the CPU reference before any speedup numbers
   are trusted.

## Results

_(To be filled in once the benchmark suite has been run - see `results/`.)_

## What I'd optimize next

_(To be filled in - e.g. separable convolution, `__constant__` memory for
kernel weights, half-precision, CUDA streams for overlapping transfer and
compute.)_
