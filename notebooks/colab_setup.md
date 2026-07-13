# Running this project on Google Colab (free T4 GPU)

1. Runtime -> Change runtime type -> Hardware accelerator -> **T4 GPU**.
2. Verify the GPU and CUDA toolkit are visible:
   ```bash
   !nvidia-smi
   !nvcc --version
   ```
3. Clone your repo:
   ```bash
   !git clone https://github.com/<your-username>/gpu-gaussian-blur-benchmark.git
   %cd gpu-gaussian-blur-benchmark
   ```
4. Configure and build:
   ```bash
   !cmake -B build -DCMAKE_CUDA_ARCHITECTURES=75
   !cmake --build build -j
   ```
5. Run the benchmark:
   ```bash
   !./build/benchmark --radius 5 --sigma 2.0 --out results/benchmark_results.csv
   ```
6. Plot results:
   ```bash
   !pip install matplotlib
   !python scripts/plot_results.py results/benchmark_results.csv
   ```
7. Commit results back:
   ```bash
   !git add results/
   !git commit -m "Add Colab T4 benchmark results"
   !git push
   ```

Once the naive + shared-memory kernels are implemented and validated here,
migrate to an AWS `g4dn.xlarge` instance for a clean, dedicated-GPU run
(Colab's T4 is shared/best-effort, so its numbers are noisier).
