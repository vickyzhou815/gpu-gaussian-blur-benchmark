#!/usr/bin/env python3
"""
Plots benchmark results produced by the C++ benchmark binary.

Usage:
    python plot_results.py results/benchmark_results.csv
"""
import sys
import csv
import matplotlib.pyplot as plt


def load_csv(path):
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def to_float(value):
    try:
        v = float(value)
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def main():
    if len(sys.argv) != 2:
        print("Usage: python plot_results.py <results.csv>")
        sys.exit(1)

    rows = load_csv(sys.argv[1])
    resolutions = [int(r["resolution"]) for r in rows]
    cpu_ms = [to_float(r["cpu_ms"]) for r in rows]
    naive_ms = [to_float(r["gpu_naive_ms"]) for r in rows]
    shared_ms = [to_float(r["gpu_shared_ms"]) for r in rows]
    speedup_naive = [to_float(r["speedup_naive"]) for r in rows]
    speedup_shared = [to_float(r["speedup_shared"]) for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(resolutions, cpu_ms, marker="o", label="CPU")
    axes[0].plot(resolutions, naive_ms, marker="o", label="GPU (naive)")
    axes[0].plot(resolutions, shared_ms, marker="o", label="GPU (shared mem)")
    axes[0].set_xlabel("Image resolution (NxN)")
    axes[0].set_ylabel("Execution time (ms, log scale)")
    axes[0].set_yscale("log")
    axes[0].set_title("Execution time vs resolution")
    axes[0].legend()
    axes[0].grid(True, which="both", alpha=0.3)

    axes[1].plot(resolutions, speedup_naive, marker="o", label="Naive speedup")
    axes[1].plot(resolutions, speedup_shared, marker="o", label="Shared-mem speedup")
    axes[1].set_xlabel("Image resolution (NxN)")
    axes[1].set_ylabel("Speedup vs CPU (x)")
    axes[1].set_title("GPU speedup vs resolution")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = sys.argv[1].replace(".csv", "_plot.png")
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot to {out_path}")


if __name__ == "__main__":
    main()
