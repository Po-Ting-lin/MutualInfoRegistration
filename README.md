# Mutual Information Registration

This project implements Mutual Information (MI) based image registration using CUDA. It compares the performance of four implementations: CPU, GPU Sort-based, GPU Histogram-based (Hist), and GPU Histogram-based v2 (Hist2).

## Build Instructions

```bash
mkdir build && cd build
cmake ..
make -j$(nproc)
```

## Run

```bash
./build/MutualInfoRegistration <image_size> <search_dim>
# search_dim must be odd
```

Example:
```bash
./build/MutualInfoRegistration 1024 15
```

Images are loaded from `img1.png` and `img2.png` in the repo root.

## Methods

| Method | Description |
|--------|-------------|
| CPU | Exhaustive search over all shifts on CPU |
| GPU Sort | Batched: maps all shifts' pixel pairs in one kernel, sorts all segments simultaneously with CUB `DeviceSegmentedRadixSort`, computes entropy per segment with a 256-thread parallel scan + merge reduction |
| GPU Hist | Single kernel computes joint histograms for all shifts simultaneously using shared memory tiling and warp aggregation (`__match_any_sync` + `__popc`); limited to `searchDim` ≤ 25 |
| GPU Hist2 | 3D grid (z = shift index) writes to per-shift histogram slices, avoiding inter-shift atomic conflicts; no search radius limit |

## Benchmark

To run the full benchmark suite:

```bash
python3 benchmark.py
```

### Benchmark Results

Search dimension: 15×15

| Img Size | CPU (ms) | GPU Sort (ms) | GPU Hist (ms) | GPU Hist2 (ms) | Speedup Sort | Speedup Hist | Speedup Hist2 |
|----------|----------|---------------|---------------|----------------|--------------|--------------|---------------|
| 128      | 32.41    | 0.34          | 0.35          | 0.34           | 95.6x        | 93.7x        | 95.3x         |
| 256      | 58.43    | 1.74          | 0.43          | 0.81           | 33.6x        | 136.8x       | 72.5x         |
| 512      | 150.0    | 9.05          | 1.87          | 2.33           | 16.6x        | 80.1x        | 64.5x         |
| 1024     | 494.3    | 41.36         | 3.87          | 8.48           | 12.0x        | 127.8x       | 58.3x         |
