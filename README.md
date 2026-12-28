# Mutual Information Registration

This project implements Mutual Information (MI) based image registration using CUDA. It compares the performance of four implementations: CPU, GPU Sort-based, GPU Histogram-based (Hist), and GPU Histogram-based v2 (Hist2). It also includes a different similarity measure, normalized gradient fields computed with cuFFT (NGF-FFT), and compares it with the MI methods.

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
| GPU NGF-FFT | Cross-similarity of normalized gradient fields: mean of `(n_A · n_B)²`, expanded into 3 cross-correlations, so 6 forward FFTs and 1 inverse FFT score every shift at once |

NGF-FFT is a 2D, translation-only port of the squared mode of [MIDA-group/cross_sim_ngf](https://github.com/MIDA-group/cross_sim_ngf) (MIT). It differs from the original in one way: template gradients are taken from the full image, so the crop adds no artificial edges.

## MI vs NGF-FFT

```bash
./build/CompareMethods              # accuracy and throughput, about 1 minute
./build/CompareMethods accuracy
./build/CompareMethods throughput
```

Run it in the repo root. It uses the T1/PD brain pair `img1-2048.png` / `img2-2048.png`. Results on an RTX 3080:

### Accuracy

Share of trials (%) that recover the known shift exactly, search 25×25, 200 random patches per cell. The three MI methods return identical shifts.

| Scenario | MI, 256² | NGF-FFT, 256² | MI, 128² | NGF-FFT, 128² |
|----------|----------|---------------|----------|---------------|
| Same contrast, noise 5             | 100  | 100  | 100  | 84.5 |
| Inverted contrast, noise 5         | 100  | 100  | 100  | 83.5 |
| Non-monotonic remap, noise 5       | 100  | 100  | 100  | 100  |
| Same contrast, bias field, noise 5 | 93.5 | 89.5 | 52.5 | 54.0 |
| Same contrast, noise 25            | 49.5 | 0.5  | 7.5  | 0.0  |
| Same contrast, noise 25, smoothed  | 100  | 99.5 | 99.0 | 78.5 |
| Real T1/PD                         | 99.5 | 100  | 81.5 | 76.5 |
| Real T1/PD, bias field             | 62.5 | 100  | 16.5 | 64.5 |
| Real T1/PD, noise 15               | 56.0 | 0.5  | 16.0 | 0.0  |
| Real T1/PD, noise 15, smoothed     | 94.0 | 95.0 | 67.0 | 51.0 |

NGF-FFT needs smoothed input when the images are noisy ("smoothed" = Gaussian, σ = 2). The true offset of the real pair is unknown; it is taken from the full-resolution MI peak, which is 1 px (0.25 px after downsampling) from the NGF peak.

### Throughput

Median ms per image pair, warm, upload included.

| Size | Search | MI Sort | MI Hist | MI Hist2 | NGF-FFT | NGF vs best MI |
|------|--------|---------|---------|----------|---------|----------------|
| 256  | 15 | 1.71  | 1.19  | 0.69  | 0.046 | 15x  |
| 256  | 25 | 4.90  | 5.20  | 1.79  | 0.039 | 46x  |
| 512  | 15 | 8.87  | 5.46  | 2.20  | 0.106 | 21x  |
| 512  | 25 | 26.6  | 22.4  | 5.93  | 0.106 | 56x  |
| 1024 | 15 | 40.7  | 20.0  | 7.17  | 0.450 | 16x  |
| 1024 | 25 | 113   | 81.7  | 19.5  | 0.453 | 43x  |
| 1024 | 51 | n/a   | n/a   | 75.8  | 0.454 | 167x |
| 2048 | 15 | 172   | 61.0  | 25.9  | 1.85  | 14x  |
| 2048 | 25 | n/a   | 264   | 70.6  | 1.82  | 39x  |

NGF-FFT time does not depend on the search size. MI Hist depends on image content: 3.9 ms on the flat logo pair below, 20 ms on the brain pair (1024, search 15).

## Benchmark

To run the full benchmark suite:

```bash
python3 benchmark.py
```

### Benchmark Results

Search dimension: 15×15

| Img Size | CPU (ms) | GPU Sort (ms) | GPU Hist (ms) | GPU Hist2 (ms) | GPU NGF-FFT (ms) | Speedup Sort | Speedup Hist | Speedup Hist2 |
|----------|----------|---------------|---------------|----------------|------------------|--------------|--------------|---------------|
| 128      | 9.81     | 0.34          | 0.34          | 0.36           | 0.06             | 28.8x        | 29.2x        | 27.5x         |
| 256      | 25.52    | 1.84          | 0.39          | 0.81           | 0.08             | 13.9x        | 65.2x        | 31.7x         |
| 512      | 95.47    | 9.01          | 1.87          | 2.34           | 0.14             | 10.6x        | 50.9x        | 40.7x         |
| 1024     | 371.4    | 46.31         | 3.90          | 8.43           | 0.47             | 8.0x         | 95.2x        | 44.1x         |
