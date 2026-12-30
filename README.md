# Mutual Information Registration

This project implements Mutual Information (MI) based image registration using CUDA. It compares the performance of four implementations: CPU, GPU Sort-based, GPU Histogram-based (Hist), and GPU Histogram-based v2 (Hist2). It also includes MI computed in the frequency domain with cuFFT (CMIF-FFT) and two different similarity measures, the correlation ratio (CR) and normalized gradient fields (NGF-FFT), and compares them with the other methods.

## Build Instructions

```bash
mkdir build && cd build
cmake ..
make -j$(nproc)
```

## Run

```bash
./build/MutualInfoRegistration <image_size> <search_dim> [cmif_bins] [cr_bins]
# search_dim must be odd; cmif_bins (default 16) only affects CMIF-FFT, cr_bins (default 32) only CR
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
| GPU CMIF-FFT | Cross-mutual information function: images are quantized to K gray level clusters (k-means, default K = 16) and split into K binary level sets; the correlation of level sets a and b is the joint histogram entry (a, b) of every shift at once. 2K forward and K² inverse FFTs |
| GPU CR | Correlation ratio: the share of the variance of B that is explained by the gray level bin of A. Only the template is quantized (k-means, default K = 32). It needs the sum of B over every bin and shift, and picks the faster of two ways to get it: exact integer sums in the spatial domain (small search) or one correlation per bin with cuFFT (large search) |

NGF-FFT is a 2D, translation-only port of the squared mode of [MIDA-group/cross_sim_ngf](https://github.com/MIDA-group/cross_sim_ngf) (MIT). It differs from the original in one way: template gradients are taken from the full image, so the crop adds no artificial edges.

CMIF-FFT follows Öfverstedt et al., [Fast computation of mutual information in the frequency domain with applications to global multimodal image alignment](https://arxiv.org/abs/2106.14699) (reference code: [MIDA-group/globalign](https://github.com/MIDA-group/globalign), MIT). It covers 2D translation with a template that stays inside the search image; rotation, masks, partial overlap and normalized MI are not ported. Its score is the full `H(A) + H(B) − H(A, B)` in bits, while the other MI methods maximize `−H(A, B)` in nats, so the values are not comparable and the best shift can differ.

CR uses the correlation ratio of Roche et al., [The correlation ratio as a new similarity measure for multimodal image registration](https://doi.org/10.1007/BFb0056301) (1998). Computing it for every translation with one correlation per template bin is the pattern-to-window case of Hel-Or et al., [Matching by Tone Mapping](https://faculty.runi.ac.il/toky/Homepage/Research/Publications/journal/MTM-pami-submitted.pdf) (TPAMI 2014), who show that their distance equals 1 − CR; they use sparse spatial convolutions on the CPU. The measure is based on variance instead of entropy and assumes that B is a function of A. It is not symmetric: the first image is the one that is quantized.

The two backends of CR compute the same score. With 32 bins the spatial one is used up to a search size of 49, except for images so small (128²) that the FFT is faster anyway:

- **Spatial**: each thread sums B over the bins of one 64×32 template tile for 3 neighbouring shifts, packed into one 64-bit integer, without atomics in the pixel loop. The sums are exact; the score map equals a brute-force evaluation up to float rounding.
- **FFT**: K + 1 forward transforms, then the inverse only for the rows of the searched shifts. The largest difference to brute force was 1e-6.

## MI vs CMIF-FFT vs CR vs NGF-FFT

```bash
./build/CompareMethods              # accuracy and throughput, about 1 minute
./build/CompareMethods accuracy
./build/CompareMethods throughput
```

Run it in the repo root. It uses the T1/PD brain pair `img1-2048.png` / `img2-2048.png`, CMIF-FFT with 16 bins and CR with 32 bins. Results on an RTX 3080:

### Accuracy

Share of trials (%) that recover the known shift exactly, search 25×25, 200 random patches per cell. "MI" stands for MI Sort, MI Hist and MI Hist2, which return identical shifts.

| Scenario | MI, 256² | CMIF, 256² | CR, 256² | NGF, 256² | MI, 128² | CMIF, 128² | CR, 128² | NGF, 128² |
|----------|----------|------------|----------|-----------|----------|------------|----------|-----------|
| Same contrast, noise 5             | 100  | 100  | 100  | 100  | 100  | 100  | 100  | 84.5 |
| Inverted contrast, noise 5         | 100  | 100  | 100  | 100  | 100  | 100  | 100  | 83.5 |
| Non-monotonic remap, noise 5       | 100  | 100  | 100  | 100  | 100  | 100  | 100  | 100  |
| Same contrast, bias field, noise 5 | 93.5 | 99.0 | 87.0 | 89.5 | 52.5 | 75.0 | 49.0 | 54.0 |
| Same contrast, noise 25            | 49.5 | 85.0 | 83.0 | 0.5  | 7.5  | 43.0 | 49.5 | 0.0  |
| Same contrast, noise 25, smoothed  | 100  | 100  | 100  | 99.5 | 99.0 | 99.0 | 99.5 | 78.5 |
| Real T1/PD                         | 99.5 | 98.5 | 91.5 | 100  | 81.5 | 82.0 | 59.0 | 76.5 |
| Real T1/PD, bias field             | 62.5 | 47.5 | 34.5 | 100  | 16.5 | 24.0 | 10.5 | 64.5 |
| Real T1/PD, noise 15               | 56.0 | 72.5 | 34.0 | 0.5  | 16.0 | 26.5 | 22.0 | 0.0  |
| Real T1/PD, noise 15, smoothed     | 94.0 | 82.0 | 50.5 | 95.0 | 67.0 | 58.0 | 50.0 | 51.0 |

NGF-FFT needs smoothed input when the images are noisy ("smoothed" = Gaussian, σ = 2). The true offset of the real pair is unknown; it is taken from the full-resolution MI peak, which is 1 px (0.25 px after downsampling) from the NGF peak.

CMIF-FFT differs from the other MI methods in two ways, which were tested separately:

- **16 bins instead of 256** gives the gain on noisy images. It is too coarse for some clean or smoothed 256² cases: with 32 bins, "Real T1/PD, bias field" rises from 49% to 61% and "Real T1/PD, noise 15, smoothed" from 78% to 85% (100 trials).
- **The marginal entropy of the search window**, which the other methods leave out, gives more matches within 1 px under a bias field, but costs up to 9 points of exact matches on the smoothed real pair.

CR is on par with CMIF-FFT when both images show the same tissue contrast, remapped or noisy; a bias field costs it more. On the real T1/PD pair, where one T1 level can map to several PD levels, it is less accurate than MI. Most misses are 1 px, but with a bias field and a large search range (768² ±90, 1536² ±120) single trials were off by more than 180 px, while CMIF-FFT stayed within 6 px. More bins help on the clean real pair (256², exact: 78% with 16 bins, 91.5% with 32, 95% with 64) and make little difference on noisy images.

### Throughput

Median ms per image pair, warm, upload included. "Best MI" includes CMIF-FFT. More sizes, small search ranges, GPU memory and the effect of image content are in [docs/throughput.md](docs/throughput.md) (Traditional Chinese).

| Size | Search | MI Sort | MI Hist | MI Hist2 | CMIF-FFT | CR | NGF-FFT | CR vs best MI | NGF vs best MI |
|------|--------|---------|---------|----------|----------|----|---------|---------------|----------------|
| 256  | 15 | 1.72  | 1.19  | 0.691 | 0.858 | 0.174 | 0.047 | 4.0x | 15x |
| 256  | 25 | 4.90  | 5.21  | 1.79  | 0.856 | 0.177 | 0.040 | 4.8x | 21x |
| 512  | 15 | 8.86  | 5.45  | 2.20  | 3.17  | 0.201 | 0.111 | 11.0x | 20x |
| 512  | 25 | 26.7  | 22.4  | 5.93  | 3.17  | 0.298 | 0.112 | 10.6x | 28x |
| 1024 | 15 | 40.5  | 20.0  | 7.17  | 11.7  | 0.527 | 0.450 | 13.6x | 16x |
| 1024 | 25 | 113   | 82.0  | 19.5  | 11.7  | 0.921 | 0.451 | 12.7x | 26x |
| 1024 | 51 | n/a   | n/a   | 75.9  | 11.7  | 2.28  | 0.452 | 5.1x | 26x |
| 2048 | 15 | 172   | 60.8  | 25.9  | 50.0  | 1.76  | 1.83  | 14.7x | 14x |
| 2048 | 25 | n/a   | 264   | 70.8  | 49.6  | 3.52  | 1.83  | 14.1x | 27x |
| 2048 | 51 | n/a   | n/a   | 288   | 49.7  | 10.0  | 1.84  | 5.0x | 27x |

The time of NGF-FFT and CMIF-FFT does not depend on the search size. CMIF-FFT overtakes MI Hist2 between search sizes 15 and 25. It grows with the square of the number of bins: 1024² takes 12 ms with 16 bins and 44 ms with 32. CR grows with the search size up to 49 and is constant above; it needs 4 MB of GPU memory at 1024² with the spatial backend and 0.3 GB with the FFT. At 1536² it takes 6.8 ms for ±90 px and 7.1 ms for ±120 px (1 GB). MI Hist depends on image content: 3.9 ms on the flat logo pair below, 20 ms on the brain pair (1024, search 15).

## Benchmark

To run the full benchmark suite:

```bash
python3 benchmark.py
```

### Benchmark Results

Search dimension: 15×15

| Img Size | CPU (ms) | GPU Sort (ms) | GPU Hist (ms) | GPU Hist2 (ms) | GPU NGF-FFT (ms) | GPU CMIF-FFT (ms) | GPU CR (ms) | Speedup Sort | Speedup Hist | Speedup Hist2 |
|----------|----------|---------------|---------------|----------------|------------------|-------------------|-------------|--------------|--------------|---------------|
| 128      | 10.03    | 0.32 | 0.32 | 0.34 | 0.21 | 0.50 | 0.17 | 31.1x | 31.1x | 29.2x |
| 256      | 26.11    | 1.72 | 0.39 | 0.81 | 0.07 | 0.93 | 0.22 | 15.2x | 66.8x | 32.4x |
| 512      | 97.56    | 8.99 | 1.88 | 2.34 | 0.14 | 3.25 | 0.28 | 10.9x | 52.0x | 41.6x |
| 1024     | 371.14   | 46.30 | 3.89 | 8.42 | 0.48 | 11.91 | 0.61 | 8.0x | 95.4x | 44.1x |
