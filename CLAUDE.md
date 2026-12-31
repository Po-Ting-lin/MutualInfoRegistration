# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build

```bash
mkdir build && cd build
cmake ..
make -j$(nproc)
```

The binaries are placed at `build/MutualInfoRegistration`, `build/CompareMethods` and `build/FuseScoreMaps`. CUDA architecture is set to `sm_86` in `CMakeLists.txt` — change `CMAKE_CUDA_ARCHITECTURES` if targeting a different GPU.

## Run

```bash
./build/MutualInfoRegistration <image_size> <search_dim> [cmif_bins] [cr_bins]
# search_dim must be odd; cmif_bins (default 16) only affects Method 5, cr_bins (default 32) only Method 6
# Example:
./build/MutualInfoRegistration 1024 15
```

Images are loaded from `img1.png` and `img2.png` in the repo root (falls back to relative path).

## Benchmark

```bash
python3 benchmark.py
python3 accuracy_test.py                 # GPU methods vs their CPU references
./build/CompareMethods                   # MI vs CMIF vs CR vs NGF: known-shift accuracy and warm throughput (run in the repo root)
```

## Score map study

```bash
./build/FuseScoreMaps [imgA] [imgB] [search_rad] [cr_bins] [output_dir]   # defaults: test_img_mod1_1024.png test_img_mod2_1024.png 20 32 build/score_maps
```

Writes the CR and NGF score maps, their plain sum and the sum of both scaled to 0..1, as heat maps and CSV files.

## Architecture

The program registers two grayscale images by exhaustively searching over a `searchDim × searchDim` grid of translational shifts and selecting the shift with maximum Mutual Information (MI). Four implementations run in sequence and their results are compared. Method 4 runs the same search with a different score, normalized gradient fields. Method 5 computes MI with FFTs on quantized images. Method 6 computes the correlation ratio, in the spatial domain or with FFTs:

| Method | Class | File |
|--------|-------|------|
| CPU baseline | — | `main.cpp` (`runCPUSearch`) |
| Method 1: Sort-based GPU | `MutualInfoSortBasedRegistration` | `MutualInfoSortBasedRegistration.{h,cu}` |
| Method 2: Histogram-based GPU | `MutualInfoHistBasedRegistration` | `MutualInfoHistBasedRegistration.{h,cu}` |
| Method 3: Histogram-based GPU v2 | `MutualInfoHist2BasedRegistration` | `MutualInfoHist2BasedRegistration.{h,cu}` |
| CPU NGF reference | — | `main.cpp` (`runCPUNGFSearch`) |
| Method 4: NGF with cuFFT | `NormalizedGradientFieldFFTRegistration` | `NormalizedGradientFieldFFTRegistration.{h,cu}` |
| CPU CMIF reference | — | `main.cpp` (`runCPUCMIFSearch`) |
| Method 5: CMIF with cuFFT | `CrossMutualInformationFFTRegistration` | `CrossMutualInformationFFTRegistration.{h,cu}` |
| CPU CR reference | — | `main.cpp` (`runCPUCRSearch`) |
| Method 6: CR, spatial or cuFFT | `CorrelationRatioRegistration` | `CorrelationRatioRegistration.{h,cu}` |

### Method 1 — Sort-based (`MutualInfoSortBasedRegistration`)
- Uses 8 CUDA streams for pipelining
- Per shift: maps pixel pairs to joint intensity index (`A + B*256`), sorts with CUB DeviceRadixSort to get run-length counts, then computes entropy via a reduction kernel
- One MI value per stream dispatch; loops over all `searchDim²` shifts

### Method 2 — Histogram single-kernel (`MutualInfoHistBasedRegistration`)
- Single `makeHistogramKernel` launch computes joint histograms for **all shifts simultaneously**
- Block dimensions: 32×16; each block tiles img1 and a larger halo region of img2 into shared memory
- Inner loop over all `searchDim²` shifts per pixel using warp aggregation (`__match_any_sync` + `__popc`) to reduce atomic contention on the shared `histogramBuffer`
- Max search radius hard-coded to 12 → max `searchDim` = 25

### Method 3 — Histogram batched (`MutualInfoHist2BasedRegistration`)
- Uses 3D grid: `blockIdx.z` selects the search position; x/y cover the crop
- Block dimensions: 32×32; no shared memory tiling — uses texture fetches directly
- Each block writes to its own histogram slice in `histogramBuffer`, avoiding inter-shift atomic conflicts

### Method 4 — NGF-FFT (`NormalizedGradientFieldFFTRegistration`)
- 2D, translation-only port of https://github.com/MIDA-group/cross_sim_ngf (squared mode)
- Score = mean of `(nA · nB)²` over the crop; expands into 3 cross-correlations of the planes `nx²`, `√2·nx·ny`, `ny²`
- One batched R2C (6 planes), spectra summed over channels, one C2R; time does not depend on `searchDim`
- The FFT is unpadded: `searchDim - 1 + cropSize <= imageSize`, so no searched shift wraps around
- `epsilon` (constructor argument) defaults to the reference value 1e-5; noisy images need smoothing before registration

### Method 5 — CMIF-FFT (`CrossMutualInformationFFTRegistration`)
- 2D, translation-only version of arXiv:2106.14699 (reference code: https://github.com/MIDA-group/globalign)
- K-means on the 256-level histograms (GPU histogram, host Lloyd iterations) maps each image to `numBins` bins (default 16); this needs one stream synchronization in the middle of `compute`
- Correlation of level sets a and b = joint histogram entry (a, b) of every shift; `2 * numBins` R2C and `numBins²` C2R, batched by `numBins`; time does not depend on `searchDim`
- The mean of each level set is removed before the FFT and added back in `cmifExtractJointCountsKernel`. Without it, single precision error reaches 0.5 counts at 2048² and rounding is no longer exact
- Score is the full MI `H(A) + H(B) − H(A, B)` in bits; Methods 1 to 3 maximize `−H(A, B)` in nats and ignore `H(B)`, so their best shift can differ
- GPU memory is about 0.9 GB at 1536² with 16 bins

### Method 6 — CR (`CorrelationRatioRegistration`)
- Score = `Var(E[B | bin of A]) / Var(B)` in [0, 1] (Roche et al. 1998); same as `1 − D(p, w)` of Matching by Tone Mapping (Hel-Or et al. 2014, Algorithm 1)
- Only the template is quantized (k-means, default 32 bins). Quantizing B instead fails when B is a non-monotonic function of A
- `crQuantizeTemplateKernel` runs the k-means on the GPU and gives the same result as `quantizeKMeans` of Method 5, which the CPU reference uses; change both together. The only device to host copy and stream synchronization in `compute` is the score map at the end
- Needs the sum of B per template bin and shift; bin counts do not depend on the shift because the template never leaves B. `CorrelationRatioBackend::Auto` picks the backend from constants measured on an RTX 3080 (`CR_SPATIAL_*`); both give the same score
- Spatial backend (`crBinSumsKernel`): block = 64×32 template tile × a group of shifts; one thread owns 3 neighbouring dx and its accumulators in shared memory, so no atomics in the pixel loop. The 3 sums are 21-bit lanes of one 64-bit integer; a tile must stay below 2²¹ / 255 = 8224 pixels. Exact, 4 MB at 1024², time grows with `searchDim²`; not available above roughly 150 bins (shared memory)
- FFT backend: `numBins + 1` R2C, then the inverse split into C2C columns and C2R of only the first `searchDim` rows; `d_crossSpectra` reuses the memory of `d_planes`. The mean of B is removed first for single precision accuracy. Windows with almost no variance (`CR_FLAT_WINDOW`) score 0
- The variance of B in every window is computed with integers from region sums (`crRegionSumsKernel`) in both backends
- Assumes B is a function of A, so it is weaker than MI on the T1/PD pair, above all with a bias field

### MI Computation (post-histogram, both Hist methods)
After building joint histograms, a `computeEntropyKernel` converts counts to `−p·log(p)` terms per shift, CUB `DeviceReduce::Sum` collapses each histogram to a scalar entropy, and `cub::DeviceReduce::ArgMax` finds the best shift.

### Correctness check
`printComparison` verifies Methods 2 and 3 match Method 1's result within `1e-3` MI tolerance and exact shift agreement. `printScoreMapComparison` checks the whole score maps of Methods 4 to 6 against their CPU searches (`1e-4`).

### Key constants and limits
- `numBins = 256` (8-bit images, hardcoded)
- Method 2 `MAX_SEARCH_RAD = 12` → shared memory sized for up to 25×25 search
- Method 3 has no such static limit but uses more global atomics
- GPU memory for histogram buffer: `searchDim² × 256² × 4 bytes` (e.g. 25²×65536×4 ≈ 164 MB for searchDim=25)
