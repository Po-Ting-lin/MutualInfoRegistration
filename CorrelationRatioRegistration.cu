#include "CorrelationRatioRegistration.h"
#include "cudaHelper.h"
#include <cub/cub.cuh>
#include <algorithm>
#include <climits>
#include <stdexcept>

#define CR_BLOCK_DIM_X 32
#define CR_BLOCK_DIM_Y 8
#define CR_BLOCK_SIZE 256
#define GRAY_LEVELS 256

// Spatial backend: template tile of one block, and shifts per thread
#define CR_TILE_W 64
#define CR_TILE_H 32
#define CR_LANES 3
#define CR_LANE_BITS 21
#define CR_MAX_SHARED_BYTES (48 * 1024)

// Choice of the backend, measured on an RTX 3080. The FFT time grows with pixels * (2 * numBins + 1), the spatial time with
// pixels * searchDim^2. Above 32 bins the spatial blocks get smaller and slower, which cancels the gain on the FFT.
#define CR_SPATIAL_MAX_SHIFTS_PER_FFT 37
#define CR_SPATIAL_MIN_FFT_WORK 2500000

// FFT backend: windows of B with less than this share of the variance of the whole image count as flat (score 0).
// Below it, single precision FFT noise would dominate the ratio.
#define CR_FLAT_WINDOW 1e-5

// ---------------------------------------------------------------------------
// Kernel 1: crQuantizeTemplateKernel
// Lloyd's k-means on the histogram of the template, same result as CrossMutualInformationFFTRegistration::quantizeKMeans.
// The centers stay sorted, so every bin is a range of gray levels, and prefix sums give its count and mean in O(1).
// One thread per bin; the prefix sums need one thread per gray level.
// block(GRAY_LEVELS)
// grid(1)
// ---------------------------------------------------------------------------
__global__ void crQuantizeTemplateKernel(const unsigned int* __restrict__ d_histogram, GrayQuantizer* __restrict__ d_quantizer, int numBins) {
    __shared__ unsigned int countsBelow[GRAY_LEVELS + 1];     // pixels below each gray level
    __shared__ unsigned long long sumsBelow[GRAY_LEVELS + 1]; // sum of their gray levels
    __shared__ double centers[GRAY_LEVELS];
    __shared__ int firstLevels[GRAY_LEVELS + 1]; // bin c holds the levels firstLevels[c] to firstLevels[c + 1] - 1
    __shared__ int minLevel;
    __shared__ int maxLevel;
    const int t = threadIdx.x;
    const bool isBin = t < numBins;

    if (t == 0) {
        countsBelow[0] = 0;
        sumsBelow[0] = 0;
        firstLevels[0] = 0;
        firstLevels[numBins] = GRAY_LEVELS;
        minLevel = GRAY_LEVELS - 1;
        maxLevel = 0;
    }
    __syncthreads();

    unsigned int count = d_histogram[t];
    unsigned long long sum = (unsigned long long)count * t;
    if (count > 0) {
        atomicMin(&minLevel, t);
        atomicMax(&maxLevel, t);
    }
    for (int offset = 1; offset < GRAY_LEVELS; offset *= 2) {
        countsBelow[t + 1] = count;
        sumsBelow[t + 1] = sum;
        __syncthreads();
        if (t >= offset) {
            count += countsBelow[t + 1 - offset];
            sum += sumsBelow[t + 1 - offset];
        }
        __syncthreads();
    }
    countsBelow[t + 1] = count;
    sumsBelow[t + 1] = sum;

    // Start with evenly spaced centers over the occupied range
    if (isBin) centers[t] = minLevel + (t + 0.5) * (maxLevel - minLevel) / numBins;
    __syncthreads();

    const int maxIterations = 100;
    int end = GRAY_LEVELS;
    int binCount = 0;
    for (int iter = 0; iter < maxIterations; ++iter) {
        // The next bin starts at the first level that is strictly closer to its center
        bool changed = iter == 0;
        if (t + 1 < numBins) {
            int nextStart = (int)floor(0.5 * (centers[t] + centers[t + 1]));
            if (!(fabs(nextStart - centers[t + 1]) < fabs(nextStart - centers[t]))) ++nextStart;
            // Equal centers (template with a single gray level): the next bin never gets closer
            if (!(centers[t] < centers[t + 1])) nextStart = GRAY_LEVELS;
            changed |= nextStart != end;
            end = nextStart;
            firstLevels[t + 1] = nextStart;
        }
        const bool anyChanged = __syncthreads_or(changed);

        if (isBin) binCount = countsBelow[end] - countsBelow[firstLevels[t]];
        if (!anyChanged) break;
        if (binCount > 0) centers[t] = (double)(sumsBelow[end] - sumsBelow[firstLevels[t]]) / binCount;
        __syncthreads();
    }

    d_quantizer->binCounts[t] = binCount;
    if (!isBin) return;
    for (int level = firstLevels[t]; level < end; ++level) d_quantizer->lut[level] = (uchar)t;
}

// ---------------------------------------------------------------------------
// Kernel 2: crImageStatisticsKernel
// Mean of B, and the sum of squared deviations below which a window counts as flat, from the histogram of B.
// block(GRAY_LEVELS)
// grid(1)
// ---------------------------------------------------------------------------
__global__ void crImageStatisticsKernel(const unsigned int* __restrict__ d_histogram, double* __restrict__ d_statsB, double numPixels, double numWindowPixels) {
    __shared__ unsigned long long sums[2];
    const unsigned long long level = threadIdx.x;
    if (level == 0) sums[0] = sums[1] = 0;
    __syncthreads();
    atomicAdd(&sums[0], level * d_histogram[level]);
    atomicAdd(&sums[1], level * level * d_histogram[level]);
    __syncthreads();
    if (level != 0) return;

    const double mean = (double)sums[0] / numPixels;
    d_statsB[0] = mean;
    d_statsB[1] = CR_FLAT_WINDOW * ((double)sums[1] / numPixels - mean * mean) * numWindowPixels;
}

// ---------------------------------------------------------------------------
// Window statistics of B, exact (integers), used by both backends.
// Along x, pixels fall into 2 * searchDim - 1 regions: the first searchDim - 1 columns, the columns that every window
// contains (one region), and the last searchDim - 1 columns. The same holds along y.
// The window of shift d is the union of the regions d to d + searchDim - 1.
// When the template is smaller than searchDim, no column is common to all windows. Then every column is a region of
// its own, and a window has as many regions as the template has columns.
// ---------------------------------------------------------------------------

__device__ __forceinline__ int regionIndex(int x, int searchDim, int cropLength) {
    if (x < searchDim - 1 || cropLength < searchDim) return x;
    return x < cropLength ? searchDim - 1 : x - cropLength + searchDim;
}

// ---------------------------------------------------------------------------
// Kernel 3: crRegionSumsKernel
// Sums of B and B^2 per region.
// block(CR_BLOCK_DIM_X, CR_BLOCK_DIM_Y)
// grid(iDivUp(usedW, CR_BLOCK_DIM_X), iDivUp(usedH, CR_BLOCK_DIM_Y)), used = searchDim - 1 + crop
// ---------------------------------------------------------------------------
__global__ void crRegionSumsKernel(const uchar* __restrict__ d_imgB, unsigned long long* __restrict__ d_regionSums, int fullW, int cropW, int cropH, int searchDim) {
    __shared__ unsigned int coreSums[2];
    if (threadIdx.x == 0 && threadIdx.y == 0) coreSums[0] = coreSums[1] = 0;
    __syncthreads();

    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int regionsW = searchDim - 1 + min(searchDim, cropW);
    if (x < searchDim - 1 + cropW && y < searchDim - 1 + cropH) {
        const unsigned int b = d_imgB[y * fullW + x];
        const int rx = regionIndex(x, searchDim, cropW);
        const int ry = regionIndex(y, searchDim, cropH);
        if (rx == searchDim - 1 && ry == searchDim - 1) {
            atomicAdd(&coreSums[0], b);
            atomicAdd(&coreSums[1], b * b);
        }
        else {
            atomicAdd(&d_regionSums[2 * (ry * regionsW + rx)], (unsigned long long)b);
            atomicAdd(&d_regionSums[2 * (ry * regionsW + rx) + 1], (unsigned long long)(b * b));
        }
    }
    __syncthreads();

    if (threadIdx.x == 0 && threadIdx.y == 0) {
        const int core = (searchDim - 1) * regionsW + searchDim - 1;
        atomicAdd(&d_regionSums[2 * core], (unsigned long long)coreSums[0]);
        atomicAdd(&d_regionSums[2 * core + 1], (unsigned long long)coreSums[1]);
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: crRegionRowSumsKernel
// Adds the regions of a window along x: one thread per region row and dx.
// block(CR_BLOCK_DIM_X, CR_BLOCK_DIM_Y)
// grid(iDivUp(searchDim, CR_BLOCK_DIM_X), iDivUp(regionsH, CR_BLOCK_DIM_Y))
// ---------------------------------------------------------------------------
__global__ void crRegionRowSumsKernel(const unsigned long long* __restrict__ d_regionSums, unsigned long long* __restrict__ d_regionRowSums, int searchDim, int regionsPerWindow, int regionsH) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= searchDim || y >= regionsH) return;

    const int regionsW = searchDim - 1 + regionsPerWindow;
    unsigned long long sum = 0;
    unsigned long long sumSq = 0;
    for (int k = 0; k < regionsPerWindow; ++k) {
        sum += d_regionSums[2 * (y * regionsW + x + k)];
        sumSq += d_regionSums[2 * (y * regionsW + x + k) + 1];
    }
    d_regionRowSums[2 * (y * searchDim + x)] = sum;
    d_regionRowSums[2 * (y * searchDim + x) + 1] = sumSq;
}

// ---------------------------------------------------------------------------
// Kernel 5: crWindowDeviationsKernel
// Adds the regions of a window along y, then sum(B^2) - sum(B)^2 / N of each window.
// block(CR_BLOCK_DIM_X, CR_BLOCK_DIM_Y)
// grid(iDivUp(searchDim, CR_BLOCK_DIM_X), iDivUp(searchDim, CR_BLOCK_DIM_Y))
// ---------------------------------------------------------------------------
__global__ void crWindowDeviationsKernel(const unsigned long long* __restrict__ d_regionRowSums, double* __restrict__ d_windowDeviations, int searchDim, int regionsPerWindow, double numPixels) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= searchDim || y >= searchDim) return;

    unsigned long long sum = 0;
    unsigned long long sumSq = 0;
    for (int k = 0; k < regionsPerWindow; ++k) {
        sum += d_regionRowSums[2 * ((y + k) * searchDim + x)];
        sumSq += d_regionRowSums[2 * ((y + k) * searchDim + x) + 1];
    }
    d_windowDeviations[y * searchDim + x] = (double)sumSq - (double)sum * (double)sum / numPixels;
}

// ---------------------------------------------------------------------------
// Spatial backend
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Kernel 6: crTemplateBinsKernel
// Bin of each template pixel. The padding on the right gets the extra bin numBins, which is never read back.
// block(CR_BLOCK_DIM_X, CR_BLOCK_DIM_Y)
// grid(iDivUp(binsPitch, CR_BLOCK_DIM_X), iDivUp(cropH, CR_BLOCK_DIM_Y))
// ---------------------------------------------------------------------------
__global__ void crTemplateBinsKernel(const uchar* __restrict__ d_imgA, uchar* __restrict__ d_bins, const GrayQuantizer* __restrict__ d_quantizer, int numBins, int fullW, int margin, int cropW, int cropH, int binsPitch) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= binsPitch || y >= cropH) return;

    d_bins[y * binsPitch + x] = x < cropW ? d_quantizer->lut[d_imgA[(y + margin) * fullW + x + margin]] : (uchar)numBins;
}

// Three neighbouring pixels of B (the low bytes) as three 21-bit lanes of one 64-bit integer.
// A tile has 64 * 32 pixels, so a lane reaches at most 2048 * 255 < 2^21 and never carries into the next one.
__device__ __forceinline__ unsigned long long packLanes(unsigned int bytes) {
    const unsigned int low = (bytes & 0xFF) | ((bytes & 0xFF00) << (CR_LANE_BITS - 8));
    const unsigned int high = (bytes & 0xFF0000) >> (48 - 2 * CR_LANE_BITS);
    return ((unsigned long long)high << 32) | low;
}

// ---------------------------------------------------------------------------
// Kernel 7: crBinSumsKernel
// Sum of B over the pixels of each template bin, exact. One thread computes CR_LANES neighbouring dx of one dy for one
// template tile. It owns its row of accumulators, so the pixel loop needs no atomics.
// shared: (numBins + 1) * threads accumulators, then the tile of B
// block(threadsPerBlock)
// grid(iDivUp(cropW, CR_TILE_W), iDivUp(cropH, CR_TILE_H), iDivUp(lanesPerRow * searchDim, threadsPerBlock))
// ---------------------------------------------------------------------------
__global__ void crBinSumsKernel(const uchar* __restrict__ d_bins, const uchar* __restrict__ d_imgB, unsigned int* __restrict__ d_binSums, int binsPitch, int fullW, int fullH, int cropH, int searchDim, int numBins, int tileStrideWords) {
    extern __shared__ unsigned long long sharedMemory[];
    const int t = threadIdx.x;
    const int numThreads = blockDim.x;
    unsigned long long* accumulators = sharedMemory + t;
    unsigned int* tileB = (unsigned int*)(sharedMemory + (numBins + 1) * numThreads);

    const int lanesPerRow = (searchDim + CR_LANES - 1) / CR_LANES;
    const int firstThread = blockIdx.z * numThreads;
    const int firstDy = firstThread / lanesPerRow;
    const int lastDy = min(searchDim - 1, (firstThread + numThreads - 1) / lanesPerRow);
    const int dy = (firstThread + t) / lanesPerRow;
    const int dx = CR_LANES * ((firstThread + t) % lanesPerRow);
    const int tileX = blockIdx.x * CR_TILE_W;
    const int tileY = blockIdx.y * CR_TILE_H;
    const int tileH = min(CR_TILE_H, cropH - tileY);

    // Load the part of B that the shifts of this block cover
    const int tileStride = tileStrideWords * sizeof(unsigned int);
    const int tileBytes = (tileH + lastDy - firstDy) * tileStride;
    for (int i = t; i < tileBytes; i += numThreads) {
        const int x = tileX + i % tileStride;
        const int y = tileY + firstDy + i / tileStride;
        ((uchar*)tileB)[i] = (x < fullW && y < fullH) ? d_imgB[y * fullW + x] : 0;
    }
    for (int c = 0; c <= numBins; ++c) accumulators[c * numThreads] = 0;
    __syncthreads();
    if (dy >= searchDim) return;

    const int byteShift = (dx & 3) * 8;
    for (int y = 0; y < tileH; ++y) {
        const unsigned int* rowA = (const unsigned int*)(d_bins + (tileY + y) * binsPitch + tileX);
        const unsigned int* rowB = tileB + (y + dy - firstDy) * tileStrideWords + dx / 4;
        unsigned int word0 = rowB[0];
        unsigned int word1 = rowB[1];

        // Four template pixels per iteration
        for (int x = 0; x < CR_TILE_W / 4; ++x) {
            const unsigned int bins = rowA[x];
            const unsigned int word2 = rowB[x + 2];
            const unsigned int bytes0 = __funnelshift_r(word0, word1, byteShift);
            const unsigned int bytes4 = __funnelshift_r(word1, word2, byteShift);
            accumulators[(bins & 0xFF) * numThreads] += packLanes(bytes0);
            accumulators[((bins >> 8) & 0xFF) * numThreads] += packLanes(bytes0 >> 8);
            accumulators[((bins >> 16) & 0xFF) * numThreads] += packLanes(__funnelshift_r(bytes0, bytes4, 16));
            accumulators[(bins >> 24) * numThreads] += packLanes(__funnelshift_r(bytes0, bytes4, 24));
            word0 = word1;
            word1 = word2;
        }
    }

    const int numShifts = searchDim * searchDim;
    for (int c = 0; c < numBins; ++c) {
        const unsigned long long lanes = accumulators[c * numThreads];
        if (lanes == 0) continue;
        for (int l = 0; l < CR_LANES && dx + l < searchDim; ++l) {
            atomicAdd(&d_binSums[(size_t)c * numShifts + dy * searchDim + dx + l], (unsigned int)(lanes >> (CR_LANE_BITS * l)) & ((1u << CR_LANE_BITS) - 1));
        }
    }
}

// ---------------------------------------------------------------------------
// FFT backend
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Kernel 8: crPlanesKernel
// Planes 0 to numBins - 1: indicator function of each bin inside the template, which is moved to the origin; zero elsewhere.
// Plane numBins: B - mean(B). A constant offset of B does not change the score, and removing it keeps the single
// precision FFT error small.
// block(CR_BLOCK_DIM_X, CR_BLOCK_DIM_Y)
// grid(iDivUp(fullW, CR_BLOCK_DIM_X), iDivUp(fullH, CR_BLOCK_DIM_Y))
// ---------------------------------------------------------------------------
__global__ void crPlanesKernel(const uchar* __restrict__ d_imgA, const uchar* __restrict__ d_imgB, float* __restrict__ d_planes, const GrayQuantizer* __restrict__ d_quantizer, const double* __restrict__ d_statsB, int numBins, int fullW, int fullH, int margin, int cropW, int cropH) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= fullW || y >= fullH) return;

    const int i = y * fullW + x;
    const size_t planeSize = (size_t)fullW * fullH;
    const int bin = (x < cropW && y < cropH) ? d_quantizer->lut[d_imgA[(y + margin) * fullW + x + margin]] : -1;
    for (int c = 0; c < numBins; ++c) {
        d_planes[c * planeSize + i] = c == bin ? 1.0f : 0.0f;
    }
    d_planes[numBins * planeSize + i] = d_imgB[i] - (float)d_statsB[0];
}

// ---------------------------------------------------------------------------
// Kernel 9: crCrossSpectraKernel
// conj(FFT(A_c)) * FFT(B). The output stores the rows of all bins next to each other,
// so that one cuFFT plan transforms all columns and another one only the first searchDim rows.
// block(CR_BLOCK_DIM_X, CR_BLOCK_DIM_Y)
// grid(iDivUp(spectrumW, CR_BLOCK_DIM_X), iDivUp(fullH, CR_BLOCK_DIM_Y))
// ---------------------------------------------------------------------------
__global__ void crCrossSpectraKernel(const cufftComplex* __restrict__ d_spectra, cufftComplex* __restrict__ d_crossSpectra, int spectrumW, int fullH, int numBins) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= spectrumW || y >= fullH) return;

    const size_t spectrumSize = (size_t)fullH * spectrumW;
    const int i = y * spectrumW + x;
    const cufftComplex b = d_spectra[numBins * spectrumSize + i];
    for (int c = 0; c < numBins; ++c) {
        const cufftComplex a = d_spectra[c * spectrumSize + i];
        d_crossSpectra[((size_t)y * numBins + c) * spectrumW + x] = make_cuFloatComplex(a.x * b.x + a.y * b.y, a.x * b.y - a.y * b.x);
    }
}

// ---------------------------------------------------------------------------
// Kernel 10: crCorrelationRatioKernel
// One thread per shift. The template never leaves the search image, so the bin counts are the same for all shifts.
// The sum of bin c at shift (x, y) is scale * d_binSums[c * binStride + y * rowStride + x].
// block(CR_BLOCK_DIM_X, CR_BLOCK_DIM_Y)
// grid(iDivUp(searchDim, CR_BLOCK_DIM_X), iDivUp(searchDim, CR_BLOCK_DIM_Y))
// ---------------------------------------------------------------------------
template <typename T>
__global__ void crCorrelationRatioKernel(const T* __restrict__ d_binSums, const double* __restrict__ d_windowDeviations, float* __restrict__ d_scoreMap, const GrayQuantizer* __restrict__ d_quantizer, const double* __restrict__ d_statsB, int numBins, int searchDim, size_t binStride, size_t rowStride, double scale, double numPixels) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= searchDim || y >= searchDim) return;

    double sumB = 0.0;
    double explained = 0.0;
    for (int c = 0; c < numBins; ++c) {
        const int binCount = d_quantizer->binCounts[c];
        if (binCount == 0) continue;
        const double binSum = d_binSums[c * binStride + y * rowStride + x] * scale;
        sumB += binSum;
        explained += binSum * binSum / binCount;
    }

    const int i = y * searchDim + x;
    d_scoreMap[i] = d_windowDeviations[i] > d_statsB[1] ? (float)((explained - sumB * sumB / numPixels) / d_windowDeviations[i]) : 0.0f;
}

// ---------------------------------------------------------------------------
// Class Implementation
// ---------------------------------------------------------------------------

CorrelationRatioRegistration::CorrelationRatioRegistration(int sDim, int fW, int fH, int cW, int cH, int nBins, CorrelationRatioBackend requestedBackend)
    : searchDim(sDim), fullW(fW), fullH(fH), cropW(cW), cropH(cH), numBins(nBins), backend(requestedBackend) {
    if (numBins < 2 || numBins > GRAY_LEVELS) throw std::runtime_error("numBins must be in [2, 256]");

    const bool canUseSpatial = configureSpatial();
    if (backend == CorrelationRatioBackend::Spatial && !canUseSpatial) throw std::runtime_error("The spatial backend does not support this many bins or pixels");

    const size_t numPixels = (size_t)fullW * fullH;
    if (backend == CorrelationRatioBackend::Auto) {
        const bool isSmallSearch = searchDim * searchDim <= CR_SPATIAL_MAX_SHIFTS_PER_FFT * (2 * std::min(numBins, 32) + 1);
        const bool isLargeImage = numPixels * (2 * numBins + 1) >= CR_SPATIAL_MIN_FFT_WORK;
        backend = canUseSpatial && isSmallSearch && isLargeImage ? CorrelationRatioBackend::Spatial : CorrelationRatioBackend::FFT;
    }

    const size_t numShifts = (size_t)searchDim * searchDim;
    const size_t numRegions = 2 * searchDim - 1; // at most, per axis

    Check(cudaMalloc(&d_imgA, numPixels * sizeof(uchar)));
    Check(cudaMalloc(&d_imgB, numPixels * sizeof(uchar)));
    Check(cudaMalloc(&d_histograms, 2 * GRAY_LEVELS * sizeof(unsigned int)));
    Check(cudaMalloc(&d_quantizer, sizeof(GrayQuantizer)));
    Check(cudaMalloc(&d_statsB, 2 * sizeof(double)));
    Check(cudaMemset(d_statsB, 0, 2 * sizeof(double))); // stays zero in the spatial backend, which is exact for flat windows too
    Check(cudaMalloc(&d_regionSums, 2 * numRegions * numRegions * sizeof(unsigned long long)));
    Check(cudaMalloc(&d_regionRowSums, 2 * numRegions * searchDim * sizeof(unsigned long long)));
    Check(cudaMalloc(&d_windowDeviations, numShifts * sizeof(double)));
    Check(cudaMalloc(&d_scoreMap, numShifts * sizeof(float)));
    Check(cudaMallocHost(&h_scoreMap, numShifts * sizeof(float)));

    // CUB treats the full image as one contiguous row and the crop as many rows, so the two calls need different sizes
    size_t cropStorageBytes = 0;
    Check(cub::DeviceHistogram::HistogramEven(nullptr, cropStorageBytes, d_imgA, d_histograms, GRAY_LEVELS + 1, 0, GRAY_LEVELS, cropW, cropH, fullW * sizeof(uchar)));
    Check(cub::DeviceHistogram::HistogramEven(nullptr, temp_storage_bytes, d_imgB, d_histograms, GRAY_LEVELS + 1, 0, GRAY_LEVELS, fullW, fullH, fullW * sizeof(uchar)));
    temp_storage_bytes = std::max(temp_storage_bytes, cropStorageBytes);
    Check(cudaMalloc(&d_temp_storage, temp_storage_bytes));

    if (backend == CorrelationRatioBackend::Spatial) {
        Check(cudaMalloc(&d_bins, (size_t)cropH * binsPitch * sizeof(uchar)));
        Check(cudaMalloc(&d_binSums, numBins * numShifts * sizeof(unsigned int)));
        return;
    }

    spectrumW = fullW / 2 + 1;
    const size_t spectrumSize = (size_t)fullH * spectrumW;
    Check(cudaMalloc(&d_planes, std::max((numBins + 1) * numPixels * sizeof(float), numBins * spectrumSize * sizeof(cufftComplex))));
    Check(cudaMalloc(&d_spectra, (numBins + 1) * spectrumSize * sizeof(cufftComplex)));
    d_crossSpectra = (cufftComplex*)d_planes; // the planes are not needed any more after the forward transform
    Check(cudaMalloc(&d_correlations, (size_t)searchDim * numBins * fullW * sizeof(float)));

    // An unpadded fullW x fullH FFT is enough: searchDim - 1 + cropW <= fullW, so no searched shift wraps around.
    // The inverse is split into columns and rows, because only the first searchDim rows are needed.
    int dims[2] = {fullH, fullW};
    const int rowStride = numBins * spectrumW;
    Check(cufftPlanMany(&forwardPlan, 2, dims, nullptr, 1, (int)numPixels, nullptr, 1, (int)spectrumSize, CUFFT_R2C, numBins + 1));
    Check(cufftPlanMany(&inverseColumnPlan, 1, &fullH, &fullH, rowStride, 1, &fullH, rowStride, 1, CUFFT_C2C, rowStride));
    Check(cufftPlanMany(&inverseRowPlan, 1, &fullW, &spectrumW, 1, spectrumW, &fullW, 1, fullW, CUFFT_C2R, searchDim * numBins));
}

CorrelationRatioRegistration::~CorrelationRatioRegistration() {
    if (backend == CorrelationRatioBackend::FFT) {
        Check(cufftDestroy(forwardPlan));
        Check(cufftDestroy(inverseColumnPlan));
        Check(cufftDestroy(inverseRowPlan));
    }
    Check(cudaFree(d_imgA));
    Check(cudaFree(d_imgB));
    Check(cudaFree(d_histograms));
    Check(cudaFree(d_quantizer));
    Check(cudaFree(d_statsB));
    Check(cudaFree(d_regionSums));
    Check(cudaFree(d_regionRowSums));
    Check(cudaFree(d_windowDeviations));
    Check(cudaFree(d_scoreMap));
    Check(cudaFreeHost(h_scoreMap));
    Check(cudaFree(d_temp_storage));
    Check(cudaFree(d_bins));
    Check(cudaFree(d_binSums));
    Check(cudaFree(d_planes));
    Check(cudaFree(d_spectra));
    Check(cudaFree(d_correlations));
}

// Picks the largest block that fits into shared memory; false when even 32 threads do not fit or a sum could overflow
bool CorrelationRatioRegistration::configureSpatial() {
    if ((size_t)cropW * cropH > UINT_MAX / 255) return false;

    binsPitch = iDivUp(cropW, CR_TILE_W) * CR_TILE_W;
    const int lanesPerRow = iDivUp(searchDim, CR_LANES);

    // Words a tile row needs. The stride is padded so that the threads of a warp, which cover neighbouring dx and dy,
    // read different shared memory banks.
    const int wordsPerDy = CR_LANES * lanesPerRow / 4 + 1;
    tileStrideWords = CR_LANES * (lanesPerRow - 1) / 4 + CR_TILE_W / 4 + 2;
    while (tileStrideWords % WARP_SIZE != wordsPerDy % WARP_SIZE) ++tileStrideWords;

    for (threadsPerBlock = 3 * WARP_SIZE; threadsPerBlock > 0; threadsPerBlock -= WARP_SIZE) {
        const int maxNumDy = std::min(searchDim, (threadsPerBlock - 1) / lanesPerRow + 2);
        const size_t tileBytes = (size_t)(CR_TILE_H + maxNumDy - 1) * tileStrideWords * sizeof(unsigned int);
        sharedBytes = (size_t)(numBins + 1) * threadsPerBlock * sizeof(unsigned long long) + tileBytes;
        if (sharedBytes <= CR_MAX_SHARED_BYTES) return true;
    }
    return false;
}

void CorrelationRatioRegistration::computeGrayHistograms(int margin, cudaStream_t stream) {
    const size_t rowBytes = fullW * sizeof(uchar);
    Check(cub::DeviceHistogram::HistogramEven(d_temp_storage, temp_storage_bytes, d_imgA + margin * fullW + margin, d_histograms, GRAY_LEVELS + 1, 0, GRAY_LEVELS, cropW, cropH, rowBytes, stream));
    if (backend == CorrelationRatioBackend::FFT) {
        Check(cub::DeviceHistogram::HistogramEven(d_temp_storage, temp_storage_bytes, d_imgB, d_histograms + GRAY_LEVELS, GRAY_LEVELS + 1, 0, GRAY_LEVELS, fullW, fullH, rowBytes, stream));
    }
}

void CorrelationRatioRegistration::launchQuantizeTemplate(cudaStream_t stream) {
    dim3 block(GRAY_LEVELS);
    dim3 grid(1);
    crQuantizeTemplateKernel<<<grid, block, 0, stream>>>(d_histograms, d_quantizer, numBins);
    getLastCudaError("crQuantizeTemplateKernel execution failed\n");
}

void CorrelationRatioRegistration::launchImageStatistics(cudaStream_t stream) {
    dim3 block(GRAY_LEVELS);
    dim3 grid(1);
    crImageStatisticsKernel<<<grid, block, 0, stream>>>(d_histograms + GRAY_LEVELS, d_statsB, (double)fullW * fullH, (double)cropW * cropH);
    getLastCudaError("crImageStatisticsKernel execution failed\n");
}

void CorrelationRatioRegistration::launchWindowDeviations(cudaStream_t stream) {
    const int regionsPerWindowW = std::min(searchDim, cropW);
    const int regionsPerWindowH = std::min(searchDim, cropH);
    const int regionsW = searchDim - 1 + regionsPerWindowW;
    const int regionsH = searchDim - 1 + regionsPerWindowH;
    Check(cudaMemsetAsync(d_regionSums, 0, 2 * (size_t)regionsW * regionsH * sizeof(unsigned long long), stream));

    dim3 block(CR_BLOCK_DIM_X, CR_BLOCK_DIM_Y);
    dim3 gridPixels(iDivUp(searchDim - 1 + cropW, CR_BLOCK_DIM_X), iDivUp(searchDim - 1 + cropH, CR_BLOCK_DIM_Y));
    crRegionSumsKernel<<<gridPixels, block, 0, stream>>>(d_imgB, d_regionSums, fullW, cropW, cropH, searchDim);
    getLastCudaError("crRegionSumsKernel execution failed\n");

    dim3 gridRows(iDivUp(searchDim, CR_BLOCK_DIM_X), iDivUp(regionsH, CR_BLOCK_DIM_Y));
    crRegionRowSumsKernel<<<gridRows, block, 0, stream>>>(d_regionSums, d_regionRowSums, searchDim, regionsPerWindowW, regionsH);
    getLastCudaError("crRegionRowSumsKernel execution failed\n");

    dim3 gridShifts(iDivUp(searchDim, CR_BLOCK_DIM_X), iDivUp(searchDim, CR_BLOCK_DIM_Y));
    crWindowDeviationsKernel<<<gridShifts, block, 0, stream>>>(d_regionRowSums, d_windowDeviations, searchDim, regionsPerWindowH, (double)cropW * cropH);
    getLastCudaError("crWindowDeviationsKernel execution failed\n");
}

void CorrelationRatioRegistration::computeBinSumsSpatial(int margin, cudaStream_t stream) {
    dim3 blockBins(CR_BLOCK_DIM_X, CR_BLOCK_DIM_Y);
    dim3 gridBins(iDivUp(binsPitch, CR_BLOCK_DIM_X), iDivUp(cropH, CR_BLOCK_DIM_Y));
    crTemplateBinsKernel<<<gridBins, blockBins, 0, stream>>>(d_imgA, d_bins, d_quantizer, numBins, fullW, margin, cropW, cropH, binsPitch);
    getLastCudaError("crTemplateBinsKernel execution failed\n");

    Check(cudaMemsetAsync(d_binSums, 0, (size_t)numBins * searchDim * searchDim * sizeof(unsigned int), stream));
    dim3 block(threadsPerBlock);
    dim3 grid(iDivUp(cropW, CR_TILE_W), iDivUp(cropH, CR_TILE_H), iDivUp(iDivUp(searchDim, CR_LANES) * searchDim, threadsPerBlock));
    crBinSumsKernel<<<grid, block, sharedBytes, stream>>>(d_bins, d_imgB, d_binSums, binsPitch, fullW, fullH, cropH, searchDim, numBins, tileStrideWords);
    getLastCudaError("crBinSumsKernel execution failed\n");
}

void CorrelationRatioRegistration::computeBinSumsFFT(int margin, cudaStream_t stream) {
    dim3 block(CR_BLOCK_DIM_X, CR_BLOCK_DIM_Y);
    dim3 gridPlanes(iDivUp(fullW, CR_BLOCK_DIM_X), iDivUp(fullH, CR_BLOCK_DIM_Y));
    crPlanesKernel<<<gridPlanes, block, 0, stream>>>(d_imgA, d_imgB, d_planes, d_quantizer, d_statsB, numBins, fullW, fullH, margin, cropW, cropH);
    getLastCudaError("crPlanesKernel execution failed\n");
    Check(cufftExecR2C(forwardPlan, d_planes, d_spectra));

    dim3 gridSpectra(iDivUp(spectrumW, CR_BLOCK_DIM_X), iDivUp(fullH, CR_BLOCK_DIM_Y));
    crCrossSpectraKernel<<<gridSpectra, block, 0, stream>>>(d_spectra, d_crossSpectra, spectrumW, fullH, numBins);
    getLastCudaError("crCrossSpectraKernel execution failed\n");
    Check(cufftExecC2C(inverseColumnPlan, d_crossSpectra, d_crossSpectra, CUFFT_INVERSE));
    Check(cufftExecC2R(inverseRowPlan, d_crossSpectra, d_correlations));
}

void CorrelationRatioRegistration::launchCorrelationRatio(cudaStream_t stream) {
    const double numPixels = (double)cropW * cropH;
    dim3 block(CR_BLOCK_DIM_X, CR_BLOCK_DIM_Y);
    dim3 grid(iDivUp(searchDim, CR_BLOCK_DIM_X), iDivUp(searchDim, CR_BLOCK_DIM_Y));
    if (backend == CorrelationRatioBackend::Spatial) {
        crCorrelationRatioKernel<<<grid, block, 0, stream>>>(d_binSums, d_windowDeviations, d_scoreMap, d_quantizer, d_statsB, numBins, searchDim, (size_t)searchDim * searchDim, (size_t)searchDim, 1.0, numPixels);
    }
    else {
        const double scale = 1.0 / ((double)fullW * fullH); // cuFFT leaves the inverse unscaled
        crCorrelationRatioKernel<<<grid, block, 0, stream>>>(d_correlations, d_windowDeviations, d_scoreMap, d_quantizer, d_statsB, numBins, searchDim, (size_t)fullW, (size_t)numBins * fullW, scale, numPixels);
    }
    getLastCudaError("crCorrelationRatioKernel execution failed\n");
}

void CorrelationRatioRegistration::findArgmax(cudaStream_t stream) {
    const int numShifts = searchDim * searchDim;
    Check(cudaMemcpyAsync(h_scoreMap, d_scoreMap, numShifts * sizeof(float), cudaMemcpyDeviceToHost, stream));
    Check(cudaStreamSynchronize(stream));

    maxCR = -1e9f;
    bestX = bestY = -1;
    for (int i = 0; i < numShifts; ++i) {
        if (h_scoreMap[i] > maxCR) {
            maxCR = h_scoreMap[i];
            bestX = i % searchDim;
            bestY = i / searchDim;
        }
    }
}

void CorrelationRatioRegistration::compute(const uchar* h_imgA, const uchar* h_imgB, int margin, cudaStream_t stream) {
    // Copy Images
    const size_t imgSize = (size_t)fullW * fullH * sizeof(uchar);
    Check(cudaMemcpyAsync(d_imgA, h_imgA, imgSize, cudaMemcpyHostToDevice, stream));
    Check(cudaMemcpyAsync(d_imgB, h_imgB, imgSize, cudaMemcpyHostToDevice, stream));

    // 1. Quantize the template
    computeGrayHistograms(margin, stream);
    launchQuantizeTemplate(stream);

    // 2. Variance of every window of B, and the sum of B over every template bin and shift
    launchWindowDeviations(stream);
    if (backend == CorrelationRatioBackend::Spatial) {
        computeBinSumsSpatial(margin, stream);
    }
    else {
        Check(cufftSetStream(forwardPlan, stream));
        Check(cufftSetStream(inverseColumnPlan, stream));
        Check(cufftSetStream(inverseRowPlan, stream));
        launchImageStatistics(stream);
        computeBinSumsFFT(margin, stream);
    }

    // 3. Correlation ratio and Find Max. The copy of the score map is the only device to host transfer.
    launchCorrelationRatio(stream);
    findArgmax(stream);
}
