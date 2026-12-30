#include "CrossMutualInformationFFTRegistration.h"
#include "cudaHelper.h"
#include <cub/cub.cuh>
#include <algorithm>
#include <cmath>
#include <stdexcept>

#define CMIF_BLOCK_DIM_X 32
#define CMIF_BLOCK_DIM_Y 8
#define CMIF_BLOCK_SIZE 256
#define GRAY_LEVELS 256

// ---------------------------------------------------------------------------
// Kernel 1: cmifLevelSetsKernel
// Plane c is the indicator function of bin c inside the region, which is moved to the origin; zero elsewhere.
// The mean of each plane is subtracted. It only changes the DC term, which is added back exactly in kernel 3,
// and it keeps the single precision FFT error far below the 0.5 that rounding to integer counts can absorb.
// block(CMIF_BLOCK_DIM_X, CMIF_BLOCK_DIM_Y)
// grid(iDivUp(fullW, CMIF_BLOCK_DIM_X), iDivUp(fullH, CMIF_BLOCK_DIM_Y))
// ---------------------------------------------------------------------------
__global__ void cmifLevelSetsKernel(const uchar* __restrict__ d_img, float* __restrict__ d_planes, GrayQuantizer quantizer, int numBins, int fullW, int fullH, int offset, int regionW, int regionH) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= fullW || y >= fullH) return;

    const int i = y * fullW + x;
    const size_t planeSize = (size_t)fullW * fullH;
    const float invPlaneSize = 1.0f / (float)planeSize;
    const int bin = (x < regionW && y < regionH) ? quantizer.lut[d_img[(y + offset) * fullW + x + offset]] : -1;

    for (int c = 0; c < numBins; ++c) {
        d_planes[c * planeSize + i] = (c == bin ? 1.0f : 0.0f) - quantizer.binCounts[c] * invPlaneSize;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: cmifCrossSpectraKernel
// conj(FFT(A_a)) * FFT(B_b) for one bin a and all bins b.
// block(CMIF_BLOCK_SIZE)
// grid(iDivUp(spectrumSize, CMIF_BLOCK_SIZE))
// ---------------------------------------------------------------------------
__global__ void cmifCrossSpectraKernel(const cufftComplex* __restrict__ d_spectrumA, const cufftComplex* __restrict__ d_spectraB, cufftComplex* __restrict__ d_crossSpectra, int spectrumSize, int numBins) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= spectrumSize) return;

    const cufftComplex a = d_spectrumA[i];
    for (int c = 0; c < numBins; ++c) {
        const size_t idx = (size_t)c * spectrumSize + i;
        const cufftComplex b = d_spectraB[idx];
        d_crossSpectra[idx] = make_cuFloatComplex(a.x * b.x + a.y * b.y, a.x * b.y - a.y * b.x);
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: cmifExtractJointCountsKernel
// Keeps the searchDim x searchDim corner of the correlations of bin a with all bins b,
// adds the DC term back and rounds to the exact joint histogram counts.
// block(CMIF_BLOCK_DIM_X, CMIF_BLOCK_DIM_Y)
// grid(iDivUp(searchDim, CMIF_BLOCK_DIM_X), iDivUp(searchDim, CMIF_BLOCK_DIM_Y))
// ---------------------------------------------------------------------------
__global__ void cmifExtractJointCountsKernel(const float* __restrict__ d_correlations, unsigned int* __restrict__ d_jointCounts, GrayQuantizer quantizerB, int countA, int numBins, int fullW, int fullH, int searchDim) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= searchDim || y >= searchDim) return;

    const size_t planeSize = (size_t)fullW * fullH;
    const size_t numShifts = (size_t)searchDim * searchDim;
    const double invPlaneSize = 1.0 / (double)planeSize; // cuFFT leaves the inverse unscaled

    for (int c = 0; c < numBins; ++c) {
        const double count = ((double)d_correlations[c * planeSize + y * fullW + x] + (double)countA * quantizerB.binCounts[c]) * invPlaneSize;
        d_jointCounts[c * numShifts + y * searchDim + x] = (unsigned int)max(0, (int)rint(count));
    }
}

__device__ float plog2p(unsigned int count, float invNumPixels) {
    if (count == 0) return 0.0f;
    const float p = count * invNumPixels;
    return p * log2f(p);
}

// ---------------------------------------------------------------------------
// Kernel 4: cmifMutualInformationKernel
// One thread per shift. The template never leaves the search image, so the marginal histograms
// are sums of the joint histogram and need no FFT of their own.
// block(CMIF_BLOCK_SIZE)
// grid(iDivUp(numShifts, CMIF_BLOCK_SIZE))
// ---------------------------------------------------------------------------
__global__ void cmifMutualInformationKernel(const unsigned int* __restrict__ d_jointHistograms, float* __restrict__ d_scoreMap, int numShifts, int numBins, float invNumPixels) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numShifts) return;

    // I(A, B) = H(A) + H(B) - H(A, B)
    float mi = 0.0f;
    for (int j = 0; j < numBins; ++j) {
        unsigned int countA = 0;
        unsigned int countB = 0;
        float jointSum = 0.0f;
        for (int k = 0; k < numBins; ++k) {
            const unsigned int countJK = d_jointHistograms[(size_t)(j * numBins + k) * numShifts + i];
            countA += countJK;
            countB += d_jointHistograms[(size_t)(k * numBins + j) * numShifts + i];
            jointSum += plog2p(countJK, invNumPixels);
        }
        mi += jointSum - plog2p(countA, invNumPixels) - plog2p(countB, invNumPixels);
    }
    d_scoreMap[i] = mi;
}

// ---------------------------------------------------------------------------
// Class Implementation
// ---------------------------------------------------------------------------

CrossMutualInformationFFTRegistration::CrossMutualInformationFFTRegistration(int sDim, int fW, int fH, int cW, int cH, int nBins)
    : searchDim(sDim), fullW(fW), fullH(fH), cropW(cW), cropH(cH), numBins(nBins), spectrumW(fW / 2 + 1) {
    if (numBins < 2 || numBins > GRAY_LEVELS) throw std::runtime_error("numBins must be in [2, 256]");

    const size_t numPixels = (size_t)fullW * fullH;
    const size_t spectrumSize = (size_t)fullH * spectrumW;
    const size_t numShifts = (size_t)searchDim * searchDim;

    Check(cudaMalloc(&d_imgA, numPixels * sizeof(uchar)));
    Check(cudaMalloc(&d_imgB, numPixels * sizeof(uchar)));
    Check(cudaMalloc(&d_histograms, 2 * GRAY_LEVELS * sizeof(unsigned int)));
    Check(cudaMallocHost(&h_histograms, 2 * GRAY_LEVELS * sizeof(unsigned int)));
    Check(cudaMalloc(&d_planes, numBins * numPixels * sizeof(float)));
    Check(cudaMalloc(&d_spectraA, numBins * spectrumSize * sizeof(cufftComplex)));
    Check(cudaMalloc(&d_spectraB, numBins * spectrumSize * sizeof(cufftComplex)));
    Check(cudaMalloc(&d_crossSpectra, numBins * spectrumSize * sizeof(cufftComplex)));
    Check(cudaMalloc(&d_jointHistograms, numBins * numBins * numShifts * sizeof(unsigned int)));
    Check(cudaMalloc(&d_scoreMap, numShifts * sizeof(float)));
    Check(cudaMallocHost(&h_scoreMap, numShifts * sizeof(float)));

    // CUB treats the full image as one contiguous row and the crop as many rows, so the two calls need different sizes
    size_t cropStorageBytes = 0;
    Check(cub::DeviceHistogram::HistogramEven(nullptr, cropStorageBytes, d_imgA, d_histograms, GRAY_LEVELS + 1, 0, GRAY_LEVELS, cropW, cropH, fullW * sizeof(uchar)));
    Check(cub::DeviceHistogram::HistogramEven(nullptr, temp_storage_bytes, d_imgB, d_histograms, GRAY_LEVELS + 1, 0, GRAY_LEVELS, fullW, fullH, fullW * sizeof(uchar)));
    temp_storage_bytes = std::max(temp_storage_bytes, cropStorageBytes);
    Check(cudaMalloc(&d_temp_storage, temp_storage_bytes));

    // An unpadded fullW x fullH FFT is enough: searchDim - 1 + cropW <= fullW, so no searched shift wraps around
    int dims[2] = {fullH, fullW};
    Check(cufftPlanMany(&forwardPlan, 2, dims, nullptr, 1, (int)numPixels, nullptr, 1, (int)spectrumSize, CUFFT_R2C, numBins));
    Check(cufftPlanMany(&inversePlan, 2, dims, nullptr, 1, (int)spectrumSize, nullptr, 1, (int)numPixels, CUFFT_C2R, numBins));
}

CrossMutualInformationFFTRegistration::~CrossMutualInformationFFTRegistration() {
    Check(cufftDestroy(forwardPlan));
    Check(cufftDestroy(inversePlan));
    Check(cudaFree(d_imgA));
    Check(cudaFree(d_imgB));
    Check(cudaFree(d_histograms));
    Check(cudaFreeHost(h_histograms));
    Check(cudaFree(d_planes));
    Check(cudaFree(d_spectraA));
    Check(cudaFree(d_spectraB));
    Check(cudaFree(d_crossSpectra));
    Check(cudaFree(d_jointHistograms));
    Check(cudaFree(d_scoreMap));
    Check(cudaFreeHost(h_scoreMap));
    Check(cudaFree(d_temp_storage));
}

GrayQuantizer CrossMutualInformationFFTRegistration::quantizeKMeans(const unsigned int* h_histogram, int numBins) {
    int minLevel = 0;
    int maxLevel = GRAY_LEVELS - 1;
    while (minLevel < maxLevel && h_histogram[minLevel] == 0) ++minLevel;
    while (maxLevel > minLevel && h_histogram[maxLevel] == 0) --maxLevel;

    // Start with evenly spaced centers over the occupied range
    double centers[GRAY_LEVELS];
    for (int c = 0; c < numBins; ++c) centers[c] = minLevel + (c + 0.5) * (maxLevel - minLevel) / numBins;

    GrayQuantizer quantizer = {};
    const int maxIterations = 100;
    for (int iter = 0; iter < maxIterations; ++iter) {
        double weightedSum[GRAY_LEVELS] = {};
        int counts[GRAY_LEVELS] = {};
        bool changed = iter == 0;

        // The centers stay sorted, so the nearest one only moves up with the gray level
        int nearest = 0;
        for (int level = 0; level < GRAY_LEVELS; ++level) {
            while (nearest + 1 < numBins && std::fabs(level - centers[nearest + 1]) < std::fabs(level - centers[nearest])) ++nearest;
            changed |= quantizer.lut[level] != nearest;
            quantizer.lut[level] = (uchar)nearest;
            counts[nearest] += h_histogram[level];
            weightedSum[nearest] += (double)level * h_histogram[level];
        }
        std::copy(counts, counts + GRAY_LEVELS, quantizer.binCounts);
        if (!changed) break;

        for (int c = 0; c < numBins; ++c) {
            if (counts[c] > 0) centers[c] = weightedSum[c] / counts[c];
        }
    }
    return quantizer;
}

void CrossMutualInformationFFTRegistration::computeGrayHistograms(int margin, cudaStream_t stream) {
    const size_t rowBytes = fullW * sizeof(uchar);
    Check(cub::DeviceHistogram::HistogramEven(d_temp_storage, temp_storage_bytes, d_imgA + margin * fullW + margin, d_histograms, GRAY_LEVELS + 1, 0, GRAY_LEVELS, cropW, cropH, rowBytes, stream));
    Check(cub::DeviceHistogram::HistogramEven(d_temp_storage, temp_storage_bytes, d_imgB, d_histograms + GRAY_LEVELS, GRAY_LEVELS + 1, 0, GRAY_LEVELS, fullW, fullH, rowBytes, stream));
    Check(cudaMemcpyAsync(h_histograms, d_histograms, 2 * GRAY_LEVELS * sizeof(unsigned int), cudaMemcpyDeviceToHost, stream));
    Check(cudaStreamSynchronize(stream));
}

void CrossMutualInformationFFTRegistration::launchLevelSets(const uchar* d_img, const GrayQuantizer& quantizer, int offset, int regionW, int regionH, cudaStream_t stream) {
    dim3 block(CMIF_BLOCK_DIM_X, CMIF_BLOCK_DIM_Y);
    dim3 grid(iDivUp(fullW, CMIF_BLOCK_DIM_X), iDivUp(fullH, CMIF_BLOCK_DIM_Y));
    cmifLevelSetsKernel<<<grid, block, 0, stream>>>(d_img, d_planes, quantizer, numBins, fullW, fullH, offset, regionW, regionH);
    getLastCudaError("cmifLevelSetsKernel execution failed\n");
}

void CrossMutualInformationFFTRegistration::launchCrossSpectra(int binA, cudaStream_t stream) {
    const int spectrumSize = fullH * spectrumW;
    dim3 block(CMIF_BLOCK_SIZE);
    dim3 grid(iDivUp(spectrumSize, CMIF_BLOCK_SIZE));
    cmifCrossSpectraKernel<<<grid, block, 0, stream>>>(d_spectraA + (size_t)binA * spectrumSize, d_spectraB, d_crossSpectra, spectrumSize, numBins);
    getLastCudaError("cmifCrossSpectraKernel execution failed\n");
}

void CrossMutualInformationFFTRegistration::launchExtractJointCounts(int binA, int countA, const GrayQuantizer& quantizerB, cudaStream_t stream) {
    const size_t numShifts = (size_t)searchDim * searchDim;
    dim3 block(CMIF_BLOCK_DIM_X, CMIF_BLOCK_DIM_Y);
    dim3 grid(iDivUp(searchDim, CMIF_BLOCK_DIM_X), iDivUp(searchDim, CMIF_BLOCK_DIM_Y));
    cmifExtractJointCountsKernel<<<grid, block, 0, stream>>>(d_planes, d_jointHistograms + binA * numBins * numShifts, quantizerB, countA, numBins, fullW, fullH, searchDim);
    getLastCudaError("cmifExtractJointCountsKernel execution failed\n");
}

void CrossMutualInformationFFTRegistration::launchMutualInformation(cudaStream_t stream) {
    const int numShifts = searchDim * searchDim;
    dim3 block(CMIF_BLOCK_SIZE);
    dim3 grid(iDivUp(numShifts, CMIF_BLOCK_SIZE));
    cmifMutualInformationKernel<<<grid, block, 0, stream>>>(d_jointHistograms, d_scoreMap, numShifts, numBins, 1.0f / ((float)cropW * cropH));
    getLastCudaError("cmifMutualInformationKernel execution failed\n");
}

void CrossMutualInformationFFTRegistration::findArgmax(cudaStream_t stream) {
    const int numShifts = searchDim * searchDim;
    Check(cudaMemcpyAsync(h_scoreMap, d_scoreMap, numShifts * sizeof(float), cudaMemcpyDeviceToHost, stream));
    Check(cudaStreamSynchronize(stream));

    maxMI = -1e9f;
    bestX = bestY = -1;
    for (int i = 0; i < numShifts; ++i) {
        if (h_scoreMap[i] > maxMI) {
            maxMI = h_scoreMap[i];
            bestX = i % searchDim;
            bestY = i / searchDim;
        }
    }
}

void CrossMutualInformationFFTRegistration::compute(const uchar* h_imgA, const uchar* h_imgB, int margin, cudaStream_t stream) {
    Check(cufftSetStream(forwardPlan, stream));
    Check(cufftSetStream(inversePlan, stream));

    // Copy Images
    const size_t imgSize = (size_t)fullW * fullH * sizeof(uchar);
    Check(cudaMemcpyAsync(d_imgA, h_imgA, imgSize, cudaMemcpyHostToDevice, stream));
    Check(cudaMemcpyAsync(d_imgB, h_imgB, imgSize, cudaMemcpyHostToDevice, stream));

    // 1. Quantize the template and the search image
    computeGrayHistograms(margin, stream);
    const GrayQuantizer quantizerA = quantizeKMeans(h_histograms, numBins);
    const GrayQuantizer quantizerB = quantizeKMeans(h_histograms + GRAY_LEVELS, numBins);

    // 2. Level sets and their spectra
    launchLevelSets(d_imgA, quantizerA, margin, cropW, cropH, stream);
    Check(cufftExecR2C(forwardPlan, d_planes, d_spectraA));
    launchLevelSets(d_imgB, quantizerB, 0, fullW, fullH, stream);
    Check(cufftExecR2C(forwardPlan, d_planes, d_spectraB));

    // 3. Joint histogram of all shifts: one correlation per pair of bins, numBins of them per batch
    for (int a = 0; a < numBins; ++a) {
        launchCrossSpectra(a, stream);
        Check(cufftExecC2R(inversePlan, d_crossSpectra, d_planes));
        launchExtractJointCounts(a, quantizerA.binCounts[a], quantizerB, stream);
    }

    // 4. MI and Find Max
    launchMutualInformation(stream);
    findArgmax(stream);
}
