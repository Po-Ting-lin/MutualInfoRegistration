#pragma once
#include "utils.h"
#include "CrossMutualInformationFFTRegistration.h"
#include <cuda_runtime.h>
#include <cufft.h>

// How the sums of B over each template bin are computed. Both give the same score.
enum class CorrelationRatioBackend {
    Auto,    // the faster one for this configuration
    Spatial, // direct integer sums; time grows with searchDim^2
    FFT      // one correlation per bin with cuFFT; time does not depend on searchDim
};

// Correlation ratio (CR) of every shift at once: the share of the variance of B that a function of A explains.
// Measure: Roche et al., "The correlation ratio as a new similarity measure for multimodal image registration" (1998).
// One correlation per template bin: Hel-Or et al., "Matching by Tone Mapping: Photometric Invariant Template Matching"
// (2014), pattern-to-window case with piecewise constant mapping.
class CorrelationRatioRegistration {
public:
    // numBins: k-means gray level clusters of the template, in [2, 256]
    CorrelationRatioRegistration(int searchDim, int fullW, int fullH, int cropW, int cropH, int numBins = 32, CorrelationRatioBackend backend = CorrelationRatioBackend::Auto);
    ~CorrelationRatioRegistration();
    CorrelationRatioRegistration(const CorrelationRatioRegistration&) = delete;
    CorrelationRatioRegistration& operator=(const CorrelationRatioRegistration&) = delete;

    // Compute CR for all shifts in searchDim x searchDim
    // margin: top-left margin of the template in A
    // Everything runs on the GPU; the only device to host copy is the score map at the end
    void compute(const uchar* h_imgA, const uchar* h_imgB, int margin, cudaStream_t stream = 0);

    // Var(E[B | bin of A]) / Var(B) in [0, 1]; 0 when the window of B is flat. Not symmetric in A and B.
    float getMaxCR() const { return maxCR; }
    int getBestX() const { return bestX; }
    int getBestY() const { return bestY; }
    const float* getScoreMap() const { return h_scoreMap; } // Size: searchDim*searchDim, row-major
    CorrelationRatioBackend getBackend() const { return backend; } // never Auto

private:
    int searchDim;
    int fullW, fullH;
    int cropW, cropH;
    int numBins;
    CorrelationRatioBackend backend;

    // Device Memory
    uchar* d_imgA = nullptr;
    uchar* d_imgB = nullptr;
    unsigned int* d_histograms = nullptr;          // Size: 2 * 256 (template, search image)
    GrayQuantizer* d_quantizer = nullptr;          // Size: 1, quantization of the template
    double* d_statsB = nullptr;                    // Size: 2, mean of B and smallest deviation of a window that is not flat
    unsigned long long* d_regionSums = nullptr;    // Size: 2 * (2*searchDim-1)^2, sums of B and B^2 per region
    unsigned long long* d_regionRowSums = nullptr; // Size: 2 * (2*searchDim-1) * searchDim
    double* d_windowDeviations = nullptr;          // Size: searchDim*searchDim, sum of squared deviations of B
    float* d_scoreMap = nullptr;                   // Size: searchDim*searchDim
    float* h_scoreMap = nullptr;                   // pinned host copy
    void* d_temp_storage = nullptr;                // CUB histogram
    size_t temp_storage_bytes = 0;

    // Spatial backend
    int binsPitch = 0;
    int threadsPerBlock = 0;
    int tileStrideWords = 0;
    size_t sharedBytes = 0;
    uchar* d_bins = nullptr;           // Size: cropH * binsPitch, bin of each template pixel
    unsigned int* d_binSums = nullptr; // Size: numBins * searchDim*searchDim

    // FFT backend
    int spectrumW = 0;                      // fullW / 2 + 1 (Hermitian half spectrum)
    float* d_planes = nullptr;              // Size: (numBins + 1) * fullH*fullW (level sets, B)
    cufftComplex* d_spectra = nullptr;      // Size: (numBins + 1) * fullH*spectrumW
    cufftComplex* d_crossSpectra = nullptr; // shares the memory of d_planes. Size: fullH * numBins * spectrumW, all bins of a row are contiguous
    float* d_correlations = nullptr;        // Size: searchDim * numBins * fullW
    cufftHandle forwardPlan = 0;
    cufftHandle inverseColumnPlan = 0;
    cufftHandle inverseRowPlan = 0;

    // Results on Host
    float maxCR = -1e9f;
    int bestX = -1;
    int bestY = -1;

    bool configureSpatial();
    void computeGrayHistograms(int margin, cudaStream_t stream);
    void launchQuantizeTemplate(cudaStream_t stream);
    void launchImageStatistics(cudaStream_t stream);
    void launchWindowDeviations(cudaStream_t stream);
    void computeBinSumsSpatial(int margin, cudaStream_t stream);
    void computeBinSumsFFT(int margin, cudaStream_t stream);
    void launchCorrelationRatio(cudaStream_t stream);
    void findArgmax(cudaStream_t stream);
};
