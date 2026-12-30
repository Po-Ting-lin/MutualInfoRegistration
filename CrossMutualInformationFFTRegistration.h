#pragma once
#include "utils.h"
#include <cuda_runtime.h>
#include <cufft.h>

// Quantization of one image, passed to the kernels by value
struct GrayQuantizer {
    uchar lut[256];     // gray level -> bin
    int binCounts[256]; // pixels per bin (first numBins entries)
};

// Cross-mutual information function (CMIF): the MI of every shift at once with cuFFT.
// 2D, translation-only version of Ofverstedt et al., "Fast computation of mutual information in the frequency domain
// with applications to global multimodal image alignment" (2022), https://github.com/MIDA-group/globalign (MIT).
class CrossMutualInformationFFTRegistration {
public:
    // numBins: k-means gray level clusters per image, in [2, 256]; run time grows with numBins^2
    CrossMutualInformationFFTRegistration(int searchDim, int fullW, int fullH, int cropW, int cropH, int numBins = 16);
    ~CrossMutualInformationFFTRegistration();
    CrossMutualInformationFFTRegistration(const CrossMutualInformationFFTRegistration&) = delete;
    CrossMutualInformationFFTRegistration& operator=(const CrossMutualInformationFFTRegistration&) = delete;

    // Compute MI for all shifts in searchDim x searchDim
    // margin: top-left margin of the template in A
    void compute(const uchar* h_imgA, const uchar* h_imgB, int margin, cudaStream_t stream = 0);

    // I(A, B) = H(A) + H(B) - H(A, B) in bits. The other MI methods of this repo return -H(A, B) in nats.
    float getMaxMI() const { return maxMI; }
    int getBestX() const { return bestX; }
    int getBestY() const { return bestY; }
    const float* getScoreMap() const { return h_scoreMap; } // Size: searchDim*searchDim, row-major

    // Lloyd's k-means on a 256-level histogram; deterministic, bins are ordered by gray level
    static GrayQuantizer quantizeKMeans(const unsigned int* h_histogram, int numBins);

private:
    int searchDim;
    int fullW, fullH;
    int cropW, cropH;
    int numBins;
    int spectrumW; // fullW / 2 + 1 (Hermitian half spectrum)

    // Device Memory
    uchar* d_imgA = nullptr;
    uchar* d_imgB = nullptr;
    unsigned int* d_histograms = nullptr;      // Size: 2 * 256 (template, search image)
    unsigned int* h_histograms = nullptr;      // pinned host copy
    float* d_planes = nullptr;                 // Size: numBins * fullH*fullW (level sets, then correlations)
    cufftComplex* d_spectraA = nullptr;        // Size: numBins * fullH*spectrumW
    cufftComplex* d_spectraB = nullptr;        // Size: numBins * fullH*spectrumW
    cufftComplex* d_crossSpectra = nullptr;    // Size: numBins * fullH*spectrumW
    unsigned int* d_jointHistograms = nullptr; // Size: numBins*numBins * searchDim*searchDim, shift index is contiguous
    float* d_scoreMap = nullptr;               // Size: searchDim*searchDim
    float* h_scoreMap = nullptr;               // pinned host copy
    void* d_temp_storage = nullptr;            // CUB histogram
    size_t temp_storage_bytes = 0;

    cufftHandle forwardPlan = 0;
    cufftHandle inversePlan = 0;

    // Results on Host
    float maxMI = -1e9f;
    int bestX = -1;
    int bestY = -1;

    void computeGrayHistograms(int margin, cudaStream_t stream);
    void launchLevelSets(const uchar* d_img, const GrayQuantizer& quantizer, int offset, int regionW, int regionH, cudaStream_t stream);
    void launchCrossSpectra(int binA, cudaStream_t stream);
    void launchExtractJointCounts(int binA, int countA, const GrayQuantizer& quantizerB, cudaStream_t stream);
    void launchMutualInformation(cudaStream_t stream);
    void findArgmax(cudaStream_t stream);
};
