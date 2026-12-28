#pragma once
#include "utils.h"
#include <cuda_runtime.h>
#include <cufft.h>

// Cross-similarity of normalized gradient fields (NGF), evaluated for every shift at once with cuFFT.
// 2D, translation-only port of align_rigid_ngf (squared mode) from https://github.com/MIDA-group/cross_sim_ngf (MIT).
class NormalizedGradientFieldFFTRegistration {
public:
    // epsilon: gradient magnitude (intensities in [0, 1]) below which a pixel counts as flat; 1e-5 is the reference value
    NormalizedGradientFieldFFTRegistration(int searchDim, int fullW, int fullH, int cropW, int cropH, float epsilon = 1e-5f);
    ~NormalizedGradientFieldFFTRegistration();
    NormalizedGradientFieldFFTRegistration(const NormalizedGradientFieldFFTRegistration&) = delete;
    NormalizedGradientFieldFFTRegistration& operator=(const NormalizedGradientFieldFFTRegistration&) = delete;

    // Compute NGF for all shifts in searchDim x searchDim
    // margin: top-left margin of the template in A
    void compute(const uchar* h_imgA, const uchar* h_imgB, int margin, cudaStream_t stream = 0);

    float getMaxNGF() const { return maxNGF; }
    int getBestX() const { return bestX; }
    int getBestY() const { return bestY; }
    const float* getScoreMap() const { return h_scoreMap; } // Size: searchDim*searchDim, row-major

private:
    int searchDim;
    int fullW, fullH;
    int cropW, cropH;
    int spectrumW; // fullW / 2 + 1 (Hermitian half spectrum)
    float epsilon;

    // Device Memory
    uchar* d_imgA = nullptr;
    uchar* d_imgB = nullptr;
    float* d_features = nullptr;           // Size: 6 * fullH*fullW (3 template planes, 3 search planes)
    cufftComplex* d_spectra = nullptr;     // Size: 6 * fullH*spectrumW
    cufftComplex* d_sumSpectrum = nullptr; // Size: fullH*spectrumW
    float* d_correlation = nullptr;        // Size: fullH*fullW
    float* d_scoreMap = nullptr;           // Size: searchDim*searchDim
    float* h_scoreMap = nullptr;           // pinned host copy

    cufftHandle forwardPlan = 0;
    cufftHandle inversePlan = 0;

    // Results on Host
    float maxNGF = -1e9f;
    int bestX = -1;
    int bestY = -1;

    void launchFeatures(int margin, cudaStream_t stream);
    void launchCombineSpectra(cudaStream_t stream);
    void launchExtractScoreMap(cudaStream_t stream);
    void findArgmax(cudaStream_t stream);
};
