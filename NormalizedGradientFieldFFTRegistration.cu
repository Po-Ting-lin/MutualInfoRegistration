#include "NormalizedGradientFieldFFTRegistration.h"
#include "cudaHelper.h"

#define NGF_BLOCK_DIM_X 32
#define NGF_BLOCK_DIM_Y 8
#define NGF_CHANNELS 3
#define NGF_FFT_BATCH (2 * NGF_CHANNELS)

// Same gradient as the reference: kernel [-0.5, 0, 0.5] on intensities in [0, 1]
#define NGF_GRADIENT_SCALE (0.5f / 255.0f)

// Zero outside the image, matching the zero-padded convolution of the reference
__device__ float samplePixel(const uchar* d_img, int x, int y, int nx, int ny) {
    if (x < 0 || x >= nx || y < 0 || y >= ny) return 0.0f;
    return (float)d_img[y * nx + x];
}

// ---------------------------------------------------------------------------
// The squared dot product of two normalized gradients splits into 3 products,
//   (a.b)^2 = (ax*ax)(bx*bx) + (sqrt2*ax*ay)(sqrt2*bx*by) + (ay*ay)(by*by)
// so the score of all shifts is the sum of 3 plain cross-correlations.
// ---------------------------------------------------------------------------
__device__ void writeFeatures(const uchar* d_img, float* d_planes, int srcX, int srcY, int dstIdx, int nx, int ny, float epsilonSq) {
    const float gx = (samplePixel(d_img, srcX + 1, srcY, nx, ny) - samplePixel(d_img, srcX - 1, srcY, nx, ny)) * NGF_GRADIENT_SCALE;
    const float gy = (samplePixel(d_img, srcX, srcY + 1, nx, ny) - samplePixel(d_img, srcX, srcY - 1, nx, ny)) * NGF_GRADIENT_SCALE;
    const float invNormSq = 1.0f / (gx * gx + gy * gy + epsilonSq);

    const int planeSize = nx * ny;
    d_planes[dstIdx] = gx * gx * invNormSq;
    d_planes[planeSize + dstIdx] = 1.41421356f * gx * gy * invNormSq;
    d_planes[2 * planeSize + dstIdx] = gy * gy * invNormSq;
}

// ---------------------------------------------------------------------------
// Kernel 1: ngfFeaturesKernel
// Planes 0..2: template (crop of A at (margin, margin)) moved to the origin, zero elsewhere.
// Planes 3..5: full search image B.
// Gradients come from the full image, so cropping adds no artificial edges.
// block(NGF_BLOCK_DIM_X, NGF_BLOCK_DIM_Y)
// grid(iDivUp(fullW, NGF_BLOCK_DIM_X), iDivUp(fullH, NGF_BLOCK_DIM_Y))
// ---------------------------------------------------------------------------
__global__ void ngfFeaturesKernel(const uchar* __restrict__ d_imgA, const uchar* __restrict__ d_imgB, float* __restrict__ d_features, int fullW, int fullH, int cropW, int cropH, int margin, float epsilonSq) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= fullW || y >= fullH) return;

    const int i = y * fullW + x;
    const int planeSize = fullW * fullH;

    if (x < cropW && y < cropH) {
        writeFeatures(d_imgA, d_features, x + margin, y + margin, i, fullW, fullH, epsilonSq);
    }
    else {
        d_features[i] = 0.0f;
        d_features[planeSize + i] = 0.0f;
        d_features[2 * planeSize + i] = 0.0f;
    }

    writeFeatures(d_imgB, d_features + NGF_CHANNELS * planeSize, x, y, i, fullW, fullH, epsilonSq);
}

// ---------------------------------------------------------------------------
// Kernel 2: ngfCombineSpectraKernel
// Sums conj(FFT(A_c)) * FFT(B_c) over the 3 channels, so one inverse FFT is enough.
// block(256)
// grid(iDivUp(spectrumSize, 256))
// ---------------------------------------------------------------------------
__global__ void ngfCombineSpectraKernel(const cufftComplex* __restrict__ d_spectra, cufftComplex* __restrict__ d_sumSpectrum, int spectrumSize) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= spectrumSize) return;

    float re = 0.0f;
    float im = 0.0f;
#pragma unroll
    for (int c = 0; c < NGF_CHANNELS; ++c) {
        const cufftComplex a = d_spectra[c * spectrumSize + i];
        const cufftComplex b = d_spectra[(NGF_CHANNELS + c) * spectrumSize + i];
        re += a.x * b.x + a.y * b.y;
        im += a.x * b.y - a.y * b.x;
    }
    d_sumSpectrum[i] = make_cuFloatComplex(re, im);
}

// ---------------------------------------------------------------------------
// Kernel 3: ngfExtractScoreMapKernel
// Keeps the searchDim x searchDim corner and scales it to a mean score in [0, 1].
// block(NGF_BLOCK_DIM_X, NGF_BLOCK_DIM_Y)
// grid(iDivUp(searchDim, NGF_BLOCK_DIM_X), iDivUp(searchDim, NGF_BLOCK_DIM_Y))
// ---------------------------------------------------------------------------
__global__ void ngfExtractScoreMapKernel(const float* __restrict__ d_correlation, float* __restrict__ d_scoreMap, int fullW, int searchDim, float scale) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= searchDim || y >= searchDim) return;

    d_scoreMap[y * searchDim + x] = d_correlation[y * fullW + x] * scale;
}

// ---------------------------------------------------------------------------
// Class Implementation
// ---------------------------------------------------------------------------

NormalizedGradientFieldFFTRegistration::NormalizedGradientFieldFFTRegistration(int sDim, int fW, int fH, int cW, int cH, float eps)
    : searchDim(sDim), fullW(fW), fullH(fH), cropW(cW), cropH(cH), spectrumW(fW / 2 + 1), epsilon(eps) {
    const size_t numPixels = (size_t)fullW * fullH;
    const size_t spectrumSize = (size_t)fullH * spectrumW;
    const size_t numShifts = (size_t)searchDim * searchDim;

    Check(cudaMalloc(&d_imgA, numPixels * sizeof(uchar)));
    Check(cudaMalloc(&d_imgB, numPixels * sizeof(uchar)));
    Check(cudaMalloc(&d_features, NGF_FFT_BATCH * numPixels * sizeof(float)));
    Check(cudaMalloc(&d_spectra, NGF_FFT_BATCH * spectrumSize * sizeof(cufftComplex)));
    Check(cudaMalloc(&d_sumSpectrum, spectrumSize * sizeof(cufftComplex)));
    Check(cudaMalloc(&d_correlation, numPixels * sizeof(float)));
    Check(cudaMalloc(&d_scoreMap, numShifts * sizeof(float)));
    Check(cudaMallocHost(&h_scoreMap, numShifts * sizeof(float)));

    // An unpadded fullW x fullH FFT is enough: searchDim - 1 + cropW <= fullW, so no searched shift wraps around
    int dims[2] = {fullH, fullW};
    Check(cufftPlanMany(&forwardPlan, 2, dims, nullptr, 1, (int)numPixels, nullptr, 1, (int)spectrumSize, CUFFT_R2C, NGF_FFT_BATCH));
    Check(cufftPlan2d(&inversePlan, fullH, fullW, CUFFT_C2R));
}

NormalizedGradientFieldFFTRegistration::~NormalizedGradientFieldFFTRegistration() {
    Check(cufftDestroy(forwardPlan));
    Check(cufftDestroy(inversePlan));
    Check(cudaFree(d_imgA));
    Check(cudaFree(d_imgB));
    Check(cudaFree(d_features));
    Check(cudaFree(d_spectra));
    Check(cudaFree(d_sumSpectrum));
    Check(cudaFree(d_correlation));
    Check(cudaFree(d_scoreMap));
    Check(cudaFreeHost(h_scoreMap));
}

void NormalizedGradientFieldFFTRegistration::launchFeatures(int margin, cudaStream_t stream) {
    dim3 block(NGF_BLOCK_DIM_X, NGF_BLOCK_DIM_Y);
    dim3 grid(iDivUp(fullW, NGF_BLOCK_DIM_X), iDivUp(fullH, NGF_BLOCK_DIM_Y));
    ngfFeaturesKernel<<<grid, block, 0, stream>>>(d_imgA, d_imgB, d_features, fullW, fullH, cropW, cropH, margin, epsilon * epsilon);
    getLastCudaError("ngfFeaturesKernel execution failed\n");
}

void NormalizedGradientFieldFFTRegistration::launchCombineSpectra(cudaStream_t stream) {
    const int spectrumSize = fullH * spectrumW;
    dim3 block(256);
    dim3 grid(iDivUp(spectrumSize, 256));
    ngfCombineSpectraKernel<<<grid, block, 0, stream>>>(d_spectra, d_sumSpectrum, spectrumSize);
    getLastCudaError("ngfCombineSpectraKernel execution failed\n");
}

void NormalizedGradientFieldFFTRegistration::launchExtractScoreMap(cudaStream_t stream) {
    // cuFFT leaves the inverse unscaled (factor fullW*fullH); cropW*cropH turns the sum into a mean
    const float scale = 1.0f / ((float)((size_t)fullW * fullH) * (float)((size_t)cropW * cropH));
    dim3 block(NGF_BLOCK_DIM_X, NGF_BLOCK_DIM_Y);
    dim3 grid(iDivUp(searchDim, NGF_BLOCK_DIM_X), iDivUp(searchDim, NGF_BLOCK_DIM_Y));
    ngfExtractScoreMapKernel<<<grid, block, 0, stream>>>(d_correlation, d_scoreMap, fullW, searchDim, scale);
    getLastCudaError("ngfExtractScoreMapKernel execution failed\n");
}

void NormalizedGradientFieldFFTRegistration::findArgmax(cudaStream_t stream) {
    const int numShifts = searchDim * searchDim;
    Check(cudaMemcpyAsync(h_scoreMap, d_scoreMap, numShifts * sizeof(float), cudaMemcpyDeviceToHost, stream));
    Check(cudaStreamSynchronize(stream));

    maxNGF = -1e9f;
    bestX = bestY = -1;
    for (int i = 0; i < numShifts; ++i) {
        if (h_scoreMap[i] > maxNGF) {
            maxNGF = h_scoreMap[i];
            bestX = i % searchDim;
            bestY = i / searchDim;
        }
    }
}

void NormalizedGradientFieldFFTRegistration::compute(const uchar* h_imgA, const uchar* h_imgB, int margin, cudaStream_t stream) {
    Check(cufftSetStream(forwardPlan, stream));
    Check(cufftSetStream(inversePlan, stream));

    // Copy Images
    const size_t imgSize = (size_t)fullW * fullH * sizeof(uchar);
    Check(cudaMemcpyAsync(d_imgA, h_imgA, imgSize, cudaMemcpyHostToDevice, stream));
    Check(cudaMemcpyAsync(d_imgB, h_imgB, imgSize, cudaMemcpyHostToDevice, stream));

    // 1. NGF features and their spectra
    launchFeatures(margin, stream);
    Check(cufftExecR2C(forwardPlan, d_features, d_spectra));

    // 2. Cross-correlation of all channels
    launchCombineSpectra(stream);
    Check(cufftExecC2R(inversePlan, d_sumSpectrum, d_correlation));

    // 3. Find Max
    launchExtractScoreMap(stream);
    findArgmax(stream);
}
