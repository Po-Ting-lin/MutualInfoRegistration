#include "MutualInfoHist2BasedRegistration.h"
#include "cudaHelper.h"
#include <cub/cub.cuh>
#include <stdio.h>

#define HIST_BLOCK_DIM_X 32
#define HIST_BLOCK_DIM_Y 32
#define SORT_BLOCK_SIZE 1024

// Helper to divide up blocks
inline __host__ __device__ int iDivUp(int a, int b) {
    return (a % b != 0) ? (a / b + 1) : (a / b);
}

// ----------------------------------------------------------------------------
// Kernel 1: makeHistogramBatchedKernel
// ----------------------------------------------------------------------------
__global__ void makeHistogramBatchedKernel(
    cudaTextureObject_t texImg1, 
    cudaTextureObject_t texImg2, 
    int fullW, int fullH,
    unsigned int* __restrict__ histogramBuffer, 
    int numBins, 
    int cropW, int cropH,
    int searchDim,
    int searchRad)    
{
    // Determine which search position this block is handling
    int searchIdx = blockIdx.z;
    if (searchIdx >= searchDim * searchDim) return;

    int searchY = searchIdx / searchDim;
    int searchX = searchIdx % searchDim;

    uint x = blockIdx.x * blockDim.x + threadIdx.x;
    uint y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= cropW || y >= cropH) return;
    
    // Template Image (img1) - Fixed Window
    uchar v1 = tex2D<uchar>(texImg1, x + searchRad, y + searchRad);
    
    // Search Image (img2) - Sliding Window
    uchar v2 = tex2D<uchar>(texImg2, x + searchX, y + searchY);
    
    int binIdx = v2 * numBins + v1;

    // Pointer to specific histogram
    uint* currentHistogramBuffer = histogramBuffer + (searchIdx * numBins * numBins);

    // Warp Aggregation (Compute Capability 7.0+)
    uint active = __activemask();
    uint mask = __match_any_sync(active, binIdx);
    int leader = __ffs(mask) - 1; // 0..31
    
    if ((threadIdx.x & 0x1f) == leader) {
        atomicAdd(&currentHistogramBuffer[binIdx], __popc(mask));
    }
}

// ----------------------------------------------------------------------------
// Kernel 2: calculateEntropyKernel
// Reduces Histograms to Entropy.
// ----------------------------------------------------------------------------
__global__ void calculateEntropyKernel2(
    const unsigned int* __restrict__ histogramBuffer, 
    float* __restrict__ entropyBuffer, 
    float invNumPixels, 
    int numBins) 
{
    typedef cub::BlockReduce<float, SORT_BLOCK_SIZE> BlockReduceT;
    __shared__ typename BlockReduceT::TempStorage temp_storage;
    int numBinsSq = numBins * numBins;
    int numOfIters = numBinsSq / SORT_BLOCK_SIZE;
    
    float threadEntropy = 0.0f;
    float probability = 0.0f;

    for (int iter = 0; iter < numOfIters; ++iter) {
        probability = (float)histogramBuffer[blockIdx.x * numBinsSq + iter * SORT_BLOCK_SIZE + threadIdx.x] * invNumPixels;
        if (probability > 0.0f) {
            threadEntropy += -probability * logf(probability);
        }
    }
    float blockEntropy = BlockReduceT(temp_storage).Sum(threadEntropy);
    
    if (threadIdx.x == 0) {
        entropyBuffer[blockIdx.x] = -blockEntropy; // Store Negative Entropy for ArgMax
    }
}

// ----------------------------------------------------------------------------
// Class Implementation
// ----------------------------------------------------------------------------

MutualInfoHist2BasedRegistration::MutualInfoHist2BasedRegistration(int sDim, int fW, int fH, int cW, int cH) 
    : searchDim(sDim), numBins(256), maxMI(-1e9), bestX(0), bestY(0),
      fullW(fW), fullH(fH), cropW(cW), cropH(cH), d_imgA(nullptr), d_imgB(nullptr)
{
    size_t histSize = (size_t)searchDim * searchDim * numBins * numBins * sizeof(unsigned int);
    Check(cudaMalloc(&d_histogramBuffer, histSize));
    Check(cudaMemset(d_histogramBuffer, 0, histSize)); 
    
    Check(cudaMalloc(&d_entropyBuffer, searchDim * searchDim * sizeof(float)));
    
    // Allocate Temp Storage for ArgMax
    cub::KeyValuePair<int, float>* d_out = nullptr;
    cub::DeviceReduce::ArgMax(nullptr, temp_storage_bytes, 
                              d_entropyBuffer, d_out, 
                              searchDim * searchDim);
                              
    Check(cudaMalloc(&d_temp_storage, temp_storage_bytes));
    Check(cudaMalloc(&d_argmax_out, sizeof(cub::KeyValuePair<int, float>)));

    // Allocate Images (Copy happens in compute)
    size_t imgSize = fullW * fullH * sizeof(uchar);
    Check(cudaMalloc(&d_imgA, imgSize));
    Check(cudaMalloc(&d_imgB, imgSize));

    // Create Texture Objects
    cudaResourceDesc resDesc;
    memset(&resDesc, 0, sizeof(resDesc));
    resDesc.resType = cudaResourceTypePitch2D;
    resDesc.res.pitch2D.devPtr = (void*)d_imgA;
    resDesc.res.pitch2D.desc = cudaCreateChannelDesc<uchar>();
    resDesc.res.pitch2D.width = fullW;
    resDesc.res.pitch2D.height = fullH;
    resDesc.res.pitch2D.pitchInBytes = fullW * sizeof(uchar);

    cudaTextureDesc texDesc;
    memset(&texDesc, 0, sizeof(texDesc));
    texDesc.readMode = cudaReadModeElementType;
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;
    texDesc.filterMode = cudaFilterModePoint;
    texDesc.normalizedCoords = 0;

    texImgA = 0;
    Check(cudaCreateTextureObject(&texImgA, &resDesc, &texDesc, NULL));

    resDesc.res.pitch2D.devPtr = (void*)d_imgB;
    texImgB = 0;
    Check(cudaCreateTextureObject(&texImgB, &resDesc, &texDesc, NULL));
}

MutualInfoHist2BasedRegistration::~MutualInfoHist2BasedRegistration() {
    Check(cudaFree(d_histogramBuffer));
    Check(cudaFree(d_entropyBuffer));
    Check(cudaFree(d_temp_storage));
    Check(cudaFree(d_argmax_out));
    Check(cudaDestroyTextureObject(texImgA));
    Check(cudaDestroyTextureObject(texImgB));
    Check(cudaFree(d_imgA));
    Check(cudaFree(d_imgB));
}

void MutualInfoHist2BasedRegistration::compute(const uchar* h_imgA, const uchar* h_imgB, int margin, cudaStream_t stream) 
{
    // Copy Images
    size_t imgSize = fullW * fullH * sizeof(uchar);
    Check(cudaMemcpyAsync(d_imgA, h_imgA, imgSize, cudaMemcpyHostToDevice, stream));
    Check(cudaMemcpyAsync(d_imgB, h_imgB, imgSize, cudaMemcpyHostToDevice, stream));

    // Clear Histogram
    size_t histSize = (size_t)searchDim * searchDim * numBins * numBins * sizeof(unsigned int);
    Check(cudaMemsetAsync(d_histogramBuffer, 0, histSize, stream));
    
    // 1. Compute Histograms Batched
    dim3 block(HIST_BLOCK_DIM_X, HIST_BLOCK_DIM_Y);
    dim3 grid(iDivUp(cropW, HIST_BLOCK_DIM_X), iDivUp(cropH, HIST_BLOCK_DIM_Y), searchDim * searchDim);
    
    makeHistogramBatchedKernel<<<grid, block, 0, stream>>>(
        texImgA, texImgB,
        fullW, fullH, // Full Width & Height
        d_histogramBuffer, 
        numBins, 
        cropW, cropH, // ROI Dimensions
        searchDim,
        searchDim / 2
    );
    
    // 2. Compute Entropy
    float invPixels = 1.0f / (float)(cropW * cropH);
    calculateEntropyKernel2<<<searchDim * searchDim, SORT_BLOCK_SIZE, 0, stream>>>(
        d_histogramBuffer, d_entropyBuffer, 
        invPixels, numBins
    );
    
    // 3. Find Max
    cub::KeyValuePair<int, float>* d_out_ptr = (cub::KeyValuePair<int, float>*)d_argmax_out;
    cub::DeviceReduce::ArgMax(d_temp_storage, temp_storage_bytes, 
                              d_entropyBuffer, d_out_ptr, 
                              searchDim * searchDim, stream);
    
    // Copy result back
    cub::KeyValuePair<int, float> hostRes;
    Check(cudaMemcpyAsync(&hostRes, d_out_ptr, sizeof(hostRes), cudaMemcpyDeviceToHost, stream));
    Check(cudaStreamSynchronize(stream)); 
    
    maxMI = hostRes.value; 
    int idx = hostRes.key;
    bestY = idx / searchDim;
    bestX = idx % searchDim;
}
