#include "MutualInfoHistBasedRegistration.h"
#include "cudaHelper.h"
#include <cub/cub.cuh>
#include <stdio.h>

#define HIST_BLOCK_DIM_X 32
#define HIST_BLOCK_DIM_Y 32
#define MAX_SEARCH_RAD 12
// Assuming MAX_SEARCH_DIM covers 2*RAD+1 = 25
#define MAX_SEARCH_DIM (2 * MAX_SEARCH_RAD + 1)

#define SORT_BLOCK_SIZE 1024

// Helper to divide up blocks
inline __host__ __device__ int iDivUp(int a, int b) {
    return (a % b != 0) ? (a / b + 1) : (a / b);
}

// ----------------------------------------------------------------------------
// Kernel 1: makeHistogramKernel
// Computes joint histograms for ALL shifts simultaneously using Shared Memory.
// ----------------------------------------------------------------------------
__global__ void makeHistogramKernel(
    const uchar* __restrict__ img1, 
    const uchar* __restrict__ img2, 
    int stride, 
    int fullW,int fullH,
    unsigned int* __restrict__ histogramBuffer, 
    int numBins, 
    int cropW, int cropH, 
    int searchDim)  
{
    __shared__ uchar img1Smem[HIST_BLOCK_DIM_Y][HIST_BLOCK_DIM_X];
    __shared__ uchar img2Smem[HIST_BLOCK_DIM_Y + MAX_SEARCH_RAD*2][HIST_BLOCK_DIM_X + MAX_SEARCH_RAD*2];
    int blockX = blockIdx.x * blockDim.x;
    int blockY = blockIdx.y * blockDim.y;
    int gx = blockX + threadIdx.x;
    int gy = blockY + threadIdx.y;
    int searchRad = searchDim / 2;
    int numBinsSq = numBins * numBins;

    // Load Img1 (Template) into Shared Memory
    if (gx < cropW && gy < cropH) {
        img1Smem[threadIdx.y][threadIdx.x] = img1[(gy + searchRad) * stride + (gx + searchRad)];
    }

    // Load Img2 (Search Area) into Shared Memory
    // Dimensions of Img2 Smem: (32+24) x (32+24) = 56 x 56.
    int currentImg2SmemNx = HIST_BLOCK_DIM_X + 2 * searchRad;
    int currentImg2SmemNy = HIST_BLOCK_DIM_Y + 2 * searchRad;
    int iterX = (currentImg2SmemNx / HIST_BLOCK_DIM_X) + 1; // 56/32 + 1 = 2
    int iterY = (currentImg2SmemNy / HIST_BLOCK_DIM_Y) + 1; // 56/32 + 1 = 2
    for (int yy = 0; yy < iterY; ++yy) {
        for (int xx = 0; xx < iterX; ++xx) {
            int smemY = yy * HIST_BLOCK_DIM_Y + threadIdx.y;
            int smemX = xx * HIST_BLOCK_DIM_X + threadIdx.x;
            int img2GlobalX = blockX + smemX;
            int img2GlobalY = blockY + smemY;
            // CHECK AGAINST FULL IMAGE BOUNDARIES (stride, fullH)
            if (smemY < currentImg2SmemNy && smemX < currentImg2SmemNx && img2GlobalX < stride && img2GlobalY < fullH) {
                img2Smem[smemY][smemX] = img2[img2GlobalY * stride + img2GlobalX];
            }
        }
    }
    __syncthreads();

    // Compute Histograms per Shift
    if (gx < cropW && gy < cropH) {
        int v1 = img1Smem[threadIdx.y][threadIdx.x];
        for (int yy = 0; yy < searchDim; ++yy) {
            for (int xx = 0; xx < searchDim; ++xx) {
                int v2 = img2Smem[threadIdx.y + yy][threadIdx.x + xx];
                atomicAdd(&histogramBuffer[(yy * searchDim + xx) * numBinsSq + v2 * numBins + v1], 1);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 2: calculateEntropyKernel
// Reduces Histograms to Entropy.
// ----------------------------------------------------------------------------
__global__ void calculateEntropyKernel(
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

MutualInfoHistBasedRegistration::MutualInfoHistBasedRegistration(int sDim) 
    : searchDim(sDim), numBins(256), maxMI(-1e9), bestX(0), bestY(0) 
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
}

MutualInfoHistBasedRegistration::~MutualInfoHistBasedRegistration() {
    Check(cudaFree(d_histogramBuffer));
    Check(cudaFree(d_entropyBuffer));
    Check(cudaFree(d_temp_storage));
    Check(cudaFree(d_argmax_out));
}

void MutualInfoHistBasedRegistration::compute(const uchar* d_fullImgA, const uchar* d_fullImgB, 
                                     int fullW, int fullH, 
                                     int cropW, int cropH, 
                                     int margin, 
                                     cudaStream_t stream) 
{
    // Clear Histogram
    size_t histSize = (size_t)searchDim * searchDim * numBins * numBins * sizeof(unsigned int);
    Check(cudaMemsetAsync(d_histogramBuffer, 0, histSize, stream));
    
    // 1. Compute Histograms
    dim3 block(HIST_BLOCK_DIM_X, HIST_BLOCK_DIM_Y);
    dim3 grid(iDivUp(cropW, HIST_BLOCK_DIM_X), iDivUp(cropH, HIST_BLOCK_DIM_Y));
    
    // Pointer math
    const uchar* img1Ptr = d_fullImgA;
    const uchar* img2Ptr = d_fullImgB;

    makeHistogramKernel<<<grid, block, 0, stream>>>(
        img1Ptr, img2Ptr, 
        fullW, // Stride
        fullW, fullH, // Full Width & Height
        d_histogramBuffer, 
        numBins, 
        cropW, cropH, // ROI Dimensions
        searchDim
    );
    
    // 2. Compute Entropy
    float invPixels = 1.0f / (float)(cropW * cropH);
    calculateEntropyKernel<<<searchDim * searchDim, SORT_BLOCK_SIZE, 0, stream>>>(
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
