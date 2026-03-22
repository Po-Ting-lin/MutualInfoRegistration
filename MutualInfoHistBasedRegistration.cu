#include "MutualInfoHistBasedRegistration.h"
#include "cudaHelper.h"
#include <cub/cub.cuh>
#include <stdio.h>
#include <stdexcept>

#define HIST_BLOCK_DIM_X 32
#define HIST_BLOCK_DIM_Y 8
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
    cudaTextureObject_t texImg1, 
    cudaTextureObject_t texImg2, 
    int fullW, int fullH,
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
        img1Smem[threadIdx.y][threadIdx.x] = tex2D<uchar>(texImg1, gx + searchRad, gy + searchRad);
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
            // CHECK AGAINST FULL IMAGE BOUNDARIES (fullW, fullH)
            if (smemY < currentImg2SmemNy && smemX < currentImg2SmemNx && img2GlobalX < fullW && img2GlobalY < fullH) {
                img2Smem[smemY][smemX] = tex2D<uchar>(texImg2, img2GlobalX, img2GlobalY);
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
                int binIdx = (yy * searchDim + xx) * numBinsSq + v2 * numBins + v1;

                // Warp Aggregation
                unsigned int active = __activemask();
                unsigned int mask = __match_any_sync(active, binIdx);
                int leader = __ffs(mask) - 1;

                if (threadIdx.x == leader) {
                    atomicAdd(&histogramBuffer[binIdx], __popc(mask));
                }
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

MutualInfoHistBasedRegistration::MutualInfoHistBasedRegistration(int sDim, int fW, int fH, int cW, int cH) 
    : searchDim(sDim), numBins(256), maxMI(-1e9), bestX(0), bestY(0),
      fullW(fW), fullH(fH), cropW(cW), cropH(cH), d_imgA(nullptr), d_imgB(nullptr)
{
    if (searchDim > MAX_SEARCH_DIM){
        char msg[128];
        snprintf(msg, sizeof(msg), "searchDim %d exceeds MAX_SEARCH_DIM %d", searchDim, MAX_SEARCH_DIM);
        throw std::runtime_error(msg);
    }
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

MutualInfoHistBasedRegistration::~MutualInfoHistBasedRegistration() {
    Check(cudaFree(d_histogramBuffer));
    Check(cudaFree(d_entropyBuffer));
    Check(cudaFree(d_temp_storage));
    Check(cudaFree(d_argmax_out));
    Check(cudaDestroyTextureObject(texImgA));
    Check(cudaDestroyTextureObject(texImgB));
    Check(cudaFree(d_imgA));
    Check(cudaFree(d_imgB));
}

void MutualInfoHistBasedRegistration::compute(const uchar* h_imgA, const uchar* h_imgB, int margin, cudaStream_t stream) 
{
    // Copy Images
    size_t imgSize = fullW * fullH * sizeof(uchar);
    Check(cudaMemcpyAsync(d_imgA, h_imgA, imgSize, cudaMemcpyHostToDevice, stream));
    Check(cudaMemcpyAsync(d_imgB, h_imgB, imgSize, cudaMemcpyHostToDevice, stream));

    // Clear Histogram
    size_t histSize = (size_t)searchDim * searchDim * numBins * numBins * sizeof(unsigned int);
    Check(cudaMemsetAsync(d_histogramBuffer, 0, histSize, stream));
    
    // 1. Compute Histograms
    dim3 block(HIST_BLOCK_DIM_X, HIST_BLOCK_DIM_Y);
    dim3 grid(iDivUp(cropW, HIST_BLOCK_DIM_X), iDivUp(cropH, HIST_BLOCK_DIM_Y));
    
    makeHistogramKernel<<<grid, block, 0, stream>>>(
        texImgA, texImgB, 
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
