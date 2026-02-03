#include "RegistrationMI.h"
#include <cub/cub.cuh>
#include <vector>
#include <cmath>

// Kernel to map image pairs to joint index
// J = A + B * 256
__global__ void jointIntensityMappingKernel(const uchar* imgA, const uchar* imgB, unsigned short* J, int totalPixels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < totalPixels) {
        J[idx] = (unsigned short)imgA[idx] + (unsigned short)imgB[idx] * 256;
    }
}

// Kernel to compute entropy terms: (-p) * log(p)
__global__ void entropyTermKernel(const int* counts, float* terms, const int* numUniquePtr, int totalPixels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int numUnique = *numUniquePtr;
    
    if (idx < numUnique) {
        int count = counts[idx];
        if (count > 0) {
            float p = (float)count / (float)totalPixels;
            terms[idx] = -p * logf(p);
        } else {
            terms[idx] = 0.0f;
        }
    } else {
        terms[idx] = 0.0f;
    }
}

// Kernel to map image pairs to joint index using ROI from full images
__global__ void jointIntensityMappingROIKernel(const uchar* fullImgA, const uchar* fullImgB, unsigned short* J, 
                                               int fullWidth,
                                               int xA, int yA,
                                               int xB, int yB,
                                               int cropW, int cropH) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int totalCropPixels = cropW * cropH;

    if (idx < totalCropPixels) {
        // Map 1D idx to 2D crop coordinates
        int cY = idx / cropW;
        int cX = idx % cropW;

        // Map crop coordinates to full image coordinates
        int fIdxA = (yA + cY) * fullWidth + (xA + cX);
        int fIdxB = (yB + cY) * fullWidth + (xB + cX);

        J[idx] = (unsigned short)fullImgA[fIdxA] + (unsigned short)fullImgB[fIdxB] * 256;
    }
}

// ... (existing kernels) ...

MutualInformationCUDA::MutualInformationCUDA(int w, int h) : width(w), height(h), totalPixels(w * h) {
    // ... (existing allocations) ...
    Check(cudaMalloc(&d_imgA, totalPixels * sizeof(uchar)));
    Check(cudaMalloc(&d_imgB, totalPixels * sizeof(uchar)));
    // ...
    Check(cudaMalloc(&d_J, totalPixels * sizeof(unsigned short)));
    Check(cudaMalloc(&d_J_aux, totalPixels * sizeof(unsigned short)));
    Check(cudaMalloc(&d_unique_keys, totalPixels * sizeof(unsigned short)));
    Check(cudaMalloc(&d_counts, totalPixels * sizeof(int)));
    Check(cudaMalloc(&d_num_runs, sizeof(int)));
    Check(cudaMalloc(&d_entropy_terms, totalPixels * sizeof(float)));
    Check(cudaMalloc(&d_entropy_result, sizeof(float)));
    Check(cudaMallocHost(&h_entropy_result, sizeof(float)));

    // Determine temporary storage
    size_t temp_bytes_sort = 0;
    size_t temp_bytes_rle = 0;
    size_t temp_bytes_reduce = 0;
    
    cub::DoubleBuffer<unsigned short> d_keys(d_J, d_J_aux);
    cub::DeviceRadixSort::SortKeys(nullptr, temp_bytes_sort, d_keys, totalPixels);
    cub::DeviceRunLengthEncode::Encode(nullptr, temp_bytes_rle, d_J, d_unique_keys, d_counts, d_num_runs, totalPixels);
    
    int max_items = (totalPixels < 65536) ? totalPixels : 65536;
    cub::DeviceReduce::Sum(nullptr, temp_bytes_reduce, d_entropy_terms, d_entropy_result, max_items);

    temp_storage_bytes = temp_bytes_sort;
    if (temp_bytes_rle > temp_storage_bytes) temp_storage_bytes = temp_bytes_rle;
    if (temp_bytes_reduce > temp_storage_bytes) temp_storage_bytes = temp_bytes_reduce;
    
    Check(cudaMalloc(&d_temp_storage, temp_storage_bytes));
}

MutualInformationCUDA::~MutualInformationCUDA() {
    if (d_imgA) Check(cudaFree(d_imgA));
    if (d_imgB) Check(cudaFree(d_imgB));
    if (d_full_imgA) Check(cudaFree(d_full_imgA));
    if (d_full_imgB) Check(cudaFree(d_full_imgB));
    if (d_J) Check(cudaFree(d_J));
    if (d_J_aux) Check(cudaFree(d_J_aux));
    if (d_unique_keys) Check(cudaFree(d_unique_keys));
    if (d_counts) Check(cudaFree(d_counts));
    if (d_num_runs) Check(cudaFree(d_num_runs));
    if (d_entropy_terms) Check(cudaFree(d_entropy_terms));
    if (d_entropy_result) Check(cudaFree(d_entropy_result));
    if (d_temp_storage) Check(cudaFree(d_temp_storage));
    if (h_entropy_result) Check(cudaFreeHost(h_entropy_result));
}

void MutualInformationCUDA::uploadFullImages(const uchar* fullImgA, const uchar* fullImgB, int fullW, int fullH, cudaStream_t stream) {
    if (fullWidth != fullW || fullHeight != fullH) {
        if (d_full_imgA) Check(cudaFree(d_full_imgA));
        if (d_full_imgB) Check(cudaFree(d_full_imgB));
        
        fullWidth = fullW;
        fullHeight = fullH;
        Check(cudaMalloc(&d_full_imgA, fullWidth * fullHeight * sizeof(uchar)));
        Check(cudaMalloc(&d_full_imgB, fullWidth * fullHeight * sizeof(uchar)));
    }
    
    Check(cudaMemcpyAsync(d_full_imgA, fullImgA, fullWidth * fullHeight * sizeof(uchar), cudaMemcpyHostToDevice, stream));
    Check(cudaMemcpyAsync(d_full_imgB, fullImgB, fullWidth * fullHeight * sizeof(uchar), cudaMemcpyHostToDevice, stream));
}

void MutualInformationCUDA::computeFromROIAsync(int xA, int yA, int xB, int yB, cudaStream_t stream) {
    // 1. Joint Intensity Mapping (Gather from Full Images)
    int threadsPerBlock = 256;
    int blocksPerGrid = (totalPixels + threadsPerBlock - 1) / threadsPerBlock;
    
    jointIntensityMappingROIKernel<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
        d_full_imgA, d_full_imgB, d_J, 
        fullWidth,
        xA, yA, xB, yB,
        width, height // These are the crop dimensions
    );

    // 2. Parallel Sorting (CUB)
    cub::DoubleBuffer<unsigned short> d_keys(d_J, d_J_aux);
    cub::DeviceRadixSort::SortKeys(d_temp_storage, temp_storage_bytes, d_keys, totalPixels, 0, sizeof(unsigned short)*8, stream);

    // 3. Collision-Free Counting
    cub::DeviceRunLengthEncode::Encode(
        d_temp_storage, temp_storage_bytes, 
        d_keys.Current(), 
        d_unique_keys, 
        d_counts, 
        d_num_runs, 
        totalPixels, 
        stream
    );

    // 4. Entropy Calculation
    int max_possible_items = (totalPixels < 65536) ? totalPixels : 65536;
    int entropyBlocks = (max_possible_items + threadsPerBlock - 1) / threadsPerBlock;
    entropyTermKernel<<<entropyBlocks, threadsPerBlock, 0, stream>>>(
        d_counts, d_entropy_terms, d_num_runs, totalPixels
    );

    // 5. Reduction
    cub::DeviceReduce::Sum(
        d_temp_storage, temp_storage_bytes,
        d_entropy_terms, d_entropy_result,
        max_possible_items, stream
    );

    // 6. Copy Result (Async D2H)
    Check(cudaMemcpyAsync(h_entropy_result, d_entropy_result, sizeof(float), cudaMemcpyDeviceToHost, stream));
}

float MutualInformationCUDA::getLastResult() const {
    return -(*h_entropy_result);
}

float MutualInformationCUDA::computeFromROI(int xA, int yA, int xB, int yB, cudaStream_t stream) {
    computeFromROIAsync(xA, yA, xB, yB, stream);
    Check(cudaStreamSynchronize(stream));
    return getLastResult();
}

float MutualInformationCUDA::compute(const uchar* imgA, const uchar* imgB, cudaStream_t stream) {
    // ... (existing implementation) ...
    // 1. Copy data to pre-allocated device memory
    Check(cudaMemcpyAsync(d_imgA, imgA, totalPixels * sizeof(uchar), cudaMemcpyHostToDevice, stream));
    Check(cudaMemcpyAsync(d_imgB, imgB, totalPixels * sizeof(uchar), cudaMemcpyHostToDevice, stream));

    // 2. Joint Intensity Mapping
    int threadsPerBlock = 256;
    int blocksPerGrid = (totalPixels + threadsPerBlock - 1) / threadsPerBlock;
    
    jointIntensityMappingKernel<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(
        d_imgA, 
        d_imgB, 
        d_J, 
        totalPixels
    );

    // Rest of pipeline is identical...
    // To avoid duplication, I will just copy-paste the rest here as per original file structure
    // but in a real project I'd refactor into runPipeline().
    
    cub::DoubleBuffer<unsigned short> d_keys(d_J, d_J_aux);
    cub::DeviceRadixSort::SortKeys(d_temp_storage, temp_storage_bytes, d_keys, totalPixels, 0, sizeof(unsigned short)*8, stream);

    cub::DeviceRunLengthEncode::Encode(
        d_temp_storage, temp_storage_bytes, 
        d_keys.Current(), 
        d_unique_keys, 
        d_counts, 
        d_num_runs, 
        totalPixels, 
        stream
    );

    int max_possible_items = (totalPixels < 65536) ? totalPixels : 65536;
    int entropyBlocks = (max_possible_items + threadsPerBlock - 1) / threadsPerBlock;
    
    entropyTermKernel<<<entropyBlocks, threadsPerBlock, 0, stream>>>(
        d_counts,
        d_entropy_terms,
        d_num_runs, 
        totalPixels
    );

    cub::DeviceReduce::Sum(
        d_temp_storage, temp_storage_bytes,
        d_entropy_terms,
        d_entropy_result,
        max_possible_items, 
        stream
    );

    Check(cudaMemcpyAsync(h_entropy_result, d_entropy_result, sizeof(float), cudaMemcpyDeviceToHost, stream));
    Check(cudaStreamSynchronize(stream));

    return -(*h_entropy_result);
}
