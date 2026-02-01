#pragma once
#include "utils.h"
#include <cuda_runtime.h>

// CPU implementation of Mutual Information
// Inputs: 
//   imgA, imgB: pointers to 8-bit image data (row-major)
//   width, height: dimensions of the images
// Returns: Mutual Information value (float)
float computeMI_CPU(const uchar* imgA, const uchar* imgB, int width, int height);

class MutualInformationCUDA {
public:
    MutualInformationCUDA(int width, int height);
    ~MutualInformationCUDA();

    float compute(const uchar* imgA, const uchar* imgB, cudaStream_t stream = 0);
    
    // Optimization for Search:
    // Upload full images once
    void uploadFullImages(const uchar* fullImgA, const uchar* fullImgB, int fullW, int fullH, cudaStream_t stream = 0);

    // Compute MI using crops from the full images
    float computeFromROI(int xA, int yA, int xB, int yB, cudaStream_t stream = 0);
    
    // Async Version for Multi-Stream
    void computeFromROIAsync(int xA, int yA, int xB, int yB, cudaStream_t stream = 0);
    float getLastResult() const;

private:
    int width;
    int height;
    int totalPixels;

    // Device Pointers
    uchar* d_imgA = nullptr;
    uchar* d_imgB = nullptr;
    
    // Full image buffers for search optimization
    uchar* d_full_imgA = nullptr;
    uchar* d_full_imgB = nullptr;
    int fullWidth = 0;
    int fullHeight = 0;

    unsigned short* d_J = nullptr;
    unsigned short* d_J_aux = nullptr;
    unsigned short* d_unique_keys = nullptr;
    int* d_counts = nullptr;
    int* d_num_runs = nullptr;
    float* d_entropy_terms = nullptr;
    float* d_entropy_result = nullptr;
    void* d_temp_storage = nullptr;
    
    // Pinned Host Memory
    float* h_entropy_result = nullptr;

    size_t temp_storage_bytes = 0;
};
